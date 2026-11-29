"""Recipe v3: input standardisation, frozen-head warmup, LR schedule, diagnostics, alarm."""

import json
import math
import tempfile
import unittest
import wave
from array import array
from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path

from qwen3_asr_diarization.contracts import load_manifest, sha256_file
from qwen3_asr_diarization.grid import SAMPLE_RATE

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "manifest.jsonl"


def write_corpus(root: Path, seconds: int = 90) -> tuple[Path, Path]:
    """One 90 s episode where SPK0 and SPK1 alternate every 5 s at different pitches."""
    samples = seconds * SAMPLE_RATE
    pcm = array(
        "h",
        (
            int(9000 * math.sin(i * (0.05 if (i // (5 * SAMPLE_RATE)) % 2 else 0.11)))
            for i in range(samples)
        ),
    )
    with wave.open(str(root / "talk.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())
    (base,) = load_manifest(FIXTURE)
    episode = replace(
        base,
        audio_path="talk.wav",
        duration_s=float(seconds),
        audio_sha256=sha256_file(root / "talk.wav"),
    )
    manifest = root / "manifest.jsonl"
    manifest.write_text(json.dumps(asdict(episode)) + "\n", encoding="utf-8")
    labels = root / "labels.jsonl"
    rows = [
        {
            "episode_id": episode.episode_id,
            "start_s": float(start),
            "end_s": float(start + 4.5),
            "speaker_id": ("SPK0", "SPK1")[(start // 5) % 2],
            "kind": "speech",
        }
        for start in range(0, seconds, 5)
    ]
    labels.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return manifest, labels


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class RecipeTests(unittest.TestCase):
    def test_schedule_warms_up_then_decays_to_the_floor(self) -> None:
        from qwen3_asr_diarization.training import schedule

        self.assertAlmostEqual(schedule(5, warmup=10, total=100), 0.5)
        self.assertAlmostEqual(schedule(10, warmup=10, total=100), 1.0)
        self.assertAlmostEqual(schedule(100, warmup=10, total=100), 0.1)
        self.assertAlmostEqual(schedule(500, warmup=10, total=100), 0.1)
        self.assertGreater(schedule(40, warmup=10, total=100), schedule(70, warmup=10, total=100))

    def test_representation_standardises_each_layer(self) -> None:
        import torch

        from qwen3_asr_diarization.model_adapters import Transcript
        from qwen3_asr_diarization.training import Representation

        representation = Representation("block08")
        raw = torch.randn(50, 1024) * 3 + 100
        representation.set_statistics(raw.mean(0, keepdim=True), raw.std(0, keepdim=True))
        values = representation(Transcript("", "", features={8: raw}))
        self.assertLess(float(values.mean(0).abs().max()), 1e-4)
        self.assertAlmostEqual(float(values.std(0).mean()), 1.0, places=4)

    def test_train_runs_contrastive_stage_then_frozen_then_joint_and_resumes(self) -> None:
        import torch

        from qwen3_asr_diarization.training import (
            HEAD_RECIPE,
            FixtureEncoder,
            restore_head,
            train,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, labels = write_corpus(root)
            checkpoint = root / "head.pt"
            common = {
                "manifest": manifest,
                "intervals": labels,
                "audio_root": root,
                "checkpoint": checkpoint,
                "encoder": FixtureEncoder(),
                "variant": "weighted",
                "device": "cpu",
                "dtype": "float32",
                "nemo": None,
                "fixture": True,
                "accumulation": 1,
                "seed": 3,
                "teacher_labels": True,
                "window_s": 30,
                "stride_s": 30,
                "contrastive_updates": 2,
                "contrastive_frames": 64,
                "freeze_updates": 1,
                "warmup_updates": 1,
                "total_updates": 7,
                "norm_windows": 2,
            }
            reports = train(updates=4, resume=False, **common)
            self.assertEqual(
                [r["stage"] for r in reports],
                ["contrastive", "contrastive", "diarization", "diarization"],
            )
            self.assertEqual([r["head_frozen"] for r in reports], [True, True, True, False])
            # Stage 0 trains only the adapter (with its LayerNorm) on the contrastive loss.
            stage0 = reports[0]
            self.assertIsNone(stage0["loss"])
            self.assertGreater(stage0["contrastive_loss"], 0)
            self.assertEqual(
                [g for g in stage0["gradient_groups"] if g.startswith("head.")],
                ["head.adapter", "head.adapter_norm", "head.adapter_temporal"],
            )
            self.assertIn("adapter_pair_auc", stage0["diagnostics"])
            # Diarization keeps the auxiliary contrastive term; the head joins after freezing.
            self.assertGreater(reports[2]["loss"], 0)
            self.assertIsNotNone(reports[2]["contrastive_loss"])
            self.assertNotIn("head.transformer", reports[2]["gradient_groups"])
            self.assertIn("head.transformer", reports[3]["gradient_groups"])
            diagnostics = reports[-1]["diagnostics"]
            for stage in ("input", "adapter", "transformer.out"):
                self.assertGreaterEqual(diagnostics[stage]["temporal_std"], 0)
                self.assertTrue(0 <= diagnostics[stage]["offset_share"] <= 1)
            self.assertEqual(len(diagnostics["target_active"]), 4)
            json.dumps(reports, allow_nan=False)

            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(state["config"]["head_recipe"], HEAD_RECIPE)
            self.assertIn("head.adapter_norm.weight", state["model"])
            self.assertIn("head.adapter_temporal.conv.weight", state["model"])
            mean = state["model"]["representation.mean"]
            self.assertEqual(tuple(mean.shape), (5, 1024))
            self.assertGreater(float(mean.abs().sum()), 0)  # statistics were measured

            resumed = train(updates=3, resume=True, **common)
            self.assertEqual([r["update"] for r in resumed], [5, 6, 7])
            self.assertAlmostEqual(resumed[-1]["lr_factor"], 0.1)
            with self.assertRaisesRegex(ValueError, "total_updates"):
                train(updates=1, resume=True, **{**common, "total_updates": 9})

            # Checkpoints from older recipes (no input statistics, no adapter LayerNorm)
            # still load for inference.
            state["model"].pop("representation.mean")
            state["model"].pop("representation.std")
            for key in [
                k for k in state["model"] if "adapter_norm" in k or "adapter_temporal" in k
            ]:
                state["model"].pop(key)
            state["config"]["adapter_norm"] = False
            state["config"].pop("adapter_kind")
            torch.save(state, root / "old.pt")
            model, _ = restore_head(root / "old.pt", device="cpu", nemo=None, fixture=True)
            self.assertEqual(float(model.representation.std.min()), 1.0)
            self.assertIsInstance(model.head.adapter_norm, torch.nn.Identity)
            self.assertIsNone(model.head.adapter_temporal)

    def test_init_from_starts_a_fresh_schedule_with_a_new_head_lr(self) -> None:
        import torch

        from qwen3_asr_diarization.training import FixtureEncoder, train

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, labels = write_corpus(root)
            common = {
                "manifest": manifest,
                "intervals": labels,
                "audio_root": root,
                "encoder": FixtureEncoder(),
                "variant": "weighted",
                "device": "cpu",
                "dtype": "float32",
                "nemo": None,
                "fixture": True,
                "accumulation": 1,
                "seed": 3,
                "teacher_labels": True,
                "window_s": 30,
                "stride_s": 30,
                "contrastive_frames": 64,
                "norm_windows": 2,
            }
            source = root / "source.pt"
            train(
                checkpoint=source,
                updates=3,
                resume=False,
                contrastive_updates=2,
                freeze_updates=0,
                warmup_updates=1,
                **common,
            )
            initial = torch.load(source, map_location="cpu", weights_only=True)

            follow = root / "follow.pt"
            settings = {
                "contrastive_updates": 0,
                "freeze_updates": 0,
                "warmup_updates": 1,
                "total_updates": 4,
                "head_lr": 2e-4,
            }
            reports = train(
                checkpoint=follow,
                updates=2,
                resume=False,
                init_from=source,
                **settings,
                **common,
            )
            # Diarization from the first update, numbered from 1 on a fresh schedule.
            self.assertEqual([r["update"] for r in reports], [1, 2])
            self.assertEqual({r["stage"] for r in reports}, {"diarization"})
            self.assertIn("head.transformer", reports[0]["gradient_groups"])
            state = torch.load(follow, map_location="cpu", weights_only=True)
            self.assertEqual(state["config"]["learning_rates"]["head"], 2e-4)
            self.assertEqual(len(state["config"]["init_sha256"]), 64)
            # Input statistics come from the initial checkpoint, not a new measurement.
            self.assertTrue(
                torch.equal(
                    state["model"]["representation.mean"],
                    initial["model"]["representation.mean"],
                )
            )
            head_group = next(g for g in state["optimizer"]["param_groups"] if g["name"] == "head")
            self.assertAlmostEqual(head_group["lr"], 2e-4 * reports[-1]["lr_factor"])

            # A resume inherits the initial checkpoint and the head learning rate.
            settings.pop("head_lr")
            resumed = train(checkpoint=follow, updates=2, resume=True, **settings, **common)
            self.assertEqual([r["update"] for r in resumed], [3, 4])
            with self.assertRaisesRegex(ValueError, "adapter_kind"):
                train(
                    checkpoint=root / "other.pt",
                    updates=1,
                    resume=False,
                    init_from=source,
                    adapter_kind="linear",
                    **settings,
                    **common,
                )

    def test_dwconv_streaming_matches_the_whole_grid(self) -> None:
        import torch

        from qwen3_asr_diarization.shared_head import StreamConfig, build_head

        torch.manual_seed(1)
        config = StreamConfig(core=8, right=4, fifo=8, update=4, cache=8)  # right >= pad
        head = build_head(
            config, checkpoint=None, device="cpu", adapter_norm=True, adapter_kind="dwconv"
        ).eval()
        torch.nn.init.normal_(head.adapter_temporal.conv.weight)
        grid = torch.randn(45, 1024)  # several chunks and a short last one
        captured = []
        handle = head.adapter_temporal.register_forward_hook(
            lambda _m, inputs, output: captured.append(output[: len(inputs[0])])
        )
        with torch.no_grad():
            head(grid)
            handle.remove()
            whole = head.project(grid)
        cores = [out[: min(8, 45 - 8 * i)] for i, out in enumerate(captured)]
        self.assertTrue(torch.allclose(torch.cat(cores), whole, atol=1e-5))

    def test_reports_replace_non_finite_numbers(self) -> None:
        from qwen3_asr_diarization.training import json_safe

        report = json_safe({"a": float("nan"), "b": [1.0, float("inf")], "c": (2, "x")})
        self.assertEqual(report, {"a": None, "b": [1.0, None], "c": [2, "x"]})
        json.dumps(report, allow_nan=False)

    def test_collapse_monitor_stops_on_a_flat_output_and_warns_on_one_speaker(self) -> None:
        from qwen3_asr_diarization.head_diagnostics import CollapseMonitor

        monitor = CollapseMonitor(after=2, patience=3)
        flat = {
            "prob_std": [0.001, 0.002, 0, 0],
            "pred_active": [0.7, 0, 0, 0],
            "target_active": [0.5, 0.4, 0, 0],
        }
        healthy = {
            "prob_std": [0.3, 0.25, 0, 0],
            "pred_active": [0.5, 0.4, 0, 0],
            "target_active": [0.5, 0.4, 0, 0],
        }
        self.assertEqual(monitor.update(1, flat), (None, None))  # still in warmup
        results = [monitor.update(u, flat) for u in (3, 4, 5)]
        self.assertIsNone(results[1][0])
        self.assertIn("collapse", results[2][0])
        self.assertIn("speaker kedua", results[2][1])
        self.assertEqual(monitor.update(6, healthy), (None, None))


if __name__ == "__main__":
    unittest.main()
