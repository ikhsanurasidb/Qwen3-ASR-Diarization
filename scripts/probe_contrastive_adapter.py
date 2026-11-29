"""Can a speaker-contrastive adapter make identity dominate Qwen features? (GPU, ~10 min)

probe_nest_mapping showed that speaker identity is not the dominant geometry of Qwen
features (pair AUC ~0.6, NEST ~0.8) and that a linear map onto NEST does not recover it.
This probe trains small adapters with a supervised contrastive loss on teacher labels
(frames of one speaker attract, other speakers repel, within one episode window) and
measures pair AUC on episodes from shows never seen in training.

Adapters (--kinds): linear (LayerNorm + Linear, the recipe v4 head adapter), dwconv
(linear + residual depthwise temporal conv with dropout, ~2 k extra parameters) and
conv (Linear -> GELU -> temporal conv -> Linear, ~2-5 M parameters, overfits on few
speakers). Inputs (--inputs): layer 8 by default; all layers needs ~6x the memory.
NEST encoder_proj on the same test audio is the reference.

    .venv-gpu/bin/python scripts/probe_contrastive_adapter.py --fit-episodes 70

Read "pairAUC 1s" on the test shows: close to NEST (>= ~0.75) means integrate this
adapter as a contrastive stage 0 before diarization training; stuck near 0.65 means
Qwen alone is not enough and a small speaker branch is the realistic option.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_asr_diarization.grid import FRAME_SAMPLES, SAMPLE_RATE
from qwen3_asr_diarization.model_adapters import FEATURE_LAYERS
from qwen3_asr_diarization.model_runtime import load_qwen
from qwen3_asr_diarization.report_files import report_path, tee_stdout
from qwen3_asr_diarization.speaker_geometry import (
    SpeakerAdapter,
    load_episodes,
    pair_auc,
    split_by_show,
    standardise,
    train_contrastive,
)
from qwen3_asr_diarization.speaker_probe import speaker_frames
from qwen3_asr_diarization.teacher_smoke import QWEN_REVISION, TeacherSmoke
from qwen3_asr_diarization.training import NORM_FLOOR

INPUTS = {"layer08": (8,), "all layers": FEATURE_LAYERS}
KINDS = ("linear", "dwconv", "conv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-episodes", type=int, default=16)
    parser.add_argument("--test-episodes", type=int, default=3)
    parser.add_argument("--minutes", type=float, default=12.0)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--every", type=int, default=250, help="Evaluate every N steps.")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--no-nest", action="store_true", help="Skip the NEST reference.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        choices=list(INPUTS),
        default=["layer08"],
        help="'all layers' needs ~6x the memory; keep --fit-episodes small with it.",
    )
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=["linear", "dwconv"])
    parser.add_argument("--kernel", type=int, default=9, help="dwconv/conv kernel in frames.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = report_path(args.out, args.runs, "probe-contrastive-adapter")
    text = tee_stdout(out)
    torch.manual_seed(args.seed)

    teacher = TeacherSmoke(args.data_root.resolve(), args.runs.resolve())
    episodes, intervals, _ = teacher.teacher_label_corpus()
    by_episode = defaultdict(list)
    for item in intervals:
        by_episode[item.episode_id].append(item)
    frames_limit = int(args.minutes * 60 * SAMPLE_RATE) // FRAME_SAMPLES
    fit, test = split_by_show(
        episodes,
        lambda e: speaker_frames(by_episode[e.episode_id], frames_limit) is not None,
        args.fit_episodes,
        args.test_episodes,
    )
    if len(fit) < 2 or not test:
        raise SystemExit("need at least 2 fit and 1 test episode with two labelled speakers")
    print(f"fit  ({len(fit)}): {', '.join(f'{e.episode_id}' for e in fit)}")
    print(f"test ({len(test)}): {', '.join(f'{e.episode_id} ({e.show_id})' for e in test)}")
    print(f"first {args.minutes:g} min of each, {args.steps} steps per adapter\n", flush=True)

    nest = None
    if not args.no_nest:
        from nemo.collections.asr.models import SortformerEncLabelModel

        nest = SortformerEncLabelModel.restore_from(
            restore_path=str(teacher.nemo), map_location=args.device
        )
        nest.eval()
    qwen = load_qwen(teacher.qwen, QWEN_REVISION, args.device, args.dtype)
    started = time.perf_counter()
    data = load_episodes(
        [*fit, *test],
        by_episode,
        audio_root=teacher.audio,
        qwen=qwen,
        layers=sorted({layer for name in args.inputs for layer in INPUTS[name]}),
        minutes=args.minutes,
        device=args.device,
        nest=nest,
        nest_for={e.episode_id for e in test},
        log=lambda _line: None,
    )
    del qwen, nest
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"encoded {len(data)} episodes in {time.perf_counter() - started:.0f} s", flush=True)
    standardise(data, [e.episode_id for e in fit], NORM_FLOOR)
    for item in data.values():
        del item["layers"]  # only the standardised copy is used from here on

    def inputs(item, layers):
        return torch.cat([item["norm"][k] for k in layers], dim=1)

    def test_scores(transform, layers) -> dict[str, float]:
        segment, frame = [], []
        for episode in test:
            item = data[episode.episode_id]
            values = transform(inputs(item, layers))
            segment.append(pair_auc(values, item["labels"]))
            frame.append(pair_auc(values, item["labels"], segment=False))
        return {"test_1s": sum(segment) / len(segment), "test_frame": sum(frame) / len(frame)}

    references = {
        f"raw {name} (standardised)": test_scores(lambda x: x, layers)
        for name, layers in INPUTS.items()
        if name in args.inputs
    }
    if not args.no_nest:
        segment = [pair_auc(data[e.episode_id]["nest"], data[e.episode_id]["labels"]) for e in test]
        frame = [
            pair_auc(data[e.episode_id]["nest"], data[e.episode_id]["labels"], segment=False)
            for e in test
        ]
        references["NEST encoder_proj"] = {
            "test_1s": sum(segment) / len(segment),
            "test_frame": sum(frame) / len(frame),
        }

    results = {}
    for name in args.inputs:
        layers = INPUTS[name]
        training = [(inputs(data[e.episode_id], layers), data[e.episode_id]["labels"]) for e in fit]
        for kind in args.kinds:
            label = f"{kind} adapter · {name}"
            adapter = SpeakerAdapter(training[0][0].shape[1], kind=kind, kernel=args.kernel).to(
                args.device
            )
            parameters = sum(p.numel() for p in adapter.parameters())
            print(f"\ntraining {label} ({parameters / 1e6:.1f} M parameters)", flush=True)

            def evaluate(step, adapter=adapter, layers=layers, training=training):
                scores = test_scores(adapter, layers)
                train_1s = [
                    pair_auc(adapter(features), labelled) for features, labelled in training[:4]
                ]
                scores["train_1s"] = sum(train_1s) / len(train_1s)
                print(
                    f"  step {step:5d}: test 1s {scores['test_1s']:.3f} · test frame "
                    f"{scores['test_frame']:.3f} · train 1s {scores['train_1s']:.3f}",
                    flush=True,
                )
                return scores

            history = train_contrastive(
                adapter,
                training,
                steps=args.steps,
                seed=args.seed,
                evaluate=evaluate,
                every=args.every,
            )
            best = max(history, key=lambda h: h["test_1s"])
            results[label] = {
                "parameters": parameters,
                "final": history[-1],
                "best": best,
                "history": history,
            }
            del adapter

    print(f"\n{'representation':<36}{'pairAUC 1s':>12}{'frame':>8}{'best 1s (step)':>18}")
    for name, values in references.items():
        print(f"{name:<36}{values['test_1s']:>12.3f}{values['test_frame']:>8.3f}")
    for name, values in results.items():
        final, best = values["final"], values["best"]
        print(
            f"{name:<36}{final['test_1s']:>12.3f}{final['test_frame']:>8.3f}"
            f"{best['test_1s']:>11.3f} ({best['step']})"
        )
    print(
        "\ntest = shows never used for training; 0.5 = chance. >= ~0.75 (near NEST): add a "
        "contrastive stage 0 to training. ~0.65: Qwen alone is not enough; consider a small "
        "speaker branch. A large train/test gap means more fit episodes are needed."
    )
    out.write_text(
        json.dumps(
            {
                "fit": [e.episode_id for e in fit],
                "test": [e.episode_id for e in test],
                "args": {k: str(v) for k, v in vars(args).items()},
                "references": references,
                "adapters": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nreport: {out}\ntables: {text}")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
