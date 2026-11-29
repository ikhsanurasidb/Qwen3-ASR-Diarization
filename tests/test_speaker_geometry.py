"""Pair AUC, episode split by show, and the speaker-contrastive adapter."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "manifest.jsonl"


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class SpeakerGeometryTests(unittest.TestCase):
    def episode(self, generator, frames: int = 6000):
        """Speaker identity in 8 dims, swamped by 'content' noise in 56 other dims."""
        import torch

        from qwen3_asr_diarization.speaker_probe import SpeakerFrames

        voices = torch.randn(2, 8, generator=generator)
        label = (torch.arange(frames) // 40) % 2  # 3.2 s turns
        values = torch.randn(frames, 64, generator=generator) * 6.0
        values[:, :8] = voices[label] + 0.5 * torch.randn(frames, 8, generator=generator)
        return values, SpeakerFrames(("A", "B"), torch.arange(frames), label)

    def test_contrastive_adapter_learns_the_speaker_subspace_for_new_speakers(self) -> None:
        import torch

        from qwen3_asr_diarization.speaker_geometry import (
            SpeakerAdapter,
            pair_auc,
            train_contrastive,
        )

        generator = torch.Generator().manual_seed(0)
        torch.manual_seed(0)
        fit = [self.episode(generator) for _ in range(6)]
        test = [self.episode(generator) for _ in range(3)]  # unseen speakers

        def score(transform):
            return sum(pair_auc(transform(v), lab) for v, lab in test) / len(test)

        raw = score(lambda x: x)
        adapter = SpeakerAdapter(64, kind="linear")
        history = train_contrastive(
            adapter,
            fit,
            steps=300,
            window_frames=1200,
            sample_frames=256,
            lr=3e-3,
            evaluate=lambda step: {"test": score(adapter)},
            every=150,
        )
        self.assertLess(raw, 0.8)
        self.assertGreater(history[-1]["test"], 0.95)
        self.assertGreater(history[-1]["test"], raw + 0.15)

    def test_conv_adapter_keeps_the_frame_count(self) -> None:
        import torch

        from qwen3_asr_diarization.speaker_geometry import SpeakerAdapter

        for kind in ("linear", "dwconv", "conv"):
            adapter = SpeakerAdapter(1024, kind=kind, kernel=9)
            self.assertEqual(tuple(adapter(torch.randn(37, 1024)).shape), (37, 192))
        extra = sum(p.numel() for p in SpeakerAdapter(1024, kind="dwconv").parameters()) - sum(
            p.numel() for p in SpeakerAdapter(1024, kind="linear").parameters()
        )
        self.assertEqual(extra, 192 * 7 + 192)
        with self.assertRaises(ValueError):
            SpeakerAdapter(8, kind="conv", kernel=4)

    def test_split_keeps_test_shows_out_of_the_fit_set(self) -> None:
        from qwen3_asr_diarization.contracts import load_manifest
        from qwen3_asr_diarization.speaker_geometry import split_by_show

        (base,) = load_manifest(FIXTURE)
        episodes = [
            replace(base, episode_id=f"E{i}", show_id=show) for i, show in enumerate("AAAABBBCCD")
        ]
        fit, test = split_by_show(episodes, lambda e: e.episode_id != "E1", 5, 2)
        self.assertEqual({e.show_id for e in test}, {"C", "D"})
        self.assertTrue({e.show_id for e in fit}.isdisjoint({"C", "D"}))
        self.assertEqual([e.episode_id for e in fit], ["E0", "E4", "E2", "E5", "E3"])


if __name__ == "__main__":
    unittest.main()
