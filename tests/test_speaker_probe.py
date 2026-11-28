"""The speaker probe separates informative features from speaker-blind ones."""

import unittest

import torch

from qwen3_asr_diarization.contracts import IntervalRecord
from qwen3_asr_diarization.speaker_probe import (
    balanced_accuracy,
    probe,
    segment_runs,
    speaker_frames,
    split_by_time,
    summarize,
)


def turns(seconds: float = 600, turn: float = 3.0, gap: float = 0.4) -> list[IntervalRecord]:
    """Two speakers alternating every 3 s with short pauses, plus a rare third voice."""
    items, start, index = [], 0.0, 0
    while start + turn <= seconds:
        speaker = ("SPK0", "SPK1")[index % 2]
        items.append(IntervalRecord("EP", start, start + turn - gap, speaker, "speech"))
        start += turn
        index += 1
    items.append(IntervalRecord("EP", 10.0, 11.0, "SPK2", "speech"))
    return items


class SpeakerProbeTests(unittest.TestCase):
    def test_frames_keep_only_single_speaker_frames_of_the_top_two(self) -> None:
        labelled = speaker_frames(turns(), frames=7500)
        assert labelled is not None
        self.assertEqual(set(labelled.speakers), {"SPK0", "SPK1"})
        # 0.0-2.6 s is SPK0: centres 0.04 .. 2.52 s are frames 0 .. 31.
        first = labelled.index[:32]
        self.assertTrue(torch.equal(first, torch.arange(32)))
        self.assertNotIn(130, labelled.index.tolist())  # 10.4 s: SPK1 and SPK2 overlap
        self.assertIsNone(speaker_frames(turns(seconds=60), frames=750))  # < 60 s each

    def test_split_is_temporal_with_a_gap(self) -> None:
        labelled = speaker_frames(turns(), frames=7500)
        assert labelled is not None
        split = split_by_time(labelled)
        assert split is not None
        train, test = split
        self.assertGreaterEqual(
            int(labelled.index[test].min()) - int(labelled.index[train].max()), 125
        )

    def test_probe_scores_identity_high_and_noise_near_chance(self) -> None:
        torch.manual_seed(0)
        labelled = speaker_frames(turns(), frames=7500)
        assert labelled is not None
        split = split_by_time(labelled)
        assert split is not None
        noise = torch.randn(7500, 64)
        speaker = torch.zeros(7500)
        speaker[labelled.index] = labelled.label.float() * 2 - 1
        informative = noise.clone()
        informative[:, :4] += 0.6 * speaker[:, None]
        good = probe(informative, labelled, split)
        blind = probe(noise, labelled, split)
        self.assertGreater(good["frame"], 0.8)
        self.assertGreater(good["segment_1s"], good["frame"])
        self.assertLess(abs(blind["frame"] - 0.5), 0.08)
        summary = summarize([{"good": good, "blind": blind}])
        self.assertEqual(summary["good"]["frame_mean"], good["frame"])

    def test_helpers(self) -> None:
        self.assertEqual(
            balanced_accuracy(torch.tensor([0, 0, 0, 1]), torch.tensor([0, 0, 0, 1])), 1
        )
        self.assertEqual(
            balanced_accuracy(torch.tensor([0, 0, 0, 0]), torch.tensor([0, 0, 0, 1])), 0.5
        )
        index = torch.tensor([*range(30), *range(40, 52)])
        label = torch.tensor([0] * 30 + [1] * 12)
        self.assertEqual([len(c) for c in segment_runs(index, label)], [12, 12, 12])


if __name__ == "__main__":
    unittest.main()
