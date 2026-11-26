"""Acceptance cases for the sample-based training and evaluation grid."""

import unittest
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

from qwen3_asr_diarization.contracts import IntervalRecord, load_manifest
from qwen3_asr_diarization.grid import episode_frames, training_windows

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "manifest.jsonl"


class GridTests(unittest.TestCase):
    def test_overlap_tied_onset_and_partial_padding(self) -> None:
        episode = replace(load_manifest(FIXTURE)[0], duration_s=11.0)
        annotations = [
            IntervalRecord(episode.episode_id, 10.88, 10.98, "SPK1", "speech"),
            IntervalRecord(episode.episode_id, 10.88, 11.0, "SPK0", "speech"),
        ]
        (window,) = training_windows(episode, annotations)
        self.assertEqual(window.speaker_slots, ("SPK0", "SPK1", None, None))
        self.assertEqual(
            window.targets[135:139], ((0, 0, 0, 0), (1, 1, 0, 0), (1, 1, 0, 0), (0, 0, 0, 0))
        )
        self.assertEqual(window.mask[136:139], (True, True, False))

    def test_same_speaker_overlap_does_not_count_twice(self) -> None:
        episode = load_manifest(FIXTURE)[0]
        interval = IntervalRecord(episode.episode_id, 0.0, 0.03, "SPK0", "speech")
        (window,) = training_windows(episode, [interval, interval])
        self.assertEqual(window.targets[0], (0, 0, 0, 0))

    def test_windows_stride_and_eval_covers_every_sample_once(self) -> None:
        episode = replace(load_manifest(FIXTURE)[0], duration_s=61.03)
        windows = list(training_windows(episode, []))
        self.assertEqual([window.offset_sample for window in windows], [0, 480000, 960000])
        self.assertEqual([window.valid_samples for window in windows], [960000, 496480, 16480])
        for sample_count in (16000, 16480, 960000):
            frames = list(episode_frames(sample_count))
            self.assertEqual(sum(frame.valid_samples for frame in frames), sample_count)
            self.assertEqual(frames[0].start_sample, 0)
            self.assertEqual(frames[-1].end_sample, sample_count)
            self.assertTrue(all(a.end_sample == b.start_sample for a, b in pairwise(frames)))
