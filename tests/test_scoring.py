"""Known-answer CPU scorer cases."""

import unittest
from importlib.util import find_spec

from qwen3_asr_diarization.scoring import Segment, score_episode


@unittest.skipUnless(find_spec("meeteval") and find_spec("pyannote"), "requires scoring extra")
class ScoringTests(unittest.TestCase):
    def test_identity_permutation_and_missing_predictions(self) -> None:
        segments = [Segment(0, 1, "A"), Segment(1, 2, "B")]
        rows = [
            {"start_time": 0, "end_time": 1, "speaker": "A", "words": "Satu, dua!"},
            {"start_time": 1, "end_time": 2, "speaker": "B", "words": "[OVERLAP] tiga"},
        ]
        swapped = [{**row, "speaker": {"A": "B", "B": "A"}[row["speaker"]]} for row in rows]
        exact = score_episode("E", segments, segments, [(0, 2)], rows, swapped)
        self.assertEqual(exact["der"]["0.0"]["missed_speech"], 0)
        self.assertEqual(exact["der"]["0.0"]["confusion"], 0)
        self.assertEqual(exact["cpwer"]["deletions"], 0)
        self.assertEqual(exact["cpwer"]["substitutions"], 0)
        incomplete = score_episode("E", segments, [], [(0, 2)], rows, swapped[:1])
        self.assertEqual(incomplete["der"]["0.0"]["missed_speech"], 2)
        self.assertEqual(incomplete["der"]["0.0"]["reference_speaker_seconds"], 2)
        self.assertEqual(incomplete["cpwer"]["deletions"], 1)
        self.assertEqual(incomplete["cpwer"]["reference_words"], 3)
        empty = score_episode("E", segments, [], [(0, 2)], rows, [])
        self.assertEqual(empty["cpwer"]["deletions"], 3)
