"""Examples from the project guide and attribution fallback cases."""

import unittest

from qwen3_asr_diarization.attribution import attribute_words
from qwen3_asr_diarization.grid import Frame


class AttributionTests(unittest.TestCase):
    def test_guide_example_uses_partial_frame_duration(self) -> None:
        words = [{"word_id": "w1", "text": "iya", "start_s": 0, "end_s": 0.12}]
        probabilities = [(0.55, 0.49), (0.20, 0.95)]
        options = {"sample_count": 2560, "speaker_slots": ("SPK0", "SPK1")}
        (majority,) = attribute_words(words, probabilities, method="duration-majority", **options)
        (average,) = attribute_words(words, probabilities, method="mean-probability", **options)
        self.assertEqual(majority["speaker_slot"], "SPK0")
        self.assertEqual(average["speaker_slot"], "SPK1")
        self.assertEqual(average["text"], words[0]["text"])

    def test_tie_overlap_and_fallback_preserve_word_order(self) -> None:
        words = [
            {"word_id": "w2", "text": "betul", "start_s": 0, "end_s": 0.04},
            {"word_id": "w1", "text": "iya", "start_s": None, "end_s": None},
            {"word_id": "w3", "text": "ya", "start_s": -1, "end_s": 0.03},
        ]
        result = attribute_words(
            words,
            [(0.7, 0.7), (0.9, 0.1)],
            sample_count=1920,
            speaker_slots=("SPK1", "SPK0"),
            method="duration-majority",
            fallback_spans={"w1": Frame(1280, 1920)},
        )
        self.assertEqual([item["word_id"] for item in result], ["w2", "w1", "w3"])
        self.assertEqual([item["speaker_slot"] for item in result], ["SPK0", "SPK1", "SPK0"])
        self.assertTrue(result[0]["overlap"])
        self.assertTrue(result[0]["attribution_tie_break"])
        self.assertEqual(result[1]["alignment_status"], "fallback")
        self.assertEqual(result[1]["end_s"], 0.12)
        self.assertEqual(result[2]["attribution_fallback"], "lowest-slot-no-valid-time")
        self.assertIsNone(result[2]["start_s"])
