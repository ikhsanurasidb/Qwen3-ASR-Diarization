"""Frame-level DER, best speaker mapping and threshold-free discrimination."""

import tempfile
import unittest
from pathlib import Path

import numpy

from qwen3_asr_diarization.rttm_compare import auc, compare, render


def rttm(path: Path, rows: list[tuple[float, float, str]]) -> Path:
    path.write_text(
        "".join(
            f"SPEAKER EP 1 {start:.2f} {end - start:.2f} <NA> <NA> {speaker} <NA> <NA>\n"
            for start, end, speaker in rows
        ),
        encoding="utf-8",
    )
    return path


class CompareTests(unittest.TestCase):
    def test_der_parts_and_label_permutation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = rttm(root / "ref.rttm", [(0, 10, "A"), (10, 20, "B")])
            # Same turns with swapped labels, B's turn ends 2 s early, 1 s false alarm.
            hypothesis = rttm(
                root / "hyp.rttm", [(0, 10, "SPK1"), (10, 18, "SPK0"), (20, 21, "SPK0")]
            )
            report = compare(reference, hypothesis)
            overall = report["overall"]
            self.assertEqual(report["mapping"], {"A": "SPK1", "B": "SPK0"})
            self.assertAlmostEqual(overall["miss"], 0.10, places=3)
            self.assertAlmostEqual(overall["false_alarm"], 0.05, places=3)
            self.assertAlmostEqual(overall["confusion"], 0.0, places=3)
            self.assertAlmostEqual(overall["der"], 0.15, places=3)
            self.assertIn("DER 15.0%", render(report))

    def test_confusion_when_one_hypothesis_speaker_covers_both(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = rttm(root / "ref.rttm", [(0, 10, "A"), (10, 20, "B")])
            hypothesis = rttm(root / "hyp.rttm", [(0, 20, "SPK0")])
            overall = compare(reference, hypothesis)["overall"]
            self.assertAlmostEqual(overall["confusion"], 0.5, places=3)
            self.assertAlmostEqual(overall["miss"], 0.0, places=3)

    def test_discrimination_auc_ignores_the_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = rttm(root / "ref.rttm", [(0, 8, "A"), (8, 16, "B")])
            hypothesis = rttm(root / "hyp.rttm", [(0, 16, "SPK0"), (8, 9, "SPK1")])
            frames = 200  # 16 s at 80 ms
            probabilities = numpy.zeros((frames, 4), dtype=numpy.float32)
            probabilities[:, 0] = 0.6
            probabilities[:100, 1] = 0.30  # A: slot 1 low
            probabilities[100:, 1] = 0.40  # B: slot 1 higher, though never above 0.5
            report = compare(reference, hypothesis, probabilities=probabilities)
            discrimination = report["discrimination"]
            self.assertEqual(discrimination["slots"], [0, 1])
            self.assertAlmostEqual(discrimination["auc"], 1.0)
            self.assertAlmostEqual(auc(numpy.array([1.0, 1.0]), numpy.array([1.0])), 0.5)


if __name__ == "__main__":
    unittest.main()
