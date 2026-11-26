"""Regression coverage for portable ingest and split audits."""

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from qwen3_asr_diarization.contracts import load_manifest
from qwen3_asr_diarization.ingest import audit_split, ingest_audio

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class IngestTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_ingest_reuses_normalized_audio_from_different_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ingest test ") as temporary:
            root = Path(temporary)
            source = root / "second source.wav"
            original = FIXTURES / "fixture_silence_overlap_partial.wav"
            shutil.copyfile(original, source)
            first = ingest_audio(original, root / "normalized audio")
            second = ingest_audio(source, root / "normalized audio")
            self.assertFalse(first.reused)
            self.assertEqual(second, replace(first, reused=True))
            self.assertEqual((first.sample_rate_hz, first.channels), (16000, 1))
            self.assertEqual(first.sample_count, 197920)

    def test_audit_finds_transitive_component_across_shows_and_splits(self) -> None:
        first = load_manifest(FIXTURES / "manifest.jsonl")[0]
        bridge = replace(
            first,
            episode_id="E2",
            show_id="OTHER",
            split="dev",
            person_ids=("PERSON_B", "PERSON_C"),
            audio_sha256="b" * 64,
        )
        last = replace(first, episode_id="E3", split="test", person_ids=("PERSON_C",))
        report, valid = audit_split([last, first, bridge])
        self.assertFalse(valid)
        self.assertEqual(
            report["components"],
            [
                {
                    "episode_ids": ["E2", "E3", first.episode_id],
                    "splits": ["dev", "test", "train"],
                    "duration_s": 3 * first.duration_s,
                }
            ],
        )
        self.assertEqual(
            report["person_intersections"],
            {"train/dev": ["PERSON_B"], "train/test": [], "dev/test": ["PERSON_C"]},
        )
        self.assertEqual(report["duplicate_audio"], {first.audio_sha256: ["E3", first.episode_id]})
