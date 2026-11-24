from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from qwen3_asr_diarization.contracts import ContractError, load_intervals, load_manifest


ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_fixture_manifest_resolves_audio_and_allows_human_overlap(self) -> None:
        episodes = load_manifest(ROOT / "fixtures/manifest.jsonl", ROOT / "fixtures")
        intervals = load_intervals(ROOT / "fixtures/intervals.jsonl", episodes)

        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0].duration_s, 12.37)
        self.assertEqual(len(intervals), 4)
        self.assertLess(intervals[1].start_s, intervals[2].end_s)
        self.assertEqual(intervals[0].kind, "silence")
        self.assertEqual(intervals[-1].end_s, episodes[0].duration_s)

    def test_manifest_rejects_person_leakage_across_splits(self) -> None:
        base = {
            "show_id": "SHOW",
            "person_ids": ["PERSON_A"],
            "speaker_map": {"SPK0": "PERSON_A"},
            "duration_s": 10,
            "audio_path": "episode.wav",
            "sample_rate_hz": 16000,
            "channels": 1,
            "audio_sha256": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            manifest = Path(temporary_directory) / "manifest.jsonl"
            manifest.write_text(
                "\n".join(
                    json.dumps({**base, "episode_id": episode_id, "split": split})
                    for episode_id, split in (("E1", "train"), ("E2", "test"))
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ContractError, "both 'train' and 'test'"):
                load_manifest(manifest)

    def test_manifest_rejects_path_traversal(self) -> None:
        value = {
            "episode_id": "E1",
            "show_id": "SHOW",
            "person_ids": ["PERSON_A"],
            "speaker_map": {"SPK0": "PERSON_A"},
            "split": "train",
            "duration_s": 10,
            "audio_path": "../outside.wav",
            "sample_rate_hz": 16000,
            "channels": 1,
            "audio_sha256": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            manifest = Path(temporary_directory) / "manifest.jsonl"
            manifest.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "safe relative path"):
                load_manifest(manifest)

    def test_interval_beyond_episode_duration_is_rejected(self) -> None:
        episodes = load_manifest(ROOT / "fixtures/manifest.jsonl")
        invalid_interval = {
            "episode_id": "E_FIXTURE_001",
            "start_s": 12.0,
            "end_s": 12.38,
            "kind": "speech",
            "speaker_id": "SPK0",
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            intervals_path = Path(temporary_directory) / "intervals.jsonl"
            intervals_path.write_text(json.dumps(invalid_interval), encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "exceeds episode duration"):
                load_intervals(intervals_path, episodes)


if __name__ == "__main__":
    unittest.main()
