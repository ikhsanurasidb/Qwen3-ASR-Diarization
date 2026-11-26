"""Teacher draft must remain importable even with a teacher-only speaker slot."""

import tempfile
import unittest
from pathlib import Path

from qwen3_asr_diarization.annotations import AnnotationStore
from qwen3_asr_diarization.contracts import load_intervals, load_manifest, load_words
from qwen3_asr_diarization.teacher import FixtureTeacher, write_teacher_draft

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class TeacherTests(unittest.TestCase):
    def test_fixture_can_be_imported_without_assigning_global_identifiers(self) -> None:
        (episode,) = load_manifest(FIXTURES / "manifest.jsonl", FIXTURES)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle = root / "bundle"
            write_teacher_draft(
                episode,
                FIXTURES / episode.audio_path,
                bundle,
                asr=FixtureTeacher,
                aligner=FixtureTeacher,
                diarizer=FixtureTeacher,
                configuration={"mode": "fixture"},
            )
            episodes = load_manifest(bundle / "manifest.jsonl", FIXTURES)
            self.assertEqual(episodes[0].person_ids, episode.person_ids)
            self.assertEqual(episodes[0].draft_speaker_slots, ("SPK2",))
            snapshot = AnnotationStore(root / "draft.sqlite").import_draft(
                episodes[0],
                load_intervals(bundle / "transcript.jsonl", episodes),
                load_words(bundle / "words.jsonl", episodes),
            )
            self.assertFalse(snapshot["finalized"])
            self.assertEqual([word["text"] for word in snapshot["words"]], ["iya", "betul", "ya"])
            self.assertEqual(snapshot["words"][0]["timing_source"], "aligner")
