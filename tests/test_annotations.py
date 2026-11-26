"""Acceptance checks for annotation revisions and exports."""

import json
import tempfile
import unittest
from pathlib import Path

from qwen3_asr_diarization.annotations import AnnotationStore, RevisionConflict, export_revision
from qwen3_asr_diarization.contracts import (
    ContractError,
    load_intervals,
    load_manifest,
    load_uem,
    load_words,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class AnnotationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="annotation store ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.db = self.root / "editor.sqlite"
        (self.episode,) = load_manifest(FIXTURES / "manifest.jsonl", FIXTURES)
        self.intervals = load_intervals(FIXTURES / "intervals.jsonl", [self.episode])
        self.words = load_words(FIXTURES / "words.jsonl", [self.episode])
        self.words[0]["provenance"] = "aligner"
        self.store = AnnotationStore(self.db)
        self.id = self.episode.episode_id

    def test_import_edit_retry_conflict_and_pinned_export(self) -> None:
        first = self.store.import_draft(self.episode, self.intervals, self.words)
        self.assertEqual(first["revision"], 1)
        first["turns"][0]["text"] = "iya benar"
        first["words"][0]["text"] = "benar"
        args = {
            "base_revision": 1,
            "author": "reviewer",
            "turns": first["turns"],
            "words": first["words"],
        }
        updated = self.store.autosave(self.id, operation_id="edit-1", **args)
        reopened = AnnotationStore(self.db)
        self.assertEqual(reopened.read(self.id), updated)
        self.assertEqual(updated["words"][0]["timing_source"], "aligner")
        self.assertEqual(updated["words"][0]["text_source"], "human")
        self.assertTrue(updated["words"][0]["needs_review"])
        self.assertEqual(reopened.autosave(self.id, operation_id="edit-1", **args), updated)
        with self.assertRaises(RevisionConflict):
            reopened.autosave(self.id, operation_id="other-edit", **args)
        self.assertEqual(reopened.import_draft(self.episode, self.intervals, self.words), updated)

        for revision, expected in ((1, "iya"), (2, "iya benar")):
            directory = self.root / f"bundle-{revision}"
            export_revision(reopened.read(self.id, revision), directory)
            (exported,) = load_manifest(directory / "manifest.jsonl", FIXTURES)
            turns = load_intervals(directory / "transcript.jsonl", [exported])
            words = load_words(directory / "words.jsonl", [exported])
            self.assertEqual(turns[0].text, expected)
            self.assertEqual(turns[0].start_s, 2.0)
            self.assertEqual(words[0]["timing_source"], "aligner")
            self.assertEqual(load_uem(directory / "uem.jsonl", [exported])[0][2], 12.37)
            metadata = json.loads((directory / "manifest.jsonl").read_text())
            self.assertEqual(metadata["annotation_revision"], revision)
            self.assertEqual(len((directory / "diar.rttm").read_text().splitlines()), 3)
            segments = json.loads((directory / "transcript.seglst.json").read_text())
            self.assertEqual(segments[0]["words"], expected)
            self.assertEqual(segments[1]["speaker"], "SPK1")

    def test_unassigned_words_and_incomplete_review_block_finalization(self) -> None:
        untimed = {
            **self.words[0],
            "word_id": "extra",
            "start_s": None,
            "end_s": None,
            "alignment_status": "failed",
        }
        snapshot = self.store.import_draft(self.episode, self.intervals, [*self.words, untimed])
        self.assertEqual(len(snapshot["words"]), 3)
        self.assertIsNone(snapshot["words"][-1]["turn_id"])
        args = {"base_revision": 1, "operation_id": "final", "author": "reviewer", "finalize": True}
        with self.assertRaisesRegex(ContractError, "pending word reviews"):
            self.store.autosave(self.id, turns=snapshot["turns"], words=snapshot["words"], **args)
        snapshot["words"][-1].update(turn_id=snapshot["turns"][0]["turn_id"], needs_review=False)
        with self.assertRaisesRegex(ContractError, "review must cover"):
            self.store.autosave(self.id, turns=snapshot["turns"], words=snapshot["words"], **args)
        self.assertEqual(self.store.read(self.id)["revision"], 1)
        full = [{"start_sample": 0, "end_sample": 197920}]
        finalized = self.store.autosave(
            self.id,
            turns=snapshot["turns"],
            words=snapshot["words"],
            reviewed_ranges={"diarization": full, "transcript": full},
            **args,
        )
        self.assertTrue(finalized["finalized"])
        self.assertEqual(finalized["revision"], 2)
