"""Exercise persistent teacher queue behavior without loading GPU models."""

import logging
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any
from unittest.mock import patch

from qwen3_asr_diarization.teacher_smoke import TeacherSmoke


class TeacherQueueTests(unittest.TestCase):
    def test_queue_skips_duplicates_and_recovers_pending_jobs(self) -> None:
        episodes: dict[str, dict[str, Any]] = {
            episode: {"title": episode, "record": {"episode_id": episode}}
            for episode in ("EP001", "EP002", "EP003")
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            teacher = TeacherSmoke(root / "data", root / "runs")
            entered = Event()
            called: list[str] = []

            def interrupted(_path: Path, run: dict[str, Any]) -> None:
                called.append(run["episode_id"])
                entered.set()
                if teacher.stop.wait(timeout=5):
                    raise RuntimeError("interrupted")
                raise AssertionError("worker did not receive shutdown")

            with (
                patch.object(teacher, "episodes", return_value=episodes),
                patch.object(teacher, "missing_models", return_value=[]),
                patch.object(teacher, "draft", side_effect=interrupted),
                self.assertLogs("qwen3_asr_diarization.teacher_smoke", level=logging.ERROR),
            ):
                try:
                    self.assertEqual(teacher.enqueue_training_drafts("scicom")["queued"], 3)
                    self.assertTrue(entered.wait(timeout=5))
                    self.assertEqual(teacher.enqueue_training_drafts("qwen3")["queued"], 0)
                    self.assertEqual(
                        sorted(run["status"] for run in teacher.history()),
                        ["queued", "queued", "teacher"],
                    )
                finally:
                    teacher.shutdown()
            self.assertEqual(called, ["EP001"])

            restored = TeacherSmoke(root / "data", root / "runs")

            def complete(path: Path, run: dict[str, Any]) -> None:
                called.append(run["episode_id"])
                self.assertEqual(run["aligner"], "scicom")
                draft = path / "draft"
                draft.mkdir()
                for name in ("manifest.jsonl", "transcript.jsonl"):
                    (draft / name).touch()

            with patch.object(restored, "draft", side_effect=complete):
                restored.recover()
                worker = restored.worker
                if worker:
                    worker.join(timeout=5)
                    self.assertFalse(worker.is_alive())
            self.assertEqual(called, ["EP001", "EP002", "EP003"])
            runs = {run["episode_id"]: run["status"] for run in restored.history()}
            self.assertEqual(
                runs, {"EP001": "interrupted", "EP002": "complete", "EP003": "complete"}
            )
