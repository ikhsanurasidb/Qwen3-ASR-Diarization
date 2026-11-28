"""Inference may use held-out episodes and ad-hoc YouTube links without touching training."""

import csv
import json
import logging
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import Any
from unittest.mock import patch

from qwen3_asr_diarization import teacher_smoke
from qwen3_asr_diarization.ingest import AudioReceipt
from qwen3_asr_diarization.teacher_smoke import INFERENCE_SPLITS, TeacherSmoke

VIDEOS = {"EP001": "aaaaaaaaaaa", "EP002": "bbbbbbbbbbb", "EP003": "ccccccccccc"}
SPLITS = {"EP001": "train", "EP002": "dev", "EP003": "test"}


def receipt(name: str) -> AudioReceipt:
    return AudioReceipt(f"{name}.wav", "0" * 64, "1" * 64, 16000, 1, 16000 * 60, 60.0, False)


def build(root: Path) -> TeacherSmoke:
    data = root / "data"
    (data / "wav16k").mkdir(parents=True)
    (data / "receipts").mkdir()
    (data / "private").mkdir()
    (data / "private" / "youtube-cookies.txt").write_text("# cookies\n", encoding="utf-8")
    with (data / "inventory.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            [
                "episode_id",
                "show_id",
                "source_url",
                "source_title",
                "permission_status",
                "permission_reference",
                "include_status",
                "proposed_split",
                "duration_s",
                "person_ids",
            ],
        )
        writer.writeheader()
        for episode, video in VIDEOS.items():
            writer.writerow(
                {
                    "episode_id": episode,
                    "show_id": f"SHOW_{episode}",
                    "source_url": f"https://www.youtube.com/watch?v={video}",
                    "source_title": f"Title {episode}",
                    "permission_status": "confirmed",
                    "permission_reference": "ref",
                    "include_status": "included",
                    "proposed_split": SPLITS[episode],
                    "duration_s": "60",
                    "person_ids": f"{episode}A|{episode}B",
                }
            )
    for episode in VIDEOS:
        if episode == "EP003":
            continue  # listed in the inventory but not ingested yet
        item = receipt(episode)
        (data / "wav16k" / item.audio_path).write_bytes(b"RIFF")
        record = {
            key: getattr(item, key)
            for key in (
                "audio_path",
                "audio_sha256",
                "duration_s",
                "sample_rate_hz",
                "channels",
                "sample_count",
            )
        }
        (data / "receipts" / f"{episode}.json").write_text(json.dumps(record), encoding="utf-8")
    return TeacherSmoke(data, root / "runs")


def wait(teacher: TeacherSmoke) -> None:
    worker = teacher.worker
    if worker:
        worker.join(timeout=10)
        assert not worker.is_alive()


class InferenceSourceTests(unittest.TestCase):
    def test_teacher_sees_train_only_and_inference_sees_held_out(self) -> None:
        with TemporaryDirectory() as directory:
            teacher = build(Path(directory))
            self.assertEqual(list(teacher.episodes()), ["EP001"])
            held_out = teacher.episodes(INFERENCE_SPLITS)
            self.assertEqual(
                {k: v["split"] for k, v in held_out.items()},
                {
                    "EP001": "train",
                    "EP002": "dev",
                },
            )
            self.assertEqual(held_out["EP002"]["record"]["split"], "dev")

            with (
                patch.object(teacher, "missing_models", return_value=[]),
                patch.object(teacher, "infer") as infer,
            ):
                state = teacher.start_inference("EP002", "modular", "block24", None, False, 0.5)
                wait(teacher)
            self.assertEqual(state["split"], "dev")
            infer.assert_called_once()
            with self.assertRaises(ValueError):
                teacher.start("EP002")  # teacher drafts stay on train

    def test_youtube_link_downloads_then_infers(self) -> None:
        with TemporaryDirectory() as directory:
            teacher = build(Path(directory))
            seen: list[dict[str, Any]] = []

            def download(video: str, raw: Path, cookies: Path, progress: Any) -> Any:
                self.assertEqual(cookies, teacher.cookies)
                progress(50.0, 10)
                raw.mkdir(parents=True, exist_ok=True)
                (raw / f"{video}.webm").write_bytes(b"x")
                return raw / f"{video}.webm", {"title": "Video baru"}

            def infer(path: Path, state: dict[str, Any]) -> None:
                seen.append(json.loads((path / "manifest.jsonl").read_text(encoding="utf-8")))

            with (
                patch.object(teacher, "missing_models", return_value=[]),
                patch.object(teacher_smoke, "find_spec", return_value=object()),
                patch.object(teacher_smoke.shutil, "which", return_value="/usr/bin/ffmpeg"),
                patch.object(teacher_smoke, "download_audio", side_effect=download),
                patch.object(teacher_smoke, "ingest_audio", return_value=receipt("new")),
                patch.object(teacher, "infer", side_effect=infer),
            ):
                state = teacher.start_youtube_inference(
                    "https://youtu.be/ddddddddddd", "untrained", "block24", None, False, 0.5
                )
                self.assertEqual(state["status"], "downloading")
                wait(teacher)
            final = teacher.state(state["run_id"])
            self.assertEqual(final["status"], "complete")
            self.assertEqual(final["title"], "Video baru")
            self.assertEqual(final["split"], "youtube")
            self.assertEqual(seen[0]["episode_id"], "YT-ddddddddddd")
            self.assertEqual(seen[0]["show_id"], "ADHOC_YOUTUBE")
            # Ad-hoc audio never enters the teacher or training episode lists.
            self.assertNotIn("YT-ddddddddddd", teacher.episodes(INFERENCE_SPLITS))

    def test_known_link_reuses_ingested_audio_and_unknown_split_is_kept(self) -> None:
        with TemporaryDirectory() as directory:
            teacher = build(Path(directory))
            with (
                patch.object(teacher, "missing_models", return_value=[]),
                patch.object(teacher_smoke, "download_audio") as download,
                patch.object(teacher, "infer"),
            ):
                state = teacher.start_youtube_inference(
                    "https://www.youtube.com/watch?v=bbbbbbbbbbb",
                    "modular",
                    "block24",
                    None,
                    False,
                    0.5,
                )
                wait(teacher)
            download.assert_not_called()
            self.assertEqual((state["episode_id"], state["split"]), ("EP002", "dev"))

            # EP003 is a test episode that has not been ingested: download, keep its split.
            with (
                patch.object(teacher, "missing_models", return_value=[]),
                patch.object(teacher_smoke, "find_spec", return_value=object()),
                patch.object(teacher_smoke.shutil, "which", return_value="/usr/bin/ffmpeg"),
                patch.object(teacher_smoke, "download_audio", side_effect=RuntimeError("403")),
                patch.object(teacher, "infer") as infer,
                self.assertLogs("qwen3_asr_diarization.teacher_smoke", level=logging.ERROR),
            ):
                state = teacher.start_youtube_inference(
                    "https://www.youtube.com/watch?v=ccccccccccc",
                    "modular",
                    "block24",
                    None,
                    False,
                    0.5,
                )
                wait(teacher)
            infer.assert_not_called()
            final = teacher.state(state["run_id"])
            self.assertEqual((final["status"], final["split"]), ("failed", "test"))
            self.assertIn("403", final["error"])

    def test_single_episode_can_be_queued_while_gpu_is_busy(self) -> None:
        with TemporaryDirectory() as directory:
            teacher = build(Path(directory))
            with (
                patch.object(teacher, "missing_models", return_value=[]),
                patch.object(teacher, "start_worker"),
            ):
                teacher.worker = Thread(target=lambda: None)  # pretend training is running
                with self.assertRaises(ValueError):
                    teacher.enqueue_training_drafts("scicom", "full", "EP002")  # dev, not train
                self.assertEqual(
                    teacher.enqueue_training_drafts("scicom", "sortformer-only", "EP001"),
                    {"queued": 1, "skipped": 0},
                )
                self.assertEqual(
                    teacher.enqueue_training_drafts("scicom", "full", "EP001"),
                    {"queued": 0, "skipped": 1},
                )
            (run,) = teacher.history()
            self.assertEqual((run["episode_id"], run["status"]), ("EP001", "queued"))
            self.assertEqual(run["teacher_mode"], "sortformer-only")

    def test_rejects_non_video_links(self) -> None:
        with TemporaryDirectory() as directory:
            teacher = build(Path(directory))
            with self.assertRaises(ValueError):
                teacher.start_youtube_inference(
                    "https://example.com/watch?v=ddddddddddd",
                    "modular",
                    "block24",
                    None,
                    False,
                    0.5,
                )


if __name__ == "__main__":
    unittest.main()
