"""Inventory validation and durable audio-only YouTube ingest."""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Any
from urllib.parse import parse_qs, urlsplit

from qwen3_asr_diarization.ingest import ingest_audio

logger = logging.getLogger(__name__)

REQUIRED = {
    "episode_id",
    "source_url",
    "source_title",
    "permission_status",
    "permission_reference",
    "include_status",
    "proposed_split",
    "duration_s",
}


def youtube_id(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme == "https" and parsed.hostname == "youtu.be":
        candidate = parsed.path.removeprefix("/")
    elif (
        parsed.scheme == "https"
        and parsed.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}
        and parsed.path == "/watch"
    ):
        candidate = parse_qs(parsed.query).get("v", [""])[0]
    else:
        candidate = ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        raise ValueError("URL harus menunjuk ke satu video YouTube")
    return candidate


def inspect_inventory(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    ids: set[str] = set()
    videos: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if missing := REQUIRED.difference(fields):
            return [], [f"Kolom wajib belum ada: {', '.join(sorted(missing))}"]
        if len(fields) != len(set(fields)):
            return [], ["Header CSV berisi nama kolom duplikat."]
        for line, raw in enumerate(reader, start=2):
            try:
                if None in raw or any(value is None for value in raw.values()):
                    raise ValueError("jumlah kolom tidak cocok dengan header")
                row = {field: raw[field].strip() for field in REQUIRED}
                episode = row["episode_id"]
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", episode):
                    raise ValueError("episode_id tidak valid")
                video = youtube_id(row["source_url"])
                if episode.casefold() in ids or video in videos:
                    raise ValueError("episode_id atau ID video duplikat")
                ids.add(episode.casefold())
                videos.add(video)
                duration = float(row["duration_s"])
                if not math.isfinite(duration) or duration <= 0 or not row["source_title"]:
                    raise ValueError("judul atau durasi tidak valid")
                status = row["include_status"].lower()
                if status not in {"include", "included", "exclude", "excluded"}:
                    raise ValueError("include_status harus included atau excluded")
                eligible = False
                reason = "Di luar korpus aktif"
                if status in {"include", "included"}:
                    if row["proposed_split"] not in {"train", "dev", "test"}:
                        raise ValueError("split episode aktif harus train, dev, atau test")
                    eligible = row["permission_status"].lower() == "confirmed" and bool(
                        row["permission_reference"]
                    )
                    reason = "" if eligible else "Izin atau rujukan belum terkonfirmasi"
                rows.append(
                    {
                        "episode_id": episode,
                        "video_id": video,
                        "title": row["source_title"],
                        "split": row["proposed_split"],
                        "duration_s": duration,
                        "eligible": eligible,
                        "reason": reason,
                    }
                )
            except ValueError as exc:
                errors.append(f"Baris {line}: {exc}")
    if not rows and not errors:
        errors.append("CSV belum berisi episode.")
    return rows, errors


class IngestQueue:
    def __init__(self, root: Path):
        self.root = root
        self.inventory = root / "inventory.csv"
        self.cookies = root / "private" / "youtube-cookies.txt"
        self.raw = root / "raw" / "youtube"
        self.wav = root / "wav16k"
        self.receipts = root / "receipts"
        self.database = root / "youtube-ingest.sqlite"
        self.stop = Event()
        self.wake = Event()

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    def initialize(self) -> None:
        with closing(self.connect()) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    episode_id TEXT PRIMARY KEY COLLATE NOCASE,
                    video_id TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    progress REAL,
                    detail TEXT,
                    duration_s REAL
                )
            """)
            db.execute("""
                UPDATE jobs SET status='queued', progress=NULL, detail=NULL
                WHERE status IN ('downloading', 'normalizing')
            """)

    def jobs(self) -> list[dict[str, Any]]:
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute("SELECT * FROM jobs ORDER BY rowid")]

    def enqueue(self, rows: list[dict[str, Any]]) -> int:
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            changed = 0
            for row in rows:
                existing = db.execute(
                    """
                    SELECT episode_id, video_id FROM jobs
                    WHERE episode_id=? OR video_id=?
                """,
                    (row["episode_id"], row["video_id"]),
                ).fetchall()
                if any(
                    old["episode_id"] != row["episode_id"] or old["video_id"] != row["video_id"]
                    for old in existing
                ):
                    raise ValueError(
                        f"{row['episode_id']}: ID episode atau video berubah sejak diantrekan."
                    )
                result = db.execute(
                    """
                    INSERT INTO jobs (episode_id, video_id, title)
                    VALUES (:episode_id, :video_id, :title)
                    ON CONFLICT(episode_id) DO UPDATE
                    SET status='queued', progress=NULL, detail=NULL, duration_s=NULL
                    WHERE jobs.status='failed'
                """,
                    row,
                )
                changed += result.rowcount
            db.commit()
        self.wake.set()
        return changed

    def update(
        self,
        episode: str,
        status: str,
        progress: float | None = None,
        detail: str | None = None,
        duration: float | None = None,
    ) -> None:
        with closing(self.connect()) as db:
            db.execute(
                """
                UPDATE jobs SET status=?, progress=?, detail=?, duration_s=? WHERE episode_id=?
            """,
                (status, progress, detail, duration, episode),
            )

    def run(self) -> None:
        while not self.stop.is_set():
            self.wake.clear()
            with closing(self.connect()) as db:
                job = db.execute("""
                    SELECT * FROM jobs WHERE status='queued' ORDER BY rowid LIMIT 1
                """).fetchone()
            if job is None:
                self.wake.wait(timeout=1)
                continue
            episode = job["episode_id"]
            try:
                rows, errors = inspect_inventory(self.inventory)
                if errors or not any(
                    row["eligible"]
                    and row["episode_id"] == episode
                    and row["video_id"] == job["video_id"]
                    for row in rows
                ):
                    raise ValueError("Episode tidak lagi memenuhi syarat pada inventaris.")
                self.update(episode, "downloading")
                source = self.download(episode, job["video_id"])
                self.update(episode, "normalizing", 100)
                receipt = ingest_audio(source, self.wav)
                self.receipts.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=self.receipts) as directory:
                    temporary = Path(directory) / "receipt.json"
                    temporary.write_text(
                        json.dumps(asdict(receipt), indent=2) + "\n",
                        encoding="utf-8",
                    )
                    destination = self.receipts / f"{episode}.json"
                    try:
                        destination.hardlink_to(temporary)
                    except FileExistsError:
                        existing = json.loads(destination.read_text(encoding="utf-8-sig"))
                        if existing.get("audio_sha256") != receipt.audio_sha256:
                            raise ValueError(
                                "Receipt yang sudah ada merujuk ke WAV berbeda."
                            ) from None
                self.update(episode, "complete", 100, duration=receipt.duration_s)
            except Exception as exc:
                logger.exception("Ingest gagal untuk %s", episode)
                self.update(episode, "failed", detail=str(exc)[:500])

    def download(self, episode: str, video: str) -> Path:
        last_progress = 0.0

        def progress(percent: float | None, received: int) -> None:
            nonlocal last_progress
            if time.monotonic() - last_progress >= 1:
                self.update(episode, "downloading", percent, f"{received / 1048576:.1f} MiB")
                last_progress = time.monotonic()

        return download_audio(video, self.raw, self.cookies, progress)[0]


def download_audio(
    video: str,
    raw: Path,
    cookies: Path,
    progress: Callable[[float | None, int], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Download the best audio-only stream of one video into raw/<video>.<ext>.

    progress(percent, bytes) is called from yt-dlp's hook and may raise to abort.
    """
    from yt_dlp import YoutubeDL

    raw.mkdir(parents=True, exist_ok=True)
    raw = raw.resolve()
    finished: Path | None = None

    def hook(event: dict[str, Any]) -> None:
        nonlocal finished
        if event["status"] == "finished":
            finished = Path(event["filename"])
        if event["status"] == "downloading" and progress is not None:
            total = event.get("total_bytes") or event.get("total_bytes_estimate")
            received = event.get("downloaded_bytes", 0)
            progress(min(100, 100 * received / total) if total else None, received)

    with tempfile.TemporaryDirectory() as directory:
        jar = Path(directory) / "cookies.txt"
        # yt-dlp may update its cookie jar. Keep the configured file untouched.
        shutil.copyfile(cookies, jar)
        options = {
            "cookiefile": str(jar),
            "format": "bestaudio",
            "noplaylist": True,
            "outtmpl": str(raw / f"{video}.%(ext)s"),
            "quiet": True,
            "noprogress": True,
            "color": "never",
            "progress_hooks": [hook],
            "socket_timeout": 30,
            "retries": 3,
            "continuedl": True,
            "overwrites": False,
        }
        if shutil.which("node"):
            options["js_runtimes"] = {"deno": {}, "node": {}}
        with YoutubeDL(options) as downloader:
            info = downloader.extract_info(f"https://www.youtube.com/watch?v={video}")
    if info.get("id") != video or info.get("vcodec") != "none":
        raise ValueError("Hasil yt-dlp bukan stream audio dari video yang diminta.")
    if finished is None:
        paths = [item.get("filepath") for item in info.get("requested_downloads", [])]
        if len(paths) == 1 and paths[0]:
            finished = Path(paths[0])
    if finished is None or finished.resolve().parent != raw or not finished.is_file():
        raise ValueError("File audio hasil unduhan tidak ditemukan.")
    return finished, info
