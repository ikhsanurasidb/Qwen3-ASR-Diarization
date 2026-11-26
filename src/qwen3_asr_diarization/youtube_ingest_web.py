"""Run the local YouTube ingest dashboard and its background worker."""

from __future__ import annotations

import argparse
import csv
import shutil
import sqlite3
from contextlib import asynccontextmanager, closing
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from threading import Thread
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from qwen3_asr_diarization.youtube_ingest import IngestQueue, inspect_inventory


def create_app(root: Path) -> FastAPI:
    queue = IngestQueue(root.resolve())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        queue.root.mkdir(parents=True, exist_ok=True)
        # Only one server may restore and process jobs for a given data directory.
        with closing(sqlite3.connect(queue.root / "youtube-worker.sqlite", timeout=0)) as lock:
            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                raise RuntimeError("Worker ingest sudah berjalan untuk folder data ini.") from exc
            queue.initialize()
            queue.stop.clear()
            worker = Thread(target=queue.run, name="youtube-ingest-worker")
            worker.start()
            try:
                yield
            finally:
                queue.stop.set()
                queue.wake.set()
                worker.join()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (
            files("qwen3_asr_diarization")
            .joinpath("youtube_ingest.html")
            .read_text(encoding="utf-8")
        )

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        errors: list[str] = []
        exists = queue.inventory.is_file()
        if exists:
            try:
                rows, errors = inspect_inventory(queue.inventory)
            except (OSError, UnicodeError, csv.Error) as exc:
                errors = [f"CSV gagal dibaca: {exc}"]
        return {
            "inventory_exists": exists,
            "errors": errors,
            "cookies_ready": queue.cookies.is_file(),
            "tools_ready": find_spec("yt_dlp") is not None and bool(shutil.which("ffmpeg")),
            "rows": rows,
            "jobs": queue.jobs(),
        }

    @app.post("/api/queue")
    def enqueue(episode_id: str | None = None, x_ingest_ui: str | None = Header(None)):
        # Cross-origin pages cannot set this header without an allowed CORS preflight.
        if x_ingest_ui != "1":
            raise HTTPException(403, "Permintaan harus berasal dari dashboard lokal.")
        state = status()
        if not state["inventory_exists"] or state["errors"]:
            raise HTTPException(409, "Perbaiki inventaris sebelum membuat antrean.")
        if not state["cookies_ready"] or not state["tools_ready"]:
            raise HTTPException(409, "Siapkan cookies, yt-dlp, dan FFmpeg terlebih dahulu.")
        rows = [
            row
            for row in state["rows"]
            if row["eligible"] and (episode_id is None or episode_id == row["episode_id"])
        ]
        if not rows:
            raise HTTPException(409, "Tidak ada episode aktif dengan izin terkonfirmasi.")
        try:
            return {"queued": queue.enqueue(rows)}
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    uvicorn.run(create_app(args.data_root), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
