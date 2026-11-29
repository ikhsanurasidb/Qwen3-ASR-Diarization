"""Run the local YouTube ingest dashboard and its background worker."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sqlite3
from contextlib import asynccontextmanager, closing
from functools import lru_cache
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from threading import Thread
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from qwen3_asr_diarization.annotation_web import create_app as create_editor
from qwen3_asr_diarization.annotation_web import create_inference_viewer
from qwen3_asr_diarization.resources import ResourceMonitor
from qwen3_asr_diarization.teacher_smoke import ACTIVE_STATUSES, INFERENCE_SPLITS, TeacherSmoke
from qwen3_asr_diarization.youtube_ingest import IngestQueue, inspect_inventory

PREDICTION_FILES = (
    "asr_raw.json",
    "diar.rttm",
    "words_aligned.jsonl",
    "words_attributed.jsonl",
    "transcript.seglst.json",
    "activity.npz",
    "state_trace.json",
    "timing.json",
    "memory.json",
    "run_metadata.json",
)


def tail_log(log: Path) -> str:
    if not log.is_file():
        return ""
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 12000))
        return stream.read(12000).decode("utf-8", errors="replace").replace("\r", "\n")


def create_app(root: Path, runs: Path = Path("runs")) -> FastAPI:
    queue = IngestQueue(root.resolve())
    teacher = TeacherSmoke(queue.root, runs.resolve())
    monitor = ResourceMonitor(queue.root)
    assets = Path("annotation-web/dist").resolve()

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
            teacher.recover()
            queue.stop.clear()
            worker = Thread(target=queue.run, name="youtube-ingest-worker")
            worker.start()
            monitor.start()
            try:
                yield
            finally:
                monitor.shutdown()
                queue.stop.set()
                queue.wake.set()
                teacher.shutdown()
                worker.join()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def gpu_busy() -> bool:
        return teacher.worker is not None and teacher.worker.is_alive()

    def available_episodes(splits: frozenset[str] = frozenset({"train"})) -> list[dict[str, Any]]:
        return [
            {
                "id": episode,
                "title": item["title"],
                "split": item["split"],
                "duration_s": item["record"]["duration_s"],
            }
            for episode, item in teacher.episodes(splits).items()
        ]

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

    @app.get("/teacher", response_class=HTMLResponse)
    def teacher_page() -> str:
        return (
            files("qwen3_asr_diarization")
            .joinpath("teacher_smoke.html")
            .read_text(encoding="utf-8")
        )

    @app.get("/api/teacher")
    def teacher_status() -> dict[str, Any]:
        episodes = available_episodes()
        runs = teacher.history()
        return {
            "episodes": episodes,
            "runs": runs,
            "queue": teacher.teacher_queue_summary(episodes, runs),
            "gpu_busy": gpu_busy(),
            "missing_models": teacher.missing_models(),
            "sortformer_missing_models": teacher.missing_models("sortformer"),
            "aligner_missing_models": {
                name: teacher.missing_models(name) for name in ("scicom", "qwen3")
            },
            "editor_ready": (assets / "index.html").is_file(),
        }

    @app.post("/api/teacher")
    def start_teacher(
        episode_id: str,
        aligner: Literal["scicom", "qwen3"] = "scicom",
        mode: Literal["full", "sortformer-only"] = "full",
        x_ingest_ui: str | None = Header(None),
    ) -> dict[str, Any]:
        if x_ingest_ui != "1":
            raise HTTPException(403, "Permintaan harus berasal dari dashboard lokal.")
        try:
            return teacher.start(episode_id, aligner, mode)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/teacher/queue")
    def queue_teacher(
        aligner: Literal["scicom", "qwen3"] = "scicom",
        mode: Literal["full", "sortformer-only"] = "full",
        episode_id: str | None = None,
        x_ingest_ui: str | None = Header(None),
    ) -> dict[str, int]:
        if x_ingest_ui != "1":
            raise HTTPException(403, "Permintaan harus berasal dari dashboard lokal.")
        try:
            return teacher.enqueue_training_drafts(aligner, mode, episode_id)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/teacher/stop")
    def stop_teacher_queue(x_ingest_ui: str | None = Header(None)) -> dict[str, Any]:
        if x_ingest_ui != "1":
            raise HTTPException(403, "Permintaan harus berasal dari dashboard lokal.")
        return teacher.cancel_teacher_queue()

    @app.get("/api/teacher/{run_id}/log", response_class=PlainTextResponse)
    def teacher_log(run_id: str) -> str:
        try:
            if not run_id.startswith("teacher-smoke-"):
                raise FileNotFoundError(run_id)
            teacher.state(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Run tidak ditemukan.") from exc
        return tail_log(teacher.runs / run_id / "teacher.log")

    @app.get("/inference", response_class=HTMLResponse)
    def inference_page() -> str:
        return (
            files("qwen3_asr_diarization")
            .joinpath("inference_web.html")
            .read_text(encoding="utf-8")
        )

    @app.get("/api/inference")
    def inference_status() -> dict[str, Any]:
        return {
            "episodes": available_episodes(INFERENCE_SPLITS),
            "youtube_ready": (
                teacher.cookies.is_file()
                and find_spec("yt_dlp") is not None
                and bool(shutil.which("ffmpeg"))
            ),
            "checkpoints": list(teacher.checkpoints()),
            "runs": teacher.history("inference"),
            "gpu_busy": gpu_busy(),
            "missing_models": teacher.missing_models(),
        }

    @app.post("/api/inference")
    def start_inference(
        episode_id: str,
        mode: Literal["modular", "untrained", "checkpoint"] = "untrained",
        variant: Literal["block08", "block14", "block24", "weighted"] = "block24",
        checkpoint: str | None = None,
        fifo_only: bool = False,
        threshold: float = 0.5,
        x_ingest_ui: str | None = Header(None),
    ) -> dict[str, Any]:
        if x_ingest_ui != "1":
            raise HTTPException(403, "Permintaan harus berasal dari dashboard lokal.")
        try:
            return teacher.start_inference(
                episode_id, mode, variant, checkpoint, fifo_only, threshold
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/inference/youtube")
    def start_youtube_inference(
        url: str,
        mode: Literal["modular", "untrained", "checkpoint"] = "untrained",
        variant: Literal["block08", "block14", "block24", "weighted"] = "block24",
        checkpoint: str | None = None,
        fifo_only: bool = False,
        threshold: float = 0.5,
        x_ingest_ui: str | None = Header(None),
    ) -> dict[str, Any]:
        if x_ingest_ui != "1":
            raise HTTPException(403, "Permintaan harus berasal dari dashboard lokal.")
        try:
            return teacher.start_youtube_inference(
                url, mode, variant, checkpoint, fifo_only, threshold
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    def inference_run(run_id: str) -> dict[str, Any]:
        try:
            if not run_id.startswith("inference-"):
                raise FileNotFoundError(run_id)
            return teacher.state(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Run inference tidak ditemukan.") from exc

    @app.get("/api/inference/{run_id}")
    def inference_detail(run_id: str) -> dict[str, Any]:
        state = inference_run(run_id)
        root = teacher.runs / run_id
        result: dict[str, Any] = {"run": state, "log": tail_log(root / "inference.log")}
        if state["status"] == "complete":
            bundle = root / "prediction"
            result["files"] = [name for name in PREDICTION_FILES if (bundle / name).is_file()]
            result["viewer_ready"] = (assets / "index.html").is_file() and all(
                (bundle / name).is_file()
                for name in ("manifest.jsonl", "diar.rttm", "words_attributed.jsonl")
            )
            for name in ("timing", "memory"):
                path = bundle / f"{name}.json"
                if path.is_file():
                    result[name] = json.loads(path.read_text(encoding="utf-8"))
        return result

    @app.get("/api/inference/{run_id}/files/{filename}")
    def inference_file(run_id: str, filename: str) -> FileResponse:
        state = inference_run(run_id)
        bundle = teacher.runs / run_id / "prediction"
        path = (bundle / filename).resolve()
        if (
            state["status"] != "complete"
            or filename not in PREDICTION_FILES
            or not path.is_relative_to(bundle)
            or not path.is_file()
        ):
            raise HTTPException(404, "File hasil inference tidak ditemukan.")
        return FileResponse(path, filename=filename)

    @app.get("/api/resources")
    def resources(since: float = 0) -> dict[str, Any]:
        return monitor.snapshot(since)

    @app.get("/training", response_class=HTMLResponse)
    def training_page() -> str:
        return (
            files("qwen3_asr_diarization").joinpath("training_web.html").read_text(encoding="utf-8")
        )

    @app.get("/api/training")
    def training_status() -> dict[str, Any]:
        runs = teacher.history("training")
        count, problems = teacher.corpus_training()
        return {
            "drafts": teacher.training_drafts(),
            "train_count": len(teacher.episodes()),
            "corpus_count": count,
            "corpus_problems": problems,
            "missing_models": teacher.missing_models("training"),
            "gpu_busy": gpu_busy(),
            "runs": [
                {
                    **run,
                    "checkpoint_ready": (
                        run["status"] not in ACTIVE_STATUSES
                        and (teacher.runs / run["run_id"] / "head.pt").is_file()
                    ),
                }
                for run in runs
            ],
        }

    @app.post("/api/training")
    def start_training(
        mode: Literal["smoke", "corpus", "teacher-corpus", "resume"] = "smoke",
        source: str | None = None,
        variant: Literal["block08", "block14", "block24", "weighted"] = "block24",
        updates: int = Query(1, ge=1),
        accumulation: int = Query(1, ge=1),
        seed: int = 19,
        freeze_updates: int = Query(100, ge=0),
        warmup_updates: int = Query(50, ge=0),
        total_updates: int | None = Query(None, ge=1),
        contrastive_updates: int = Query(3000, ge=0),
        contrastive_weight: float = Query(0.2, ge=0),
        adapter_kind: Literal["linear", "dwconv"] = "dwconv",
        init_from: str | None = None,
        head_lr: float | None = Query(None, gt=0),
        x_ingest_ui: str | None = Header(None),
    ) -> dict[str, Any]:
        if x_ingest_ui != "1":
            raise HTTPException(403, "Permintaan harus berasal dari dashboard lokal.")
        try:
            return teacher.start_training(
                mode,
                source,
                variant,
                updates,
                accumulation,
                seed,
                freeze_updates,
                warmup_updates,
                total_updates,
                contrastive_updates,
                contrastive_weight,
                adapter_kind,
                init_from or None,
                head_lr,
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    def training_run(run_id: str) -> dict[str, Any]:
        try:
            if not run_id.startswith("training-"):
                raise FileNotFoundError(run_id)
            return teacher.state(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Run training tidak ditemukan.") from exc

    @app.post("/api/training/{run_id}/stop")
    def stop_training(run_id: str, x_ingest_ui: str | None = Header(None)) -> dict[str, Any]:
        if x_ingest_ui != "1":
            raise HTTPException(403, "Permintaan harus berasal dari dashboard lokal.")
        try:
            return teacher.request_training_stop(run_id)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/training/{run_id}")
    def training_detail(run_id: str) -> dict[str, Any]:
        run = training_run(run_id)
        path = teacher.runs / run_id
        report = path / "updates.jsonl"
        records = (
            report.read_text(encoding="utf-8").rpartition("\n")[0].splitlines()
            if report.is_file()
            else []
        )
        return {
            "run": run,
            "completed_updates": len(records),
            "latest_update": json.loads(records[-1]) if records else None,
            "log": tail_log(path / "training.log"),
            "checkpoint_ready": (
                run["status"] not in ACTIVE_STATUSES and (path / "head.pt").is_file()
            ),
        }

    @app.get("/api/training/{run_id}/checkpoint")
    def training_checkpoint(run_id: str) -> FileResponse:
        run = training_run(run_id)
        path = teacher.runs / run_id / "head.pt"
        if run["status"] in ACTIVE_STATUSES or not path.is_file():
            raise HTTPException(404, "Checkpoint belum tersedia.")
        return FileResponse(path, filename=f"{run_id}.pt")

    @lru_cache(maxsize=3)
    def editor(run_id: str) -> FastAPI:
        if not run_id.startswith("teacher-smoke-"):
            raise FileNotFoundError(run_id)
        state = teacher.state(run_id)
        if state["status"] != "complete" or not (assets / "index.html").is_file():
            raise FileNotFoundError(run_id)
        run = teacher.runs / run_id
        return create_editor(
            run / "annotation.sqlite",
            teacher.audio,
            state["episode_id"],
            assets,
            export_root=run / "exports",
        )

    async def serve_editor(scope: Scope, receive: Receive, send: Send) -> None:
        run_id = scope["path_params"]["run_id"]
        endpoint: ASGIApp
        try:
            endpoint = await run_in_threadpool(editor, run_id)
        except (ValueError, OSError):
            endpoint = PlainTextResponse("Draf atau build editor belum tersedia.", status_code=404)
        await endpoint(scope, receive, send)

    app.mount("/teacher/editor/{run_id}", serve_editor)

    @lru_cache(maxsize=3)
    def inference_viewer(run_id: str) -> FastAPI:
        if not run_id.startswith("inference-") or not (assets / "index.html").is_file():
            raise FileNotFoundError(run_id)
        state = teacher.state(run_id)
        if state["status"] != "complete":
            raise FileNotFoundError(run_id)
        return create_inference_viewer(
            teacher.runs / run_id / "prediction", teacher.audio, state["episode_id"], assets
        )

    async def serve_inference(scope: Scope, receive: Receive, send: Send) -> None:
        endpoint: ASGIApp
        try:
            endpoint = await run_in_threadpool(inference_viewer, scope["path_params"]["run_id"])
        except (KeyError, ValueError, OSError):
            endpoint = PlainTextResponse(
                "Hasil inference atau build editor belum tersedia.", status_code=404
            )
        await endpoint(scope, receive, send)

    app.mount("/inference/view/{run_id}", serve_inference)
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
