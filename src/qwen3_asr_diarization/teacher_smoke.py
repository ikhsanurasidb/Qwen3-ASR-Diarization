"""One-episode GPU runs managed by the local dashboard."""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, replace
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
from typing import Any
from uuid import uuid4

from qwen3_asr_diarization.contracts import (
    EpisodeRecord,
    IntervalRecord,
    load_intervals,
    load_manifest,
    parse_episode_record,
    sha256_file,
)
from qwen3_asr_diarization.ingest import ingest_audio
from qwen3_asr_diarization.model_runtime import QWEN_ALIGNER_REVISION
from qwen3_asr_diarization.youtube_ingest import download_audio, inspect_inventory, youtube_id

logger = logging.getLogger(__name__)
RUN_ID = re.compile(r"(?:teacher-smoke|inference|training)-[A-Za-z0-9_-]+-[0-9a-f]{12}")
ACTIVE_STATUSES = {"teacher", "importing", "downloading", "inference", "training"}
# Inference may read held-out episodes; teacher drafts and training stay on train.
INFERENCE_SPLITS = frozenset({"train", "dev", "test"})
# Ad-hoc YouTube audio has no gold speakers. The contract needs a split, and "test"
# keeps it out of every training path (those read train rows of the inventory only).
ADHOC_SLOTS = ("SPK0", "SPK1", "SPK2", "SPK3")
QWEN_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
SCICOM_REVISION = "f5412415e8ab44c3ff29908b50c490cb2b1fadec"


@lru_cache(maxsize=4)
def check_corpus_training(
    manifest: Path, labels: Path, lock: Path, fingerprints: tuple[tuple[int, int], ...]
) -> int:
    if json.loads(lock.read_text(encoding="utf-8"))["manifest_sha256"] != sha256_file(manifest):
        raise ValueError("Hash manifest berbeda dari catatan lock H02.")
    episodes = [
        replace(ep, draft_speaker_slots=("SPK0", "SPK1", "SPK2", "SPK3"))
        for ep in load_manifest(manifest)
        if ep.split == "train"
    ]
    labeled = {row.episode_id for row in load_intervals(labels, episodes)}
    missing = [episode.episode_id for episode in episodes if episode.episode_id not in labeled]
    if missing:
        raise ValueError(
            f"Label train kurang untuk {len(missing)} episode, termasuk {', '.join(missing[:4])}."
        )
    if not episodes:
        raise ValueError("Manifest terkunci belum berisi episode train.")
    return len(episodes)


def video_of(url: str) -> str | None:
    try:
        return youtube_id(url)
    except ValueError:
        return None


class TeacherSmoke:
    def __init__(self, data: Path, runs: Path):
        self.data = data
        self.runs = runs
        self.audio = data / "wav16k"
        models = data / "models"
        self.qwen = models / "qwen"
        self.scicom = models / "scicom"
        self.qwen_aligner = models / "qwen-aligner"
        self.cookies = data / "private" / "youtube-cookies.txt"
        self.raw = data / "raw" / "youtube"
        self.nemo = models / "nemo" / "diar_streaming_sortformer_4spk-v2.1.nemo"
        self.lock = Lock()
        self.stop = Event()
        self.cancel_requested = Event()
        self.worker: Thread | None = None

    def missing_models(self, aligner: str = "scicom") -> list[str]:
        if aligner == "sortformer":
            paths = [self.nemo]
        elif aligner == "training":
            paths = [self.qwen / "config.json", self.nemo]
        else:
            paths = [self.qwen / "config.json", self.nemo]
        if aligner == "qwen3":
            paths.extend(
                self.qwen_aligner / filename
                for filename in (
                    "config.json",
                    "model.safetensors",
                    "preprocessor_config.json",
                    "tokenizer_config.json",
                    "vocab.json",
                    "merges.txt",
                )
            )
        elif aligner == "scicom":
            paths.extend((self.scicom / "align.py", self.scicom / "model.safetensors"))
        return [str(path.relative_to(self.data)) for path in paths if not path.is_file()]

    def episodes(self, splits: frozenset[str] = frozenset({"train"})) -> dict[str, dict[str, Any]]:
        inventory = self.data / "inventory.csv"
        if not inventory.is_file():
            return {}
        episodes = {}
        with inventory.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                episode = row.get("episode_id") or ""
                if (
                    not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", episode)
                    or row.get("proposed_split") not in splits
                    or row.get("include_status") not in {"include", "included"}
                    or row.get("permission_status") != "confirmed"
                    or not row.get("permission_reference")
                ):
                    continue
                receipt_path = self.data / "receipts" / f"{episode}.json"
                if not receipt_path.is_file():
                    continue
                try:
                    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
                    people = (row.get("person_ids") or "").split("|")
                    record = {
                        key: receipt[key]
                        for key in (
                            "audio_path",
                            "audio_sha256",
                            "duration_s",
                            "sample_rate_hz",
                            "channels",
                            "sample_count",
                        )
                    }
                    record.update(
                        episode_id=episode,
                        show_id=row.get("show_id") or f"SMOKE_{episode}",
                        person_ids=people,
                        speaker_map={f"SPK{i}": person for i, person in enumerate(people)},
                        split=row["proposed_split"],
                    )
                    parsed = parse_episode_record(record, 1)
                    wav = (self.audio / parsed.audio_path).resolve()
                    if wav.is_relative_to(self.audio) and wav.is_file():
                        episodes[episode] = {
                            "title": row.get("source_title") or episode,
                            "split": row["proposed_split"],
                            "video_id": video_of(row.get("source_url") or ""),
                            "record": record,
                        }
                except (KeyError, TypeError, ValueError, OSError):
                    continue
        return episodes

    def state(self, run_id: str) -> dict[str, Any]:
        if not RUN_ID.fullmatch(run_id):
            raise FileNotFoundError(run_id)
        run = self.runs / run_id
        state = json.loads((run / "status.json").read_text(encoding="utf-8"))
        stages = {}
        report = run / "stages.jsonl"
        if report.is_file():
            # The last event may still be in the process of being appended.
            events = report.read_text(encoding="utf-8").rpartition("\n")[0]
            for line in events.splitlines():
                event = json.loads(line)
                stages[event["stage"]] = event["duration_s"]
        stop_requested = state["status"] == "training" and (run / "stop-training.request").is_file()
        return {**state, "stop_requested": stop_requested, "stages": stages}

    def request_training_stop(self, run_id: str) -> dict[str, Any]:
        if not RUN_ID.fullmatch(run_id) or not run_id.startswith("training-"):
            raise ValueError("Run training tidak ditemukan.")
        with self.lock:
            path = self.runs / run_id
            state = json.loads((path / "status.json").read_text(encoding="utf-8"))
            if state.get("status") != "training":
                raise ValueError("Training ini sudah tidak berjalan.")
            stop_file = path / "stop-training.request"
            stop_file.touch(exist_ok=True)
            return {"run_id": run_id, "stop_requested": True}

    def history(self, prefix: str = "teacher-smoke") -> list[dict[str, Any]]:
        states = []
        for path in self.runs.glob(f"{prefix}-*/status.json"):
            if RUN_ID.fullmatch(path.parent.name):
                states.append(self.state(path.parent.name))
        return sorted(
            states, key=lambda item: item["started_at"] or item.get("queued_at", 0), reverse=True
        )

    def start(
        self, episode: str, aligner: str = "scicom", teacher_mode: str = "full"
    ) -> dict[str, Any]:
        if teacher_mode == "sortformer-only":
            aligner = "sortformer"
        elif teacher_mode != "full" or aligner not in {"scicom", "qwen3"}:
            raise ValueError("Pilih aligner Scicom atau Qwen3.")
        return self.start_run(
            episode,
            {"aligner": aligner, "teacher_mode": teacher_mode, "status": "teacher"},
            "teacher-smoke",
        )

    def checkpoints(self) -> dict[str, Path]:
        return {
            path.relative_to(self.runs).as_posix(): path
            for path in sorted(self.runs.rglob("*.pt"))
            if path.is_file() and path.resolve().is_relative_to(self.runs)
        }

    def inference_options(
        self, mode: str, variant: str, checkpoint: str | None, fifo_only: bool, threshold: float
    ) -> dict[str, Any]:
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold harus di antara 0 dan 1.")
        if mode == "checkpoint" and (not checkpoint or checkpoint not in self.checkpoints()):
            raise ValueError("Pilih checkpoint .pt yang tersedia di runs/.")
        return {
            "aligner": "scicom",
            "status": "inference",
            "mode": mode,
            "variant": variant if mode == "untrained" else None,
            "checkpoint": checkpoint if mode == "checkpoint" else None,
            "fifo_only": fifo_only if mode != "modular" else False,
            "threshold": threshold,
        }

    def start_inference(
        self,
        episode: str,
        mode: str,
        variant: str,
        checkpoint: str | None,
        fifo_only: bool,
        threshold: float,
    ) -> dict[str, Any]:
        options = self.inference_options(mode, variant, checkpoint, fifo_only, threshold)
        return self.start_run(episode, options, "inference", INFERENCE_SPLITS)

    def start_youtube_inference(
        self,
        url: str,
        mode: str,
        variant: str,
        checkpoint: str | None,
        fifo_only: bool,
        threshold: float,
    ) -> dict[str, Any]:
        """Run inference on a YouTube link; the audio is downloaded by the GPU worker."""
        video = youtube_id(url.strip())
        options = self.inference_options(mode, variant, checkpoint, fifo_only, threshold)
        known = next(
            (
                (episode, item)
                for episode, item in self.episodes(INFERENCE_SPLITS).items()
                if item["video_id"] == video
            ),
            None,
        )
        if known is not None:
            # Already ingested: reuse the inventory record so the split stays visible.
            return self.start_run(known[0], options, "inference", INFERENCE_SPLITS)
        inventory_split = None
        if (self.data / "inventory.csv").is_file():
            rows, _ = inspect_inventory(self.data / "inventory.csv")
            inventory_split = next(
                (row["split"] for row in rows if row["video_id"] == video and row["eligible"]),
                None,
            )
        with self.lock:
            self.require_idle()
            if self.missing_models("scicom"):
                raise ValueError("Snapshot model lokal belum lengkap.")
            if not self.cookies.is_file():
                raise ValueError("Unggah cookies YouTube ke data/private/youtube-cookies.txt.")
            if find_spec("yt_dlp") is None or not shutil.which("ffmpeg"):
                raise ValueError("yt-dlp atau FFmpeg belum terpasang.")
            episode = f"YT-{video}"
            path = self.runs / f"inference-{episode}-{uuid4().hex[:12]}"
            path.mkdir(parents=True, exist_ok=False)
            return self.launch(
                path,
                {
                    "episode_id": episode,
                    "title": f"YouTube {video}",
                    "split": inventory_split or "youtube",
                    "source_url": f"https://www.youtube.com/watch?v={video}",
                    "video_id": video,
                    **options,
                    "status": "downloading",
                    "progress": None,
                },
            )

    def start_run(
        self,
        episode: str,
        options: dict[str, Any],
        prefix: str,
        splits: frozenset[str] = frozenset({"train"}),
    ) -> dict[str, Any]:
        with self.lock:
            self.require_idle()
            profile = (
                "sortformer"
                if options.get("teacher_mode") == "sortformer-only"
                else options["aligner"]
            )
            if self.missing_models(profile):
                raise ValueError("Snapshot model lokal belum lengkap.")
            item = self.episodes(splits).get(episode)
            if item is None:
                raise ValueError(
                    f"Episode {'/'.join(sorted(splits))} berizin dengan receipt WAV "
                    "tidak ditemukan."
                )
            path = self.prepare_episode_run(prefix, episode, item["record"])
            return self.launch(
                path,
                {
                    "episode_id": episode,
                    "title": item["title"],
                    "split": item["split"],
                    **options,
                },
            )

    def fetch_youtube(self, path: Path, state: dict[str, Any]) -> None:
        """Download and normalise ad-hoc YouTube audio, then write the run manifest."""
        last = 0.0

        def progress(percent: float | None, _received: int) -> None:
            nonlocal last
            if self.stop.is_set():
                raise RuntimeError("Unduhan dihentikan saat server ditutup.")
            if percent is not None and time.monotonic() - last >= 2:
                state["progress"] = round(percent, 1)
                self.save(path, state)
                last = time.monotonic()

        with (path / "inference.log").open("a", encoding="utf-8") as log:
            log.write(f"Mengunduh audio {state['source_url']}\n")
            try:
                source, info = download_audio(state["video_id"], self.raw, self.cookies, progress)
            except (OSError, RuntimeError, ValueError):
                raise
            except Exception as exc:  # yt-dlp raises its own DownloadError family.
                raise RuntimeError(f"yt-dlp gagal: {exc}") from exc
            log.write(f"Normalisasi {source.name} ke WAV 16 kHz mono\n")
            receipt = ingest_audio(source, self.audio)
            log.write(f"WAV {receipt.audio_path} · {receipt.duration_s:.1f} s\n")
        people = [f"{state['episode_id']}-{slot}" for slot in ADHOC_SLOTS]
        record = {
            "episode_id": state["episode_id"],
            "show_id": "ADHOC_YOUTUBE",
            "split": "test",
            "person_ids": people,
            "speaker_map": dict(zip(ADHOC_SLOTS, people, strict=True)),
            **{
                key: getattr(receipt, key)
                for key in (
                    "audio_path",
                    "audio_sha256",
                    "duration_s",
                    "sample_rate_hz",
                    "channels",
                    "sample_count",
                )
            },
        }
        parse_episode_record(record, 1)
        (path / "manifest.jsonl").write_text(
            json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        title = info.get("title")
        state.update(
            status="inference",
            progress=100,
            title=title[:200] if isinstance(title, str) and title else state["title"],
        )
        self.save(path, state)

    def require_idle(self) -> None:
        if self.stop.is_set() or (self.worker and self.worker.is_alive()):
            raise ValueError("GPU sedang menjalankan Teacher Draft, Inference, atau Training.")

    def prepare_episode_run(self, prefix: str, episode: str, record: dict[str, Any]) -> Path:
        path = self.runs / f"{prefix}-{episode}-{uuid4().hex[:12]}"
        path.mkdir(parents=True, exist_ok=False)
        (path / "manifest.jsonl").write_text(
            json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return path

    def launch(self, path: Path, options: dict[str, Any]) -> dict[str, Any]:
        state = {
            **options,
            "run_id": path.name,
            "started_at": time.time(),
            "ended_at": None,
            "sampled_peak_mib": None,
            "error": None,
        }
        self.save(path, state)
        # Copy before the worker starts: it mutates state (e.g. downloading -> inference).
        snapshot = dict(state)
        self.start_worker((path, state))
        return snapshot

    def start_worker(self, initial: tuple[Path, dict[str, Any]] | None = None) -> None:
        self.cancel_requested.clear()
        self.worker = Thread(
            target=self.drain_teacher_queue, args=(initial,), name="episode-gpu-run"
        )
        self.worker.start()

    def cancel_teacher_queue(self) -> dict[str, Any]:
        with self.lock:
            runs = self.history()
            queued = [run for run in runs if run["status"] == "queued"]
            active = any(run["status"] in {"teacher", "importing"} for run in runs)
            if not queued and not active:
                return {"cancelled": 0, "active": False}
            self.cancel_requested.set()
            ended_at = time.time()
            for run in queued:
                run.update(
                    status="interrupted",
                    ended_at=ended_at,
                    error="Antrean dibatalkan dari halaman Teacher.",
                )
                self.save(self.runs / run["run_id"], run)
            return {"cancelled": len(queued), "active": active}

    def has_draft(self, run: dict[str, Any]) -> bool:
        path = self.runs / run["run_id"] / "draft"
        return (
            run["status"] == "complete"
            and (path / "manifest.jsonl").is_file()
            and any((path / name).is_file() for name in ("labels.jsonl", "transcript.jsonl"))
        )

    def teacher_queue_summary(
        self, episodes: list[dict[str, Any]], runs: list[dict[str, Any]]
    ) -> dict[str, int]:
        ids = {episode["id"] for episode in episodes}
        done = {run["episode_id"] for run in runs if self.has_draft(run)} & ids
        queued = {run["episode_id"] for run in runs if run["status"] == "queued"} & ids
        active = {run["episode_id"] for run in runs if run["status"] in ACTIVE_STATUSES} & ids
        remaining = ids - done - queued - active
        retry = {
            run["episode_id"] for run in runs if run["status"] in {"failed", "interrupted"}
        } & remaining
        return {
            "total": len(ids),
            "complete": len(done),
            "queued": len(queued),
            "running": len(active),
            "remaining": len(remaining),
            "retry": len(retry),
        }

    def enqueue_training_drafts(
        self, aligner: str, teacher_mode: str = "full", episode_id: str | None = None
    ) -> dict[str, int]:
        """Queue every train episode without a draft, or only episode_id when given."""
        with self.lock:
            if self.stop.is_set():
                raise ValueError("Worker GPU sedang dihentikan.")
            if self.cancel_requested.is_set() and self.worker and self.worker.is_alive():
                raise ValueError("Worker sedang menghentikan antrean; coba lagi sebentar.")
            if self.cancel_requested.is_set():
                self.cancel_requested.clear()
            if teacher_mode == "sortformer-only":
                aligner = "sortformer"
            elif teacher_mode != "full" or aligner not in {"scicom", "qwen3"}:
                raise ValueError("Mode teacher tidak dikenal.")
            profile = "sortformer" if teacher_mode == "sortformer-only" else aligner
            if self.missing_models(profile):
                raise ValueError("Snapshot model lokal belum lengkap.")
            episodes = self.episodes()
            if episode_id is not None:
                if episode_id not in episodes:
                    raise ValueError("Episode train berizin dengan receipt WAV tidak ditemukan.")
                episodes = {episode_id: episodes[episode_id]}
            existing = {
                run["episode_id"]
                for run in self.history()
                if run["status"] in {"queued", "teacher", "importing"} or self.has_draft(run)
            }
            queued = 0
            try:
                for episode, item in episodes.items():
                    if episode in existing:
                        continue
                    path = self.prepare_episode_run("teacher-smoke", episode, item["record"])
                    self.save(
                        path,
                        {
                            "run_id": path.name,
                            "episode_id": episode,
                            "title": item["title"],
                            "aligner": aligner,
                            "teacher_mode": teacher_mode,
                            "status": "queued",
                            "queued_at": time.time(),
                            "started_at": None,
                            "ended_at": None,
                            "sampled_peak_mib": None,
                            "error": None,
                        },
                    )
                    queued += 1
            finally:
                if queued and self.worker is None:
                    self.start_worker()
            return {"queued": queued, "skipped": len(episodes) - queued}

    def drain_teacher_queue(self, initial: tuple[Path, dict[str, Any]] | None) -> None:
        try:
            if initial is not None:
                self.run(*initial)
            while True:
                with self.lock:
                    if self.stop.is_set() or self.cancel_requested.is_set():
                        return
                    queued = [run for run in self.history() if run["status"] == "queued"]
                    if not queued:
                        self.worker = None
                        return
                    state = min(queued, key=lambda run: (run["queued_at"], run["episode_id"]))
                    path = self.runs / state["run_id"]
                    state.update(status="teacher", started_at=time.time())
                    self.save(path, state)
                self.run(path, state)
        finally:
            with self.lock:
                if self.worker is current_thread():
                    self.worker = None

    def training_drafts(self) -> list[dict[str, Any]]:
        available = self.episodes()
        return [
            run for run in self.history() if run["episode_id"] in available and self.has_draft(run)
        ]

    def teacher_label_corpus(
        self,
    ) -> tuple[list[EpisodeRecord], list[IntervalRecord], list[str]]:
        available = self.episodes()
        newest_by_episode: dict[str, dict[str, Any]] = {}
        for run in self.training_drafts():
            newest_by_episode.setdefault(run["episode_id"], run)

        episodes: list[EpisodeRecord] = []
        intervals: list[IntervalRecord] = []
        source_runs: list[str] = []
        for episode_id in available:
            run = newest_by_episode.get(episode_id)
            if run is None:
                continue
            draft = self.runs / run["run_id"] / "draft"
            episode_rows = load_manifest(draft / "manifest.jsonl")
            if len(episode_rows) != 1 or episode_rows[0].episode_id != episode_id:
                raise ValueError(f"Manifest teacher tidak cocok dengan {episode_id}.")
            episode = episode_rows[0]
            current = available[episode_id]["record"]
            if (
                episode.split != "train"
                or episode.audio_sha256 != current["audio_sha256"]
                or episode.audio_path != current["audio_path"]
            ):
                raise ValueError(f"Audio atau split teacher sudah berubah untuk {episode_id}.")
            labels_path = draft / (
                "labels.jsonl" if (draft / "labels.jsonl").is_file() else "transcript.jsonl"
            )
            episode_intervals = load_intervals(labels_path, [episode])
            if not episode_intervals:
                raise ValueError(f"Label diarization kosong untuk {episode_id}.")
            episodes.append(episode)
            intervals.extend(episode_intervals)
            source_runs.append(run["run_id"])
        return episodes, intervals, source_runs

    def corpus_training(self) -> tuple[int, list[str]]:
        manifest = self.data / "locked" / "manifest.jsonl"
        lock = self.data / "locked" / "split-lock.json"
        labels = self.data / "train-labels.jsonl"
        paths = (manifest, labels, lock)
        missing = [str(path.relative_to(self.data)) for path in paths if not path.is_file()]
        if missing:
            return 0, [f"File belum tersedia: {name}" for name in missing]
        try:
            fingerprints = tuple((stat.st_mtime_ns, stat.st_size) for stat in map(Path.stat, paths))
            return check_corpus_training(manifest, labels, lock, fingerprints), []
        except (KeyError, TypeError, ValueError, OSError) as exc:
            return 0, [str(exc)]

    def start_training(
        self,
        mode: str,
        source: str | None,
        variant: str,
        updates: int,
        accumulation: int,
        seed: int,
        freeze_updates: int = 100,
        warmup_updates: int = 50,
        total_updates: int | None = None,
        contrastive_updates: int = 3000,
        contrastive_weight: float = 0.2,
        adapter_kind: str = "dwconv",
        init_from: str | None = None,
        head_lr: float | None = None,
    ) -> dict[str, Any]:
        # Store the effective schedule horizon so a resume can pass exactly the same one.
        total_updates = total_updates or updates
        if min(freeze_updates, warmup_updates, contrastive_updates) < 0 or total_updates < 1:
            raise ValueError("Jadwal training tidak valid.")
        if adapter_kind not in {"linear", "dwconv"}:
            raise ValueError("Jenis adapter tidak dikenal.")
        if contrastive_weight < 0:
            raise ValueError("Bobot kontrastif tidak boleh negatif.")
        if head_lr is not None and head_lr <= 0:
            raise ValueError("LR head harus positif.")
        if init_from and mode == "resume":
            raise ValueError("Mulai dari checkpoint hanya untuk run baru, bukan resume.")
        if mode != "resume" and total_updates <= contrastive_updates:
            raise ValueError(
                "Total update (jumlah update atau total jadwal) harus lebih besar dari "
                "tahap kontrastif."
            )
        with self.lock:
            self.require_idle()
            if self.missing_models("training"):
                raise ValueError("Snapshot Qwen ASR atau NeMo belum lengkap.")
            parent = None
            initial = None
            if init_from:
                if not init_from.startswith("training-"):
                    raise ValueError("Pilih run training yang punya checkpoint.")
                initial = self.state(init_from)
                if (
                    not (self.runs / init_from / "head.pt").is_file()
                    or initial["status"] in ACTIVE_STATUSES
                ):
                    raise ValueError("Checkpoint awal belum tersedia.")
                # The trainer requires the same head shape as the initial checkpoint.
                variant = initial["variant"]
                adapter_kind = initial.get("adapter_kind", "linear")
            if mode == "smoke":
                draft = next(
                    (run for run in self.training_drafts() if run["run_id"] == source), None
                )
                if draft is None:
                    raise ValueError("Pilih draf teacher yang selesai untuk episode train.")
                path = self.runs / draft["run_id"] / "draft"
                manifest = path / "manifest.jsonl"
                label_name = (
                    "labels.jsonl" if (path / "labels.jsonl").is_file() else "transcript.jsonl"
                )
                labels = path / label_name
                title, episode = draft["title"], draft["episode_id"]
            elif mode == "corpus":
                _, problems = self.corpus_training()
                if problems:
                    raise ValueError(" ".join(problems))
                manifest = self.data / "locked" / "manifest.jsonl"
                labels = self.data / "train-labels.jsonl"
                title, episode = "Korpus train terkunci", "CORPUS"
            elif mode == "teacher-corpus":
                episodes, intervals, source_runs = self.teacher_label_corpus()
                if not episodes:
                    raise ValueError("Belum ada draf teacher train yang selesai dan berlabel.")
                title = f"Draf teacher train · {len(episodes)} episode"
                episode = "TEACHER-CORPUS"
            else:
                if not source or not source.startswith("training-"):
                    raise ValueError("Pilih run training yang punya checkpoint.")
                parent = self.state(source)
                path = self.runs / source
                if not (path / "head.pt").is_file() or parent["status"] in ACTIVE_STATUSES:
                    raise ValueError("Checkpoint yang bisa dilanjutkan belum tersedia.")
                manifest, labels = path / "manifest.jsonl", path / "labels.jsonl"
                title, episode = parent["title"], parent["episode_id"]
                variant, accumulation, seed = (
                    parent["variant"],
                    parent["accumulation"],
                    parent["seed"],
                )
                # The schedule belongs to the checkpoint; runs before recipe v3 have none and
                # the trainer refuses to resume them with a clear message.
                freeze_updates = parent.get("freeze_updates", freeze_updates)
                warmup_updates = parent.get("warmup_updates", warmup_updates)
                total_updates = parent.get("total_updates", total_updates)
                contrastive_updates = parent.get("contrastive_updates", 0)
                contrastive_weight = parent.get("contrastive_weight", 0.0)
                adapter_kind = parent.get("adapter_kind", "linear")
                head_lr = parent.get("head_lr")
                init_from = parent.get("init_from")
            destination = self.runs / f"training-{episode}-{uuid4().hex[:12]}"
            destination.mkdir(parents=True, exist_ok=False)
            if mode == "teacher-corpus":
                (destination / "manifest.jsonl").write_text(
                    "".join(
                        json.dumps(asdict(record), ensure_ascii=False, allow_nan=False) + "\n"
                        for record in episodes
                    ),
                    encoding="utf-8",
                )
                (destination / "labels.jsonl").write_text(
                    "".join(
                        json.dumps(asdict(record), ensure_ascii=False, allow_nan=False) + "\n"
                        for record in intervals
                    ),
                    encoding="utf-8",
                )
            else:
                shutil.copyfile(manifest, destination / "manifest.jsonl")
                shutil.copyfile(labels, destination / "labels.jsonl")
            if parent:
                shutil.copyfile(self.runs / parent["run_id"] / "head.pt", destination / "head.pt")
            if initial:
                shutil.copyfile(self.runs / initial["run_id"] / "head.pt", destination / "init.pt")
            return self.launch(
                destination,
                {
                    "status": "training",
                    "episode_id": episode,
                    "title": title,
                    "mode": mode,
                    "source": source,
                    "source_runs": source_runs if mode == "teacher-corpus" else None,
                    "episode_count": len(episodes) if mode == "teacher-corpus" else None,
                    "variant": variant,
                    "updates": updates,
                    "accumulation": accumulation,
                    "seed": seed,
                    "freeze_updates": freeze_updates,
                    "warmup_updates": warmup_updates,
                    "total_updates": total_updates,
                    "contrastive_updates": contrastive_updates,
                    "contrastive_weight": contrastive_weight,
                    "adapter_kind": adapter_kind,
                    "init_from": init_from,
                    "head_lr": head_lr,
                },
            )

    @staticmethod
    def save(path: Path, state: dict[str, Any]) -> None:
        temporary = path / "status.tmp"
        temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        for delay in (0.02, 0.05, None):
            try:
                temporary.replace(path / "status.json")
                return
            except PermissionError:
                if delay is None:
                    raise
                time.sleep(delay)

    def recover(self) -> None:
        self.stop.clear()
        for state in self.history() + self.history("inference") + self.history("training"):
            if state["status"] in ACTIVE_STATUSES:
                path = self.runs / state["run_id"]
                requested_training_stop = (
                    state["status"] == "training" and (path / "stop-training.request").is_file()
                )
                state.update(
                    status="interrupted",
                    ended_at=time.time(),
                    error=(
                        "Training dihentikan atas permintaan pengguna; checkpoint terakhir "
                        "tetap tersedia untuk resume."
                        if requested_training_stop
                        else "Server berhenti saat run aktif."
                    ),
                )
                self.save(path, state)
        if any(run["status"] == "queued" for run in self.history()):
            self.start_worker()

    def shutdown(self) -> None:
        with self.lock:
            self.stop.set()
            worker = self.worker
        if worker:
            worker.join()

    def command(
        self, path: Path, state: dict[str, Any], arguments: list[str], *, monitor: bool = False
    ) -> None:
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
        }
        monitor_bin = shutil.which("nvidia-smi") if monitor else None
        log_name = {"train-head": "training.log", "infer-episode": "inference.log"}.get(
            arguments[0], "teacher.log"
        )
        with (
            (path / log_name).open("ab") as log,
            subprocess.Popen(
                [sys.executable, "-m", "qwen3_asr_diarization.cli", *arguments],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            ) as child,
        ):
            try:
                while (
                    child.poll() is None
                    and not self.stop.wait(2)
                    and not self.cancel_requested.is_set()
                ):
                    if monitor_bin:
                        try:
                            result = subprocess.check_output(
                                [
                                    monitor_bin,
                                    "-i",
                                    "0",
                                    "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits",
                                ],
                                text=True,
                                timeout=2,
                                stderr=subprocess.DEVNULL,
                            )
                            peak = int(result.strip())
                            if peak > (state["sampled_peak_mib"] or 0):
                                state["sampled_peak_mib"] = peak
                                self.save(path, state)
                        except (OSError, ValueError, subprocess.SubprocessError):
                            monitor_bin = None
            finally:
                if child.poll() is None:
                    child.terminate()
            if self.stop.is_set():
                raise RuntimeError("Run dihentikan saat server ditutup.")
            if self.cancel_requested.is_set():
                raise RuntimeError("Run dibatalkan dari halaman Teacher.")
            if child.returncode:
                raise RuntimeError(
                    f"{arguments[0]} berhenti dengan kode {child.returncode}. Cek log."
                )

    def model_args(self) -> list[str]:
        return [
            "--qwen",
            str(self.qwen),
            "--qwen-revision",
            QWEN_REVISION,
            "--nemo",
            str(self.nemo),
            "--device",
            "cuda:0",
            "--dtype",
            "bfloat16",
            "--audio-root",
            str(self.audio),
        ]

    def scicom_args(self) -> list[str]:
        return ["--scicom", str(self.scicom), "--scicom-revision", SCICOM_REVISION]

    def infer(self, path: Path, state: dict[str, Any]) -> None:
        options: list[str] = []
        if state["mode"] == "untrained":
            options.extend(("--untrained-head", state["variant"]))
        elif state["checkpoint"]:
            checkpoint = self.checkpoints().get(state["checkpoint"])
            if checkpoint is None:
                raise ValueError("Checkpoint sudah tidak tersedia.")
            options.extend(("--checkpoint", str(checkpoint.resolve())))
        if state["fifo_only"]:
            options.append("--fifo-only")
        self.command(
            path,
            state,
            [
                "infer-episode",
                str(path / "manifest.jsonl"),
                state["episode_id"],
                str(path / "prediction"),
                "--threshold",
                str(state["threshold"]),
                *self.model_args(),
                *self.scicom_args(),
                *options,
            ],
        )

    def train(self, path: Path, state: dict[str, Any]) -> None:
        options = ["--resume"] if state["mode"] == "resume" else []
        self.command(
            path,
            state,
            [
                "train-head",
                str(path / "manifest.jsonl"),
                str(path / "labels.jsonl"),
                str(path / "head.pt"),
                "--variant",
                state["variant"],
                "--updates",
                str(state["updates"]),
                "--accumulation",
                str(state["accumulation"]),
                "--seed",
                str(state["seed"]),
                *(
                    (
                        "--freeze-updates",
                        str(state["freeze_updates"]),
                        "--warmup-updates",
                        str(state["warmup_updates"]),
                        "--total-updates",
                        str(state["total_updates"]),
                        "--contrastive-updates",
                        str(state.get("contrastive_updates", 0)),
                        "--contrastive-weight",
                        str(state.get("contrastive_weight", 0.0)),
                        "--adapter-kind",
                        state.get("adapter_kind", "linear"),
                    )
                    if "total_updates" in state
                    else ()
                ),
                *(
                    ("--init-from", str(path / "init.pt"))
                    if state.get("init_from") and state["mode"] != "resume"
                    else ()
                ),
                *(("--head-lr", str(state["head_lr"])) if state.get("head_lr") else ()),
                "--teacher-labels",
                "--update-report",
                str(path / "updates.jsonl"),
                "--stop-file",
                str(path / "stop-training.request"),
                *self.model_args(),
                *options,
            ],
        )

    def run(self, path: Path, state: dict[str, Any]) -> None:
        try:
            if state["status"] == "downloading":
                self.fetch_youtube(path, state)
            if state["status"] == "inference":
                self.infer(path, state)
                state["status"] = "complete"
            elif state["status"] == "training":
                self.train(path, state)
                if (path / "stop-training.request").is_file():
                    report = path / "updates.jsonl"
                    completed = (
                        sum(1 for line in report.read_text(encoding="utf-8").splitlines() if line)
                        if report.is_file()
                        else 0
                    )
                    checkpoint = path / "head.pt"
                    detail = (
                        f"Checkpoint update terakhir ({completed}) tersimpan."
                        if checkpoint.is_file()
                        else "Dihentikan sebelum update pertama; checkpoint belum terbentuk."
                    )
                    state.update(
                        status="interrupted",
                        error=f"Training dihentikan setelah menyelesaikan update aktif. {detail}",
                    )
                else:
                    state["status"] = "complete"
            else:
                self.draft(path, state)
                state["status"] = "complete"
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            logger.exception("GPU run failed for %s", state["episode_id"])
            interrupted = self.stop.is_set() or self.cancel_requested.is_set()
            state.update(status="interrupted" if interrupted else "failed", error=str(exc))
        finally:
            state["ended_at"] = time.time()
            self.save(path, state)

    def draft(self, path: Path, state: dict[str, Any]) -> None:
        episode = state["episode_id"]
        draft = path / "draft"
        aligner = state["aligner"]
        if state.get("teacher_mode") == "sortformer-only":
            latest = self.episodes().get(episode)
            manifest = load_manifest(path / "manifest.jsonl")
            if (
                latest is None
                or not manifest
                or manifest[0].audio_sha256 != latest["record"]["audio_sha256"]
            ):
                raise ValueError("Episode tidak lagi cocok dengan inventaris train.")
            if self.missing_models("sortformer"):
                raise ValueError("Checkpoint Sortformer lokal belum lengkap.")
            self.command(
                path,
                state,
                [
                    "teacher-labels",
                    str(path / "manifest.jsonl"),
                    episode,
                    str(draft),
                    "--nemo",
                    str(self.nemo),
                    "--audio-root",
                    str(self.audio),
                    "--device",
                    "cuda:0",
                    "--stage-report",
                    str(path / "stages.jsonl"),
                ],
                monitor=True,
            )
            return
        if state.get("queued_at") is not None:
            latest = self.episodes().get(episode)
            manifest = load_manifest(path / "manifest.jsonl")
            if (
                latest is None
                or not manifest
                or manifest[0].audio_sha256 != latest["record"]["audio_sha256"]
            ):
                raise ValueError("Episode tidak lagi cocok dengan inventaris train.")
            if self.missing_models(aligner):
                raise ValueError("Snapshot model lokal belum lengkap.")
        if aligner == "qwen3":
            alignment_args = [
                "--qwen-aligner",
                str(self.qwen_aligner),
                "--qwen-aligner-revision",
                QWEN_ALIGNER_REVISION,
            ]
        else:
            alignment_args = self.scicom_args()
        self.command(
            path,
            state,
            [
                "teacher-draft",
                str(path / "manifest.jsonl"),
                episode,
                str(draft),
                *self.model_args(),
                "--aligner",
                aligner,
                *alignment_args,
                "--stage-report",
                str(path / "stages.jsonl"),
            ],
            monitor=True,
        )
        state["status"] = "importing"
        self.save(path, state)
        self.command(
            path,
            state,
            [
                "annotations",
                str(path / "annotation.sqlite"),
                "import",
                episode,
                str(draft / "manifest.jsonl"),
                str(draft / "transcript.jsonl"),
                "--audio-root",
                str(self.audio),
                "--words",
                str(draft / "words.jsonl"),
                "--uem",
                str(draft / "uem.jsonl"),
            ],
        )
