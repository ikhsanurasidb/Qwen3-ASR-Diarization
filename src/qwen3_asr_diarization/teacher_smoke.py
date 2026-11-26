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
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any
from uuid import uuid4

from qwen3_asr_diarization.contracts import parse_episode_record
from qwen3_asr_diarization.model_runtime import QWEN_ALIGNER_REVISION

logger = logging.getLogger(__name__)
RUN_ID = re.compile(r"(?:teacher-smoke|inference)-[A-Za-z0-9_-]+-[0-9a-f]{12}")
ACTIVE_STATUSES = {"teacher", "importing", "inference"}
QWEN_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
SCICOM_REVISION = "f5412415e8ab44c3ff29908b50c490cb2b1fadec"


class TeacherSmoke:
    def __init__(self, data: Path, runs: Path):
        self.data = data
        self.runs = runs
        self.audio = data / "wav16k"
        models = data / "models"
        self.qwen = models / "qwen"
        self.scicom = models / "scicom"
        self.qwen_aligner = models / "qwen-aligner"
        self.nemo = models / "nemo" / "diar_streaming_sortformer_4spk-v2.1.nemo"
        self.lock = Lock()
        self.stop = Event()
        self.worker: Thread | None = None

    def missing_models(self, aligner: str = "scicom") -> list[str]:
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
        else:
            paths.extend((self.scicom / "align.py", self.scicom / "model.safetensors"))
        return [str(path.relative_to(self.data)) for path in paths if not path.is_file()]

    def episodes(self) -> dict[str, dict[str, Any]]:
        inventory = self.data / "inventory.csv"
        if not inventory.is_file():
            return {}
        episodes = {}
        with inventory.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                episode = row.get("episode_id") or ""
                if (
                    not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", episode)
                    or row.get("proposed_split") != "train"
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
                        split="train",
                    )
                    parsed = parse_episode_record(record, 1)
                    wav = (self.audio / parsed.audio_path).resolve()
                    if wav.is_relative_to(self.audio) and wav.is_file():
                        episodes[episode] = {
                            "title": row.get("source_title") or episode,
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
        return {**state, "stages": stages}

    def history(self, prefix: str = "teacher-smoke") -> list[dict[str, Any]]:
        states = []
        for path in self.runs.glob(f"{prefix}-*/status.json"):
            if RUN_ID.fullmatch(path.parent.name):
                states.append(self.state(path.parent.name))
        return sorted(states, key=lambda item: item["started_at"], reverse=True)

    def start(self, episode: str, aligner: str = "scicom") -> dict[str, Any]:
        if aligner not in {"scicom", "qwen3"}:
            raise ValueError("Pilih aligner Scicom atau Qwen3.")
        return self.start_run(episode, {"aligner": aligner, "status": "teacher"}, "teacher-smoke")

    def checkpoints(self) -> dict[str, Path]:
        return {
            path.relative_to(self.runs).as_posix(): path
            for path in sorted(self.runs.rglob("*.pt"))
            if path.is_file() and path.resolve().is_relative_to(self.runs)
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
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold harus di antara 0 dan 1.")
        if mode == "checkpoint" and (not checkpoint or checkpoint not in self.checkpoints()):
            raise ValueError("Pilih checkpoint .pt yang tersedia di runs/.")
        options = {
            "aligner": "scicom",
            "status": "inference",
            "mode": mode,
            "variant": variant if mode == "untrained" else None,
            "checkpoint": checkpoint if mode == "checkpoint" else None,
            "fifo_only": fifo_only if mode != "modular" else False,
            "threshold": threshold,
        }
        return self.start_run(episode, options, "inference")

    def start_run(self, episode: str, options: dict[str, Any], prefix: str) -> dict[str, Any]:
        with self.lock:
            if self.stop.is_set() or (self.worker and self.worker.is_alive()):
                raise ValueError("GPU sedang menjalankan Teacher Draft atau Inference.")
            if self.missing_models(options["aligner"]):
                raise ValueError("Snapshot model lokal belum lengkap.")
            item = self.episodes().get(episode)
            if item is None:
                raise ValueError("Episode train berizin dengan receipt WAV tidak ditemukan.")
            path = self.runs / f"{prefix}-{episode}-{uuid4().hex[:12]}"
            path.mkdir(parents=True, exist_ok=False)
            (path / "manifest.jsonl").write_text(
                json.dumps(item["record"], ensure_ascii=False) + "\n", encoding="utf-8"
            )
            state = {
                "run_id": path.name,
                "episode_id": episode,
                "title": item["title"],
                **options,
                "started_at": time.time(),
                "ended_at": None,
                "sampled_peak_mib": None,
                "error": None,
            }
            self.save(path, state)
            self.worker = Thread(target=self.run, args=(path, state), name="episode-gpu-run")
            self.worker.start()
            return dict(state)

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
        for state in self.history() + self.history("inference"):
            if state["status"] in ACTIVE_STATUSES:
                state.update(
                    status="interrupted",
                    ended_at=time.time(),
                    error="Server berhenti saat run aktif.",
                )
                self.save(self.runs / state["run_id"], state)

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
        with (
            (
                path / ("inference.log" if path.name.startswith("inference-") else "teacher.log")
            ).open("ab") as log,
            subprocess.Popen(
                [sys.executable, "-m", "qwen3_asr_diarization.cli", *arguments],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            ) as child,
        ):
            try:
                while child.poll() is None and not self.stop.wait(2):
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

    def run(self, path: Path, state: dict[str, Any]) -> None:
        try:
            if state["status"] == "inference":
                self.infer(path, state)
            else:
                self.draft(path, state)
            state["status"] = "complete"
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            logger.exception("GPU run failed for %s", state["episode_id"])
            state.update(status="interrupted" if self.stop.is_set() else "failed", error=str(exc))
        finally:
            state["ended_at"] = time.time()
            self.save(path, state)

    def draft(self, path: Path, state: dict[str, Any]) -> None:
        episode = state["episode_id"]
        draft = path / "draft"
        aligner = state["aligner"]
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
