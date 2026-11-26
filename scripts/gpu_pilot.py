"""Exercise the real GPU pipeline on a short WAV and save evidence per stage."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from qwen3_asr_diarization.contracts import ContractError
from qwen3_asr_diarization.ingest import ingest_audio

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"


def record_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def pilot(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = {
        "mode": "fixture" if args.fixture else "real-models",
        "platform": platform.platform(),
        "python": sys.version,
        "device": "cpu" if args.fixture else args.device,
        "dtype": "float32" if args.fixture else args.dtype,
        "status": "failed",
        "stages": {},
    }
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    stage = "setup"

    def run(name: str, *arguments: str | Path, pip: bool = False) -> None:
        nonlocal stage
        stage = name
        module = "pip" if pip else "qwen3_asr_diarization.cli"
        command = [sys.executable, "-m", module, *map(str, arguments)]
        log = output / f"{name}.log"
        print(f"{name}: {log}", flush=True)
        with log.open("w", encoding="utf-8") as handle:
            status = subprocess.run(
                command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False
            )
        result["stages"][name] = {"exit_code": status.returncode, "log": log.name}
        if status.returncode:
            raise ContractError(f"{name} exited {status.returncode}; see {log}")

    try:
        run("packages", "freeze", "--exclude-editable", pip=True)
        run("pip-check", "check", pip=True)
        gpu_options = ("--gpu", "--gpu-device", args.device, "--gpu-dtype", args.dtype)
        run("doctor", "doctor", *(() if args.fixture else gpu_options))
        stage = "prepare-audio"
        if args.fixture:
            episode_id = "E_FIXTURE_001"
            manifest, labels, audio_root = (
                FIXTURES / "manifest.jsonl",
                FIXTURES / "intervals.jsonl",
                FIXTURES,
            )
            teacher_args: tuple[str | Path, ...] = ("--fixture",)
            training_args = teacher_args
        else:
            paths = (args.qwen, args.scicom, args.nemo)
            if (
                any(path is None for path in paths)
                or not args.qwen_revision
                or not args.scicom_revision
                or args.speech is None
                or not args.text
                or not args.text.strip()
            ):
                raise ContractError(
                    "provide local model snapshots and revisions, --speech, and --text"
                )
            audio_root = output / "wav16k"
            receipt = ingest_audio(args.speech, audio_root)
            if not 2 <= receipt.duration_s <= 15:
                raise ContractError("choose a single-speaker speech clip between 2 and 15 seconds")
            episode_id = "NATIVE_PILOT"
            manifest = output / "manifest.jsonl"
            labels = output / "intervals.jsonl"
            episode = {
                **asdict(receipt),
                "episode_id": episode_id,
                "show_id": "local-pilot",
                "person_ids": ["PILOT_SPEAKER"],
                "speaker_map": {"SPK0": "PILOT_SPEAKER"},
                "split": "train",
            }
            label = {
                "episode_id": episode_id,
                "start_s": 0,
                "end_s": receipt.duration_s,
                "speaker_id": "SPK0",
                "kind": "speech",
                "text": args.text,
                "provenance": "human",
            }
            for path, record in ((manifest, episode), (labels, label)):
                path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            training_args = (
                "--qwen",
                args.qwen.resolve(),
                "--qwen-revision",
                args.qwen_revision,
                "--nemo",
                args.nemo.resolve(),
                "--device",
                args.device,
                "--dtype",
                args.dtype,
            )
            teacher_args = (
                *training_args,
                "--scicom",
                args.scicom.resolve(),
                "--scicom-revision",
                args.scicom_revision,
            )

        common = ("--audio-root", audio_root)
        teacher = output / "teacher"
        run("teacher", "teacher-draft", manifest, episode_id, teacher, *common, *teacher_args)
        if not args.fixture:
            stage = "validate-teacher-alignment"
            words = [
                json.loads(line)
                for line in (teacher / "words.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            if not any(word["alignment_status"] == "aligned" for word in words):
                raise ContractError(
                    "no aligned words; select a clear Indonesian speech clip and inspect teacher output"
                )

        database, reference = output / "reference.sqlite", output / "reference"
        run(
            "import-reference",
            "annotations",
            database,
            "import",
            episode_id,
            manifest,
            labels,
            *common,
        )
        run(
            "export-reference",
            "annotations",
            database,
            "export",
            episode_id,
            reference,
            "--revision",
            "1",
        )

        checkpoint = output / "block24.pt"
        train = (
            "train-head",
            manifest,
            labels,
            checkpoint,
            *common,
            "--variant",
            "block24",
            "--updates",
            "1",
            *training_args,
        )
        run("train", *train)
        run("resume", *train, "--resume")
        shared, modular = output / "shared", output / "modular"
        run(
            "shared",
            "infer-episode",
            manifest,
            episode_id,
            shared,
            *common,
            "--checkpoint",
            checkpoint,
            *teacher_args,
        )
        run("modular", "infer-episode", manifest, episode_id, modular, *common, *teacher_args)
        run("score-shared", "score", "--pair", reference, shared)
        run("score-modular", "score", "--pair", reference, modular)
        result["status"] = "complete"
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        result["failure"] = {"stage": stage, "message": str(exc)}
        print(f"gpu-pilot: {stage}: {exc}", file=sys.stderr)
        return 1
    finally:
        record_json(output / "report.json", result)
        print(f"Report: {output / 'report.json'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for logs and outputs.")
    parser.add_argument(
        "--fixture", action="store_true", help="Exercise the harness with CPU fakes."
    )
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--qwen-revision")
    parser.add_argument("--scicom", type=Path)
    parser.add_argument("--scicom-revision")
    parser.add_argument("--nemo", type=Path)
    parser.add_argument("--speech", type=Path, help="Local single-speaker Indonesian speech clip.")
    parser.add_argument("--text", help="Reference text for that speech clip.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    try:
        return pilot(parser.parse_args())
    except OSError as exc:
        print(f"gpu-pilot: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
