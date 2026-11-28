"""Command-line entry point for environment checks and data validation."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import subprocess
import sys
import wave
from dataclasses import asdict
from pathlib import Path

from qwen3_asr_diarization.annotation_cli import add_annotation_commands, run_annotation_command
from qwen3_asr_diarization.contracts import (
    ContractError,
    IntervalRecord,
    load_intervals,
    load_manifest,
    load_uem,
    load_words,
    validate_run_metadata,
)
from qwen3_asr_diarization.experiment_cli import (
    add_experiment_commands,
    run_cache_command,
    run_inference_command,
    run_training_command,
)
from qwen3_asr_diarization.grid import training_windows
from qwen3_asr_diarization.ingest import audit_split, ingest_audio
from qwen3_asr_diarization.scoring import score_corpus
from qwen3_asr_diarization.teacher_cli import (
    add_teacher_command,
    run_teacher_command,
    run_teacher_labels_command,
)


def _doctor(check_gpu: bool, gpu_device: str = "cuda:0", gpu_dtype: str = "float32") -> int:
    print(f"Python: {sys.version.split()[0]}")
    failed = False
    for executable in ("ffmpeg", "ffprobe"):
        location = shutil.which(executable)
        status = location if location else "not found"
        print(f"{executable}: {status}")
        failed |= location is None
        if location:
            result = subprocess.run(
                [location, "-version"],
                check=False,
                capture_output=True,
                text=True,
            )
            first_line = (result.stdout or result.stderr).splitlines()
            if result.returncode == 0 and first_line:
                print(f"  {first_line[0]}")
            else:
                print("  version check failed")
                failed = True

    if check_gpu:
        try:
            import torch
        except (ImportError, OSError) as exc:
            print(f"PyTorch could not be loaded: {exc}", file=sys.stderr)
            return 1

        print(f"PyTorch: {torch.__version__}")
        print(f"PyTorch CUDA build: {torch.version.cuda}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            return 1
        try:
            device = torch.device(gpu_device)
            if device.type != "cuda":
                raise ValueError("--gpu-device must select a CUDA device")
            props = torch.cuda.get_device_properties(device)
            print(f"CUDA device: {props.name} ({device})")
            print(f"Compute capability: {props.major}.{props.minor}")
            print(f"Total VRAM: {props.total_memory / 2**30:.2f} GiB")
            print(f"Probe dtype: {gpu_dtype}")
            probe = torch.randn((32, 32), device=device, dtype=getattr(torch, gpu_dtype))
            cuda_result = (probe @ probe.T).mean().item()
        except (RuntimeError, ValueError, AssertionError) as exc:
            print(f"CUDA operation failed: {exc}", file=sys.stderr)
            return 1
        print(f"CUDA operation: passed ({cuda_result:.6f})")

    return int(failed)


def _validate_manifest(manifest_path: Path, audio_root: Path | None) -> int:
    try:
        records = load_manifest(manifest_path, audio_root=audio_root)
    except (OSError, json.JSONDecodeError, ContractError) as exc:
        print(f"Invalid manifest: {exc}", file=sys.stderr)
        return 1

    print(f"Manifest valid: {len(records)} episode(s)")
    return 0


def _validate_annotations(manifest_path: Path, intervals_path: Path) -> int:
    try:
        episodes = load_manifest(manifest_path)
        intervals = load_intervals(intervals_path, episodes)
    except (OSError, json.JSONDecodeError, ContractError) as exc:
        print(f"Invalid annotations: {exc}", file=sys.stderr)
        return 1
    print(f"Annotations valid: {len(episodes)} episode(s), {len(intervals)} interval(s)")
    return 0


def _validate_experiment_bundle(
    manifest_path: Path,
    intervals_path: Path,
    uem_path: Path,
    words_path: Path,
    metadata_path: Path,
) -> int:
    try:
        episodes = load_manifest(manifest_path)
        intervals = load_intervals(intervals_path, episodes)
        uem_regions = load_uem(uem_path, episodes)
        words = load_words(words_path, episodes)
        metadata = validate_run_metadata(metadata_path)
        episode_ids = {episode.episode_id for episode in episodes}
        if any(interval.episode_id not in episode_ids for interval in intervals):
            raise ContractError("annotation references an unknown episode")
        if metadata["status"] == "complete" and not metadata["artifacts"]:
            raise ContractError("complete run metadata must list at least one artifact")
    except (OSError, json.JSONDecodeError, ContractError) as exc:
        print(f"Invalid experiment bundle: {exc}", file=sys.stderr)
        return 1
    print(
        f"Experiment bundle valid: {len(episodes)} episode(s), "
        f"{len(intervals)} annotation(s), {len(uem_regions)} UEM region(s), "
        f"{len(words)} word(s), "
        f"run {metadata['run_id']} ({metadata['status']})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen-diar",
        description="Research pipeline tools for Qwen3-ASR podcast diarization.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_annotation_commands(commands)
    add_teacher_command(commands)
    add_experiment_commands(commands)
    scorer = commands.add_parser("score", help="Score paired episode exports.")
    scorer.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("REFERENCE", "HYPOTHESIS"),
    )

    train_parser = commands.add_parser(
        "train-manifest", help="Write independent training windows as JSONL."
    )
    train_parser.add_argument("manifest", type=Path)
    train_parser.add_argument("intervals", type=Path)

    ingest_parser = commands.add_parser("ingest-audio", help="Normalize a local audio file.")
    ingest_parser.add_argument("source", type=Path)
    ingest_parser.add_argument("--audio-root", type=Path, required=True)

    audit_parser = commands.add_parser("audit-split", help="Audit a proposed episode manifest.")
    audit_parser.add_argument("manifest", type=Path)
    audit_parser.add_argument("--audio-root", type=Path)

    doctor_parser = commands.add_parser(
        "doctor", help="Check local tools and optional GPU runtime."
    )
    doctor_parser.add_argument(
        "--gpu",
        action="store_true",
        help="Run a real PyTorch CUDA operation. Requires a working CUDA installation.",
    )
    doctor_parser.add_argument("--gpu-device", default="cuda:0")
    doctor_parser.add_argument(
        "--gpu-dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )

    manifest_parser = commands.add_parser(
        "validate-manifest", help="Validate episode JSONL records."
    )
    manifest_parser.add_argument("manifest", type=Path)
    manifest_parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help="Resolve each relative audio_path under this directory and require the file to exist.",
    )

    annotation_parser = commands.add_parser(
        "validate-annotations",
        help="Validate JSONL annotation intervals against an episode manifest.",
    )
    annotation_parser.add_argument("manifest", type=Path)
    annotation_parser.add_argument("intervals", type=Path)

    bundle_parser = commands.add_parser(
        "validate-bundle",
        help="Validate manifest, annotations, UEM and run metadata together.",
    )
    bundle_parser.add_argument("manifest", type=Path)
    bundle_parser.add_argument("intervals", type=Path)
    bundle_parser.add_argument("uem", type=Path)
    bundle_parser.add_argument("words", type=Path)
    bundle_parser.add_argument("run_metadata", type=Path)

    commands.add_parser("version", help="Show installed package version.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command in {"infer-episode", "run-matrix"}:
        return run_inference_command(args)
    if args.command == "train-head":
        return run_training_command(args)
    if args.command == "cache-features":
        return run_cache_command(args)
    if args.command == "teacher-draft":
        return run_teacher_command(args)
    if args.command == "teacher-labels":
        return run_teacher_labels_command(args)
    if args.command == "score":
        try:
            print(
                json.dumps(
                    score_corpus([(ref, hyp) for ref, hyp in args.pair]), indent=2, allow_nan=False
                )
            )
        except ImportError as exc:
            print(f'Scoring requires python -m pip install -e ".[scoring]": {exc}', file=sys.stderr)
            return 1
        except (OSError, ValueError) as exc:
            print(f"score: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "annotations":
        return run_annotation_command(args)
    if args.command == "train-manifest":
        try:
            episodes = load_manifest(args.manifest)
            intervals_by_episode: dict[str, list[IntervalRecord]] = {}
            for interval in load_intervals(args.intervals, episodes):
                intervals_by_episode.setdefault(interval.episode_id, []).append(interval)
            train_episodes = [episode for episode in episodes if episode.split == "train"]
            if not train_episodes:
                raise ContractError("manifest has no train episodes")
            missing = [
                episode.episode_id
                for episode in train_episodes
                if episode.episode_id not in intervals_by_episode
            ]
            if missing:
                raise ContractError(f"train episodes lack annotations: {', '.join(missing)}")
            for episode in train_episodes:
                for window in training_windows(episode, intervals_by_episode[episode.episode_id]):
                    print(json.dumps(asdict(window), separators=(",", ":")))
        except (OSError, ContractError) as exc:
            print(f"train-manifest: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command in {"ingest-audio", "audit-split"}:
        try:
            if args.command == "ingest-audio":
                print(json.dumps(asdict(ingest_audio(args.source, args.audio_root)), indent=2))
                return 0
            episodes = load_manifest(args.manifest, args.audio_root, check_split=False)
            report, valid = audit_split(episodes)
            print(json.dumps(report, indent=2))
            return 0 if valid else 1
        except (OSError, EOFError, wave.Error, ContractError) as exc:
            print(f"{args.command}: {exc}", file=sys.stderr)
            return 1
    if args.command == "doctor":
        return _doctor(args.gpu, args.gpu_device, args.gpu_dtype)
    if args.command == "validate-manifest":
        return _validate_manifest(args.manifest, args.audio_root)
    if args.command == "validate-annotations":
        return _validate_annotations(args.manifest, args.intervals)
    if args.command == "validate-bundle":
        return _validate_experiment_bundle(
            args.manifest,
            args.intervals,
            args.uem,
            args.words,
            args.run_metadata,
        )
    if args.command == "version":
        try:
            print(importlib.metadata.version("qwen3-asr-diarization"))
        except importlib.metadata.PackageNotFoundError:
            print("0.1.0 (source checkout)")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
