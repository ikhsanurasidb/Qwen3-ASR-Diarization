"""Command line for producing offline teacher drafts."""

import argparse
import json
import sys
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from pathlib import Path

from qwen3_asr_diarization.contracts import (
    ContractError,
    load_manifest,
    sha256_file,
    validate_episode_audio,
)
from qwen3_asr_diarization.model_adapters import Aligner
from qwen3_asr_diarization.model_runtime import (
    SORTFORMER_FRAMES,
    load_nemo,
    load_qwen,
    load_qwen_aligner,
    load_scicom,
)
from qwen3_asr_diarization.teacher import (
    FixtureTeacher,
    write_diarization_labels,
    write_teacher_draft,
)


def add_teacher_command(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("teacher-draft", help="Generate one offline annotation draft.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("episode_id")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument(
        "--fixture", action="store_true", help="Use the bundled synthetic WAV only."
    )
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--qwen-revision")
    parser.add_argument("--scicom", type=Path)
    parser.add_argument("--scicom-revision")
    parser.add_argument("--aligner", choices=("scicom", "qwen3"), default="scicom")
    parser.add_argument("--qwen-aligner", type=Path)
    parser.add_argument("--qwen-aligner-revision")
    parser.add_argument("--nemo", type=Path)
    parser.add_argument("--postprocessing", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument(
        "--stage-report", type=Path, help="Write stage start and finish events to JSONL."
    )

    labels = commands.add_parser(
        "teacher-labels", help="Generate Sortformer diarization labels without ASR or alignment."
    )
    labels.add_argument("manifest", type=Path)
    labels.add_argument("episode_id")
    labels.add_argument("destination", type=Path)
    labels.add_argument("--audio-root", type=Path, required=True)
    labels.add_argument("--nemo", type=Path, required=True)
    labels.add_argument("--postprocessing", type=Path)
    labels.add_argument("--device", default="cuda:0")
    labels.add_argument(
        "--stage-report", type=Path, help="Write stage start and finish events to JSONL."
    )


def run_teacher_command(args: argparse.Namespace) -> int:
    try:
        episode = next(
            (ep for ep in load_manifest(args.manifest) if ep.episode_id == args.episode_id), None
        )
        if episode is None:
            raise ContractError(f"unknown episode: {args.episode_id}")
        frames, width = validate_episode_audio(episode, args.audio_root)
        if width != 2 or frames != round(episode.duration_s * episode.sample_rate_hz):
            raise ContractError("teacher requires PCM16 audio with exact sample count")
        wav = (args.audio_root / episode.audio_path).resolve()
        stage_report: Path | None = args.stage_report

        def report_stage(name: str, seconds: float | None) -> None:
            if stage_report is None:
                return
            event = {"stage": name, "duration_s": seconds}
            with stage_report.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")

        if stage_report is not None:
            stage_report.touch(exist_ok=False)
        if args.fixture:
            if episode.audio_sha256 != FixtureTeacher.audio_hash:
                raise ContractError("--fixture only accepts the bundled synthetic audio")
            write_teacher_draft(
                episode,
                wav,
                args.destination,
                asr=FixtureTeacher,
                aligner=FixtureTeacher,
                diarizer=FixtureTeacher,
                configuration={"mode": "fixture"},
                report_stage=report_stage,
            )
        else:
            if not all((args.qwen, args.qwen_revision, args.nemo)):
                raise ContractError("provide --qwen, --qwen-revision and --nemo")
            if not args.qwen.is_dir() or not args.nemo.is_file():
                raise ContractError("Qwen must be a local snapshot directory and NeMo a .nemo file")
            aligner: Callable[[], Aligner]
            if args.aligner == "qwen3":
                if not args.qwen_aligner or not args.qwen_aligner_revision:
                    raise ContractError("provide --qwen-aligner and --qwen-aligner-revision")
                if not args.qwen_aligner.is_dir():
                    raise ContractError("Qwen3 aligner must be a local snapshot directory")
                aligner = partial(
                    load_qwen_aligner,
                    args.qwen_aligner,
                    args.qwen_aligner_revision,
                    args.device,
                    args.dtype,
                )
            else:
                if not args.scicom or not args.scicom_revision:
                    raise ContractError("provide --scicom and --scicom-revision")
                if not args.scicom.is_dir():
                    raise ContractError("Scicom must be a local snapshot directory")
                aligner = partial(
                    load_scicom, args.scicom, args.scicom_revision, args.device, args.dtype
                )
            write_teacher_draft(
                episode,
                wav,
                args.destination,
                asr=lambda: load_qwen(args.qwen, args.qwen_revision, args.device, args.dtype),
                aligner=aligner,
                diarizer=lambda: load_nemo(args.nemo, args.device, args.postprocessing),
                report_stage=report_stage,
                configuration={
                    "mode": "models",
                    "device": args.device,
                    "asr_aligner_dtype": args.dtype,
                    "sortformer_frames": SORTFORMER_FRAMES,
                    "postprocessing_sha256": sha256_file(args.postprocessing)
                    if args.postprocessing
                    else None,
                    "manifest_sha256": sha256_file(args.manifest),
                    "versions": {
                        name: version(name)
                        for name in ("qwen-asr", "nemo-toolkit", "torch", "transformers")
                    },
                    "audio_block_seconds": 30,
                    "asr_language": "Indonesian",
                    "aligner_backend": args.aligner,
                    "aligner_language": "Indonesian" if args.aligner == "qwen3" else "id",
                },
            )
    except ImportError as exc:
        print(
            f'Install the model profiles ".[teacher,gpu]" on the workstation: {exc}',
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"teacher-draft: {exc}", file=sys.stderr)
        return 1
    print(args.destination)
    return 0


def run_teacher_labels_command(args: argparse.Namespace) -> int:
    try:
        episode = next(
            (ep for ep in load_manifest(args.manifest) if ep.episode_id == args.episode_id), None
        )
        if episode is None:
            raise ContractError(f"unknown episode: {args.episode_id}")
        frames, width = validate_episode_audio(episode, args.audio_root)
        if width != 2 or frames != round(episode.duration_s * episode.sample_rate_hz):
            raise ContractError("teacher requires PCM16 audio with exact sample count")
        if not args.nemo.is_file():
            raise ContractError("NeMo Sortformer must be a local .nemo file")
        wav = (args.audio_root / episode.audio_path).resolve()
        stage_report: Path | None = args.stage_report

        def report_stage(name: str, seconds: float | None) -> None:
            if stage_report is None:
                return
            event = {"stage": name, "duration_s": seconds}
            with stage_report.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")

        if stage_report is not None:
            stage_report.touch(exist_ok=False)
        write_diarization_labels(
            episode,
            wav,
            args.destination,
            diarizer=lambda: load_nemo(args.nemo, args.device, args.postprocessing),
            configuration={
                "mode": "sortformer-only",
                "device": args.device,
                "sortformer_frames": SORTFORMER_FRAMES,
                "postprocessing_sha256": sha256_file(args.postprocessing)
                if args.postprocessing
                else None,
                "manifest_sha256": sha256_file(args.manifest),
            },
            report_stage=report_stage,
        )
    except ImportError as exc:
        print(
            f'Install the model profiles ".[teacher,gpu]" on the workstation: {exc}',
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"teacher-labels: {exc}", file=sys.stderr)
        return 1
    print(args.destination)
    return 0
