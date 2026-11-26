"""Command line for producing offline teacher drafts."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

from qwen3_asr_diarization.contracts import (
    ContractError,
    load_manifest,
    sha256_file,
    validate_episode_audio,
)
from qwen3_asr_diarization.model_runtime import (
    SORTFORMER_FRAMES,
    load_nemo,
    load_qwen,
    load_scicom,
)
from qwen3_asr_diarization.teacher import FixtureTeacher, write_teacher_draft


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
    parser.add_argument("--nemo", type=Path)
    parser.add_argument("--postprocessing", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument(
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
            if not all(
                (args.qwen, args.qwen_revision, args.scicom, args.scicom_revision, args.nemo)
            ):
                raise ContractError(
                    "provide --qwen, --qwen-revision, --scicom, --scicom-revision and --nemo"
                )
            if not args.qwen.is_dir() or not args.scicom.is_dir() or not args.nemo.is_file():
                raise ContractError(
                    "Qwen/Scicom must be local snapshot directories and NeMo a .nemo file"
                )
            write_teacher_draft(
                episode,
                wav,
                args.destination,
                asr=lambda: load_qwen(args.qwen, args.qwen_revision, args.device, args.dtype),
                aligner=lambda: load_scicom(
                    args.scicom, args.scicom_revision, args.device, args.dtype
                ),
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
                    "aligner_language": "id",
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
