"""Command line for the shared head and experiment runner."""

import argparse
import json
import sys
from pathlib import Path

from qwen3_asr_diarization.contracts import ContractError
from qwen3_asr_diarization.model_adapters import ASR
from qwen3_asr_diarization.model_runtime import load_qwen


def add_experiment_commands(commands: argparse._SubParsersAction) -> None:
    train = commands.add_parser("train-head", help="Train or resume a shared diarization head.")
    train.add_argument("manifest", type=Path)
    train.add_argument("intervals", type=Path)
    train.add_argument("checkpoint", type=Path)
    train.add_argument("--audio-root", type=Path, required=True)
    train.add_argument("--variant", choices=("block14", "block24", "weighted"), required=True)
    train.add_argument("--updates", type=int, default=1)
    train.add_argument("--accumulation", type=int, default=1)
    train.add_argument("--seed", type=int, default=19)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--fixture", action="store_true")
    train.add_argument("--device", default=None)
    train.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default=None)
    train.add_argument("--qwen", type=Path)
    train.add_argument("--qwen-revision")
    train.add_argument("--nemo", type=Path)


def run_training_command(args: argparse.Namespace) -> int:
    try:
        from qwen3_asr_diarization.training import FixtureEncoder, train

        device = args.device or ("cpu" if args.fixture else "cuda:0")
        dtype = args.dtype or ("float32" if args.fixture else "bfloat16")
        encoder: ASR
        if args.fixture:
            if args.nemo or args.qwen or args.qwen_revision or dtype != "float32":
                raise ContractError("fixture mode uses synthetic float32 features without weights")
            encoder = FixtureEncoder(device)
        else:
            if not args.qwen or not args.qwen_revision or not args.nemo:
                raise ContractError("provide --qwen, --qwen-revision, and --nemo")
            encoder = load_qwen(args.qwen, args.qwen_revision, device, dtype)
        reports = train(
            manifest=args.manifest,
            intervals=args.intervals,
            audio_root=args.audio_root,
            checkpoint=args.checkpoint,
            encoder=encoder,
            variant=args.variant,
            device=device,
            dtype=dtype,
            nemo=args.nemo,
            fixture=args.fixture,
            updates=args.updates,
            accumulation=args.accumulation,
            seed=args.seed,
            resume=args.resume,
        )
        print(json.dumps({"checkpoint": str(args.checkpoint), "updates": reports}, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"train-head: {exc}", file=sys.stderr)
        return 1
    return 0
