"""Command-line environment checks for the research pipeline."""

from __future__ import annotations

import argparse
import importlib.metadata
import shutil
import subprocess
import sys


def _doctor(check_gpu: bool) -> int:
    print(f"Python: {sys.version.split()[0]}")
    failed = False
    for executable in ("ffmpeg", "ffprobe"):
        location = shutil.which(executable)
        print(f"{executable}: {location or 'not found'}")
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
        except ImportError:
            print("PyTorch: not installed")
            return 1

        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            return 1
        probe = torch.randn((32, 32), device="cuda")
        result = (probe @ probe.T).mean().item()
        print(f"CUDA device: {torch.cuda.get_device_name()}")
        print(f"CUDA operation: passed ({result:.6f})")

    return int(failed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen-diar",
        description="Research pipeline tools for Qwen3-ASR podcast diarization.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    doctor_parser = commands.add_parser("doctor", help="Check local tools and optional GPU runtime.")
    doctor_parser.add_argument(
        "--gpu",
        action="store_true",
        help="Run a real PyTorch CUDA operation. Requires a working CUDA installation.",
    )
    commands.add_parser("version", help="Show installed package version.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "doctor":
        return _doctor(args.gpu)
    if args.command == "version":
        try:
            print(importlib.metadata.version("qwen3-asr-diarization"))
        except importlib.metadata.PackageNotFoundError:
            print("0.1.0 (source checkout)")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
