"""Command line for the shared head and experiment runner."""

import argparse
import json
import sys
import time
from pathlib import Path

from qwen3_asr_diarization.contracts import ContractError
from qwen3_asr_diarization.model_adapters import FeatureEncoder

# Mirrors training.VARIANTS; kept here so the CLI parser does not import torch.
VARIANT_NAMES = ("block08", "block14", "block24", "weighted")
from qwen3_asr_diarization.model_runtime import load_qwen


def add_experiment_commands(commands: argparse._SubParsersAction) -> None:
    train = commands.add_parser("train-head", help="Train or resume a shared diarization head.")
    train.add_argument("manifest", type=Path)
    train.add_argument("intervals", type=Path)
    train.add_argument("checkpoint", type=Path)
    train.add_argument("--audio-root", type=Path, required=True)
    train.add_argument("--variant", choices=VARIANT_NAMES, required=True)
    train.add_argument("--updates", type=int, default=1)
    train.add_argument("--accumulation", type=int, default=1)
    train.add_argument("--seed", type=int, default=19)
    train.add_argument("--resume", action="store_true")
    train.add_argument(
        "--window-seconds",
        type=int,
        default=180,
        help="Training window length, a multiple of 30 s, so the speaker cache is exercised.",
    )
    train.add_argument("--stride-seconds", type=int, default=90, help="A multiple of 30 s.")
    train.add_argument(
        "--freeze-updates",
        type=int,
        default=100,
        help="Train only the adapter (pretrained transformer and classifier frozen) this long.",
    )
    train.add_argument("--warmup-updates", type=int, default=50, help="Linear LR warmup.")
    train.add_argument(
        "--total-updates",
        type=int,
        help="Cosine schedule horizon (default: --updates). Give every resumed part the "
        "same total so they share one schedule.",
    )
    train.add_argument("--clip-norm", type=float, default=1.0, help="Gradient norm clipping.")
    train.add_argument(
        "--norm-windows",
        type=int,
        default=32,
        help="Training windows used to measure per-channel feature mean/std (0 disables).",
    )
    train.add_argument(
        "--contrastive-updates",
        type=int,
        default=3000,
        help="Stage 0: adapter-only speaker-contrastive updates (one window each) before "
        "diarization; counted in --updates and --total-updates.",
    )
    train.add_argument(
        "--contrastive-weight",
        type=float,
        default=0.2,
        help="Weight of the auxiliary contrastive loss during diarization (0 disables).",
    )
    train.add_argument("--contrastive-frames", type=int, default=768)
    train.add_argument(
        "--no-adapter-norm", action="store_true", help="Omit the LayerNorm before the adapter."
    )
    train.add_argument(
        "--adapter-kind",
        choices=("linear", "dwconv"),
        default="dwconv",
        help="dwconv adds a residual depthwise temporal conv (9 frames) after the linear map.",
    )
    train.add_argument(
        "--no-collapse-stop",
        action="store_true",
        help="Only report a flat output instead of stopping the run.",
    )
    train.add_argument(
        "--init-from",
        type=Path,
        help="Start a new run from this checkpoint's weights and input statistics (fresh "
        "optimizer and LR schedule; --variant and --adapter-kind must match it).",
    )
    train.add_argument(
        "--head-lr",
        type=float,
        help="Learning rate of the pretrained transformer and classifier (default 5e-5).",
    )
    train.add_argument("--update-report", type=Path, help="Write saved optimizer updates to JSONL.")
    train.add_argument("--stop-file", type=Path, help="Stop after the current saved update.")
    train.add_argument(
        "--teacher-labels", action="store_true", help="Allow local Sortformer draft slots."
    )
    train.add_argument("--fixture", action="store_true")
    train.add_argument("--device", default=None)
    train.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default=None)
    train.add_argument("--qwen", type=Path)
    train.add_argument("--qwen-revision")
    train.add_argument("--nemo", type=Path)

    cache = commands.add_parser(
        "cache-features",
        help="Encode train/dev episodes once and store Qwen features on the 80 ms grid.",
    )
    cache.add_argument("manifest", type=Path)
    cache.add_argument("cache_root", type=Path)
    cache.add_argument("--audio-root", type=Path, required=True)
    cache.add_argument("--splits", nargs="+", choices=("train", "dev"), default=["train", "dev"])
    cache.add_argument("--episodes", nargs="+", help="Only these episode IDs (layer-probe subset).")
    cache.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Qwen audio blocks 1-24; default 8 12 14 16 20 24.",
    )
    cache.add_argument("--fixture", action="store_true")
    cache.add_argument("--device", default=None)
    cache.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default=None)
    cache.add_argument("--qwen", type=Path)
    cache.add_argument("--qwen-revision")

    inference = commands.add_parser(
        "infer-episode", help="Write predictions from one normalized WAV."
    )
    matrix = commands.add_parser("run-matrix", help="Execute all frozen experiment conditions.")
    for parser in (inference, matrix):
        parser.add_argument("manifest", type=Path)
        if parser is inference:
            parser.add_argument("episode_id")
        parser.add_argument("destination", type=Path)
        parser.add_argument("--audio-root", type=Path, required=True)
        parser.add_argument("--fixture", action="store_true")
        parser.add_argument("--device")
        parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
        parser.add_argument("--qwen", type=Path)
        parser.add_argument("--qwen-revision")
        parser.add_argument("--scicom", type=Path)
        parser.add_argument("--scicom-revision")
        parser.add_argument("--nemo", type=Path)
        parser.add_argument("--postprocessing", type=Path)
    shared = inference.add_mutually_exclusive_group()
    shared.add_argument("--checkpoint", type=Path)
    shared.add_argument(
        "--untrained-head",
        choices=VARIANT_NAMES,
        help="Generate a mechanical head trace before training.",
    )
    inference.add_argument("--threshold", type=float, default=0.5)
    inference.add_argument("--fifo-only", action="store_true")
    matrix.add_argument("--config", type=Path, required=True)
    matrix.add_argument("--warmup", help="ID of a non-test warm-up episode outside the matrix.")
    matrix.add_argument("--repeats", type=int, default=1)


def run_cache_command(args: argparse.Namespace) -> int:
    try:
        from qwen3_asr_diarization.contracts import load_manifest
        from qwen3_asr_diarization.feature_cache import build_episode_cache
        from qwen3_asr_diarization.model_adapters import FEATURE_LAYERS
        from qwen3_asr_diarization.training import FixtureEncoder

        device = args.device or ("cpu" if args.fixture else "cuda:0")
        dtype = args.dtype or ("float32" if args.fixture else "bfloat16")
        layers = tuple(args.layers or FEATURE_LAYERS)
        episodes = [ep for ep in load_manifest(args.manifest) if ep.split in args.splits]
        if args.episodes:
            unknown = set(args.episodes) - {ep.episode_id for ep in episodes}
            if unknown:
                raise ContractError(f"episodes not in the selected splits: {sorted(unknown)}")
            episodes = [ep for ep in episodes if ep.episode_id in args.episodes]
        if not episodes:
            raise ContractError("no episodes to cache")
        encoder: FeatureEncoder
        if args.fixture:
            if args.qwen or args.qwen_revision or dtype != "float32":
                raise ContractError("fixture mode uses synthetic float32 features without weights")
            encoder = FixtureEncoder(device)
        else:
            if not args.qwen or not args.qwen_revision:
                raise ContractError("provide --qwen and --qwen-revision")
            encoder = load_qwen(args.qwen, args.qwen_revision, device, dtype)
        started = time.monotonic()
        for number, episode in enumerate(episodes, start=1):
            began = time.monotonic()
            metadata, built = build_episode_cache(
                encoder,
                episode,
                audio_root=args.audio_root,
                cache_root=args.cache_root,
                layers=layers,
                encoder_dtype=dtype,
                device=device,
            )
            print(
                json.dumps(
                    {
                        "episode": episode.episode_id,
                        "index": f"{number}/{len(episodes)}",
                        "split": episode.split,
                        "frames": metadata["frames"],
                        "built": built,
                        "seconds": round(time.monotonic() - began, 1),
                        "layer_stats": metadata.get("layer_stats"),
                    }
                ),
                flush=True,
            )
        print(json.dumps({"episodes": len(episodes), "seconds": time.monotonic() - started}))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"cache-features: {exc}", file=sys.stderr)
        return 1
    return 0


def run_training_command(args: argparse.Namespace) -> int:
    try:
        from qwen3_asr_diarization.training import FixtureEncoder, train

        device = args.device or ("cpu" if args.fixture else "cuda:0")
        dtype = args.dtype or ("float32" if args.fixture else "bfloat16")
        update_report: Path | None = args.update_report

        def report_update(record: dict) -> None:
            if update_report is not None:
                with update_report.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, allow_nan=False) + "\n")

        if update_report is not None:
            update_report.touch(exist_ok=False)
        encoder: FeatureEncoder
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
            teacher_labels=args.teacher_labels,
            window_s=args.window_seconds,
            stride_s=args.stride_seconds,
            report_update=report_update,
            freeze_updates=args.freeze_updates,
            warmup_updates=args.warmup_updates,
            total_updates=args.total_updates,
            clip_norm=args.clip_norm,
            norm_windows=args.norm_windows,
            collapse_stop=not args.no_collapse_stop,
            contrastive_updates=args.contrastive_updates,
            contrastive_weight=args.contrastive_weight,
            contrastive_frames=args.contrastive_frames,
            adapter_norm=not args.no_adapter_norm,
            adapter_kind=args.adapter_kind,
            init_from=args.init_from,
            head_lr=args.head_lr,
            stop_requested=(lambda: args.stop_file is not None and args.stop_file.is_file()),
        )
        print(json.dumps({"checkpoint": str(args.checkpoint), "updates": reports}, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"train-head: {exc}", file=sys.stderr)
        return 1
    return 0


def _condition_path(config_path: Path, value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ContractError("checkpoint must be a path string")
    return (config_path.parent / value).resolve(strict=True)


def run_inference_command(args: argparse.Namespace) -> int:
    try:
        from qwen3_asr_diarization.contracts import load_manifest
        from qwen3_asr_diarization.runner import (
            Condition,
            Runtime,
            run_episode,
            run_matrix,
        )

        device = args.device or ("cpu" if args.fixture else "cuda:0")
        dtype = args.dtype or ("float32" if args.fixture else "bfloat16")
        if args.fixture and (
            args.qwen
            or args.qwen_revision
            or args.scicom
            or args.scicom_revision
            or args.nemo
            or args.postprocessing
            or dtype != "float32"
        ):
            raise ContractError("fixture inference uses synthetic float32 models")
        if not args.fixture and not all(
            (args.qwen, args.qwen_revision, args.scicom, args.scicom_revision, args.nemo)
        ):
            raise ContractError("provide pinned local Qwen, Scicom and NeMo checkpoints")
        runtime = Runtime(
            device,
            dtype,
            args.fixture,
            args.qwen,
            args.qwen_revision or "",
            args.scicom,
            args.scicom_revision or "",
            args.nemo,
            args.postprocessing,
        )
        episodes = {episode.episode_id: episode for episode in load_manifest(args.manifest)}

        def audio(episode_id: str) -> Path:
            root = args.audio_root.resolve()
            path = (root / episodes[episode_id].audio_path).resolve()
            if not path.is_relative_to(root):
                raise ContractError("audio path escapes the root")
            return path

        if args.command == "infer-episode":
            if args.episode_id not in episodes:
                raise ContractError(f"manifest has no episode {args.episode_id}")
            condition = Condition(
                "shared" if args.checkpoint or args.untrained_head else "modular",
                args.checkpoint,
                args.threshold,
                bool(args.checkpoint or args.untrained_head) and not args.fifo_only,
                args.untrained_head,
            )
            result = run_episode(
                episodes[args.episode_id],
                audio(args.episode_id),
                args.destination,
                runtime,
                condition,
            )
        else:
            matrix = json.loads(args.config.read_text(encoding="utf-8"))
            if not isinstance(matrix, dict) or not isinstance(matrix.get("variants"), dict):
                raise ContractError("matrix config requires a variants object")
            variants = matrix["variants"]
            if (
                set(variants) != {"block14", "block24", "weighted"}
                or matrix.get("selected") not in variants
            ):
                raise ContractError("provide all three variants and the dev-selected variant")
            conditions = []
            for name, item in sorted(variants.items()):
                if not isinstance(item, dict):
                    raise ContractError(f"invalid variant definition: {name}")
                conditions.append(
                    Condition(
                        name,
                        _condition_path(args.config, item["checkpoint"]),
                        float(item["threshold"]),
                        True,
                    )
                )
            selected = next(item for item in conditions if item.name == matrix["selected"])
            conditions.extend(
                (
                    Condition("selected-fifo", selected.checkpoint, selected.threshold, False),
                    Condition("modular", None, float(matrix["modular_threshold"]), False),
                )
            )
            ids = matrix.get("episode_ids")
            if (
                not isinstance(ids, list)
                or not ids
                or not all(isinstance(ep, str) and ep in episodes for ep in ids)
            ):
                raise ContractError("matrix episode_ids must be a nonempty list from the manifest")
            if len(ids) != len(set(ids)):
                raise ContractError("matrix episode_ids must be unique")
            test_ids = {ep.episode_id for ep in episodes.values() if ep.split == "test"}
            if not args.fixture and set(ids) & test_ids and (set(ids) != test_ids or len(ids) != 6):
                raise ContractError("a test matrix must cover all six locked test episodes")
            warmup = args.warmup
            if (not args.fixture and not warmup) or (
                warmup
                and (warmup not in episodes or warmup in ids or episodes[warmup].split == "test")
            ):
                raise ContractError("provide a non-test warm-up episode outside the matrix")
            result = run_matrix(
                [(episodes[id_], audio(id_)) for id_ in ids],
                conditions,
                args.destination,
                runtime,
                repeats=args.repeats,
                warmup=(episodes[warmup], audio(warmup)) if warmup else None,
                selected=selected.name,
                frozen_config=matrix,
            )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1
    return 0
