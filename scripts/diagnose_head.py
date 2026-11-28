"""Show where frame-to-frame variation dies inside a shared head (GPU, ~1 minute).

Runs one window of an episode through a trained checkpoint (or an untrained head) and
prints, per stage, the variation between frames and how much of each frame is a constant
offset. For comparison it runs the original Streaming Sortformer on the same audio: that
is the input distribution its transformer was trained on.

    .venv-gpu/bin/python scripts/diagnose_head.py --checkpoint runs/training-EP113-xxxx/head.pt \\
        --episode EP113
    .venv-gpu/bin/python scripts/diagnose_head.py --untrained block24 --episode EP113

A healthy head keeps temporal_std well above zero at every stage and the probability std
of SPK0/SPK1 clearly above 0.05. offset_share close to 1.0 means frames are nearly the same
vector at that stage.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_asr_diarization.contracts import parse_episode_record
from qwen3_asr_diarization.grid import FRAME_SAMPLES, SAMPLE_RATE
from qwen3_asr_diarization.head_diagnostics import capture_stages, spread, summarize
from qwen3_asr_diarization.model_runtime import load_qwen
from qwen3_asr_diarization.shared_head import StreamConfig, build_head
from qwen3_asr_diarization.teacher_smoke import INFERENCE_SPLITS, QWEN_REVISION, TeacherSmoke
from qwen3_asr_diarization.training import (
    VARIANTS,
    TrainableDiarizer,
    layer_grids,
    restore_head,
    window_grid,
)


def table(title: str, rows: dict[str, dict[str, float]]) -> None:
    print(f"\n{title}")
    print(f"  {'stage':<28}{'temporal_std':>14}{'rms':>10}{'offset_share':>14}")
    for name, values in rows.items():
        print(
            f"  {name:<28}{values['temporal_std']:>14.4f}{values['rms']:>10.3f}"
            f"{values['offset_share']:>14.3f}"
        )


def native_reference(nemo: Path, wav: Path, start: int, end: int, device: str) -> dict:
    """Original Sortformer: NEST encoder -> encoder_proj -> transformer -> sigmoids."""
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.restore_from(restore_path=str(nemo), map_location=device)
    model.eval()
    with wave.open(str(wav), "rb") as handle:
        handle.setpos(start)
        raw = handle.readframes(end - start)
    audio = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
    audio = audio[None].to(device)
    length = torch.tensor([audio.shape[1]], device=device)
    rows: dict[str, dict[str, float]] = {}
    hooks = []
    layers = model.transformer_encoder.layers
    outputs: dict[str, torch.Tensor] = {}
    for index in (0, len(layers) // 2, len(layers) - 1):

        def hook(_m, _i, output, index=index):
            outputs[f"transformer.{index:02d}"] = output[0] if isinstance(output, tuple) else output

        hooks.append(layers[index].register_forward_hook(hook))
    try:
        with torch.inference_mode():
            signal, signal_length = model.process_signal(
                audio_signal=audio, audio_signal_length=length
            )
            embeddings, embedding_length = model.frontend_encoder(signal, signal_length)
            probabilities = model.forward_infer(embeddings, embedding_length)
    finally:
        for handle in hooks:
            handle.remove()
    rows["encoder_proj (transformer input)"] = spread(embeddings[0])
    for name, value in outputs.items():
        rows[name] = spread(value[0])
    probs = probabilities[0].float()
    return {
        "stages": rows,
        "prob_std": [float(v) for v in probs.std(0)],
        "pred_active": [float(v) for v in (probs > 0.5).float().mean(0)],
    }


class Tee:
    """Write to the terminal and a file at the same time."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--untrained", choices=sorted(VARIANTS))
    parser.add_argument("--episode", required=True)
    parser.add_argument("--start-s", type=int, default=0, help="Multiple of 30 s.")
    parser.add_argument("--seconds", type=int, default=180, help="Multiple of 30 s.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--no-native", action="store_true", help="Skip the Sortformer reference.")
    parser.add_argument(
        "--out",
        type=Path,
        help="JSON report path (default: runs/diagnostics/diagnose-<episode>-<source>-<time>.json); "
        "the printed tables are saved next to it as .txt.",
    )
    args = parser.parse_args()
    if args.out is None:
        source = args.checkpoint.parent.name if args.checkpoint else f"untrained-{args.untrained}"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        args.out = args.runs / "diagnostics" / f"diagnose-{args.episode}-{source}-{stamp}.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Everything printed below is also kept in the .txt next to the JSON report.
    log = args.out.with_suffix(".txt").open("w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log)
    if args.start_s % 30 or args.seconds % 30 or args.seconds <= 0:
        raise SystemExit("--start-s and --seconds must be multiples of 30")

    data = args.data_root.resolve()
    teacher = TeacherSmoke(data, args.runs.resolve())
    item = teacher.episodes(INFERENCE_SPLITS).get(args.episode)
    if item is None:
        raise SystemExit(f"{args.episode}: no ingested inventory episode with a WAV")
    episode = parse_episode_record(item["record"], 1)
    wav = teacher.audio / episode.audio_path
    with wave.open(str(wav), "rb") as handle:
        total = handle.getnframes()
    start = args.start_s * SAMPLE_RATE
    end = min(total, start + args.seconds * SAMPLE_RATE)
    if start >= end:
        raise SystemExit("start is past the end of the audio")

    nemo = teacher.nemo
    if args.checkpoint:
        model, state = restore_head(args.checkpoint, device=args.device, nemo=nemo, fixture=False)
        label = f"checkpoint {args.checkpoint} (recipe {state['config'].get('head_recipe')})"
    else:
        model = TrainableDiarizer(
            args.untrained, build_head(StreamConfig(), checkpoint=str(nemo), device=args.device)
        )
        label = f"untrained {args.untrained} (random adapter, pretrained head)"
    model.eval()
    encoder = load_qwen(teacher.qwen, QWEN_REVISION, args.device, args.dtype)
    layers = model.representation.layers
    print(
        f"{label}\n{args.episode} [{start / SAMPLE_RATE:.0f}s, {end / SAMPLE_RATE:.0f}s) "
        f"variant {model.variant} layers {layers}"
    )

    with torch.inference_mode():
        raw = layer_grids(encoder, wav, start, end, layers, args.device)
        grid = window_grid(model, encoder, wav, start, end)
        with capture_stages(model.head) as capture:
            probabilities = model.head(grid).sigmoid()
    frames = (end - start + FRAME_SAMPLES - 1) // FRAME_SAMPLES
    report = summarize(capture, probabilities, every_layer=True)
    rows = {f"qwen layer {layer} (raw)": spread(raw[layer]) for layer in layers}
    rows["head input (normalised mix)"] = spread(grid)
    rows.update({name: report[name] for name in report if isinstance(report[name], dict)})
    table(f"Shared head · {frames} frames", rows)
    print(
        f"\n  classifier: input ReLU alive {report['relu_in_alive']:.0%}, "
        f"hidden ReLU alive {report['hidden_alive']:.0%}"
    )
    for slot in range(4):
        print(
            f"  SPK{slot}: prob std {report['prob_std'][slot]:.4f}  mean "
            f"{report['prob_mean'][slot]:.3f}  active {report['pred_active'][slot]:.1%}"
        )

    result = {
        "label": label,
        "episode": args.episode,
        "start": start,
        "end": end,
        "shared_head": {
            "stages": rows,
            **{k: v for k, v in report.items() if not isinstance(v, dict)},
        },
    }
    if not args.no_native:
        native = native_reference(nemo, wav, start, end, args.device)
        table(
            "Original Streaming Sortformer (reference, offline on the same audio)", native["stages"]
        )
        print(
            "  "
            + "  ".join(
                f"SPK{k}: std {native['prob_std'][k]:.3f} active {native['pred_active'][k]:.0%}"
                for k in range(4)
            )
        )
        result["native"] = native
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nreport: {args.out}\ntables: {args.out.with_suffix('.txt')}")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
