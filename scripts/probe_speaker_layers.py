"""Measure which Qwen encoder layer carries speaker identity (linear probe, GPU).

Uses finished teacher drafts of train episodes as labels. For each chosen episode the
first --minutes of audio are encoded once, every layer is averaged onto the 80 ms grid,
and a linear speaker classifier is trained per layer (see speaker_probe.py). A log-mel
baseline and the concatenation of all layers are probed too.

    .venv-gpu/bin/python scripts/probe_speaker_layers.py --episodes 6 --minutes 12

Read the "1 s" column: >= 0.90 means that layer separates the two speakers well;
0.60-0.75 means a single Linear adapter cannot recover who is talking from it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_asr_diarization.feature_grid import qwen_intervals
from qwen3_asr_diarization.grid import FRAME_SAMPLES, SAMPLE_RATE
from qwen3_asr_diarization.model_adapters import FEATURE_LAYERS, wav_blocks
from qwen3_asr_diarization.model_runtime import load_qwen
from qwen3_asr_diarization.shared_head import grid_average
from qwen3_asr_diarization.speaker_probe import (
    probe,
    speaker_frames,
    split_by_time,
    summarize,
)
from qwen3_asr_diarization.teacher_smoke import QWEN_REVISION, TeacherSmoke


def mel_filterbank(bins: int, mels: int, device: str) -> torch.Tensor:
    """Triangular HTK mel filters, (bins, mels), for a 16 kHz signal."""

    def hz_to_mel(hz):
        return 2595 * torch.log10(1 + hz / 700)

    edges = torch.linspace(0, float(hz_to_mel(torch.tensor(SAMPLE_RATE / 2))), mels + 2)
    hz = 700 * (10 ** (edges / 2595) - 1)
    freqs = torch.linspace(0, SAMPLE_RATE / 2, bins)
    low, centre, high = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    up = (freqs - low) / (centre - low)
    down = (high - freqs) / (high - centre)
    return torch.clamp(torch.minimum(up, down), min=0).T.to(device)


def log_mel(wav: Path, end: int, frames: int, device: str) -> torch.Tensor:
    """80-band log-mel (25 ms window, 10 ms hop) averaged onto the 80 ms grid."""
    samples = torch.cat([torch.tensor(b.samples) for b in wav_blocks(wav, end=end)]).float()
    window = torch.hann_window(400, device=device)
    spectrum = (
        torch.stft(samples.to(device), 400, hop_length=160, window=window, return_complex=True)
        .abs()
        .square()
    )
    mel = (spectrum.T @ mel_filterbank(spectrum.shape[0], 80, device) + 1e-6).log()
    hops = FRAME_SAMPLES // 160
    mel = mel[: frames * hops]
    mel = torch.nn.functional.pad(mel, (0, 0, 0, frames * hops - len(mel)))
    return mel.reshape(frames, hops, -1).mean(1)


def encode_layers(qwen, wav: Path, end: int, layers, device: str) -> dict[int, torch.Tensor]:
    grids: dict[int, list[torch.Tensor]] = defaultdict(list)
    for block in wav_blocks(wav, end=end):
        with torch.no_grad():
            source = qwen.encode(block, layers)
        spans = qwen_intervals(
            block.offset_sample, len(block.samples), source.valid_mel_frames, source.valid_positions
        )
        stop = block.offset_sample + len(block.samples)
        for layer in layers:
            grid = grid_average(source.features[layer].to(device), spans, block.offset_sample, stop)
            grids[layer].append(grid[0].float())
    return {layer: torch.cat(parts) for layer, parts in grids.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--minutes", type=float, default=12.0)
    parser.add_argument("--layers", type=int, nargs="+", default=list(FEATURE_LAYERS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--out", type=Path, default=Path("runs/probe-speaker-layers.json"))
    args = parser.parse_args()

    teacher = TeacherSmoke(args.data_root.resolve(), args.runs.resolve())
    episodes, intervals, _ = teacher.teacher_label_corpus()
    by_episode = defaultdict(list)
    for item in intervals:
        by_episode[item.episode_id].append(item)
    end = int(args.minutes * 60 * SAMPLE_RATE)
    frames_limit = end // FRAME_SAMPLES

    # Prefer one episode per show so the average is not dominated by one studio.
    candidates, shows = [], set()
    for prefer_new_show in (True, False):
        for episode in episodes:
            if len(candidates) >= args.episodes or episode in candidates:
                continue
            if prefer_new_show and episode.show_id in shows:
                continue
            labelled = speaker_frames(by_episode[episode.episode_id], frames_limit)
            if labelled is None or split_by_time(labelled) is None:
                continue
            candidates.append(episode)
            shows.add(episode.show_id)
    if not candidates:
        raise SystemExit("no teacher-labelled train episode has two speakers with enough speech")
    print(f"probing {len(candidates)} episodes, first {args.minutes:g} min each", flush=True)

    qwen = load_qwen(args.data_root / "models" / "qwen", QWEN_REVISION, args.device, args.dtype)
    results, details = [], []
    for episode in candidates:
        started = time.perf_counter()
        wav = teacher.audio / episode.audio_path
        with wave.open(str(wav), "rb") as handle:
            stop = min(end, handle.getnframes())
        layers = encode_layers(qwen, wav, stop, args.layers, args.device)
        frames = min(len(next(iter(layers.values()))), frames_limit)
        labelled = speaker_frames(by_episode[episode.episode_id], frames)
        split = split_by_time(labelled) if labelled else None
        if labelled is None or split is None:
            print(f"{episode.episode_id}: skipped (not enough single-speaker frames)")
            continue
        feature_sets = {f"layer{layer:02d}": grid[:frames] for layer, grid in layers.items()}
        feature_sets["all_layers_concat"] = torch.cat(list(feature_sets.values()), dim=1)
        feature_sets["log_mel_baseline"] = log_mel(wav, stop, frames, args.device)
        scores = {name: probe(values, labelled, split) for name, values in feature_sets.items()}
        results.append(scores)
        counts = torch.bincount(labelled.label, minlength=2).tolist()
        details.append(
            {
                "episode_id": episode.episode_id,
                "show_id": episode.show_id,
                "speakers": labelled.speakers,
                "single_speaker_frames": counts,
                "scores": scores,
            }
        )
        line = "  ".join(f"{k.removeprefix('layer')}={v['frame']:.2f}" for k, v in scores.items())
        print(f"{episode.episode_id} ({time.perf_counter() - started:.0f} s): {line}", flush=True)
        del layers, feature_sets
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    summary = summarize(results)
    print(f"\n{'feature set':<20}{'frame (mean/min)':>20}{'1 s (mean/min)':>20}{'train fit':>11}")
    for name, values in summary.items():
        print(
            f"{name:<20}"
            f"{values['frame_mean']:>13.3f} / {values['frame_min']:.2f}"
            f"{values.get('segment_1s_mean', float('nan')):>13.3f} / "
            f"{values.get('segment_1s_min', float('nan')):.2f}"
            f"{values['train_frame_mean']:>11.3f}"
        )
    print("\n0.50 = chance. 1 s >= 0.90: usable layer. 0.60-0.75: identity mostly lost.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "args": {k: str(v) for k, v in vars(args).items()},
                "qwen_revision": QWEN_REVISION,
                "summary": summary,
                "episodes": details,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
