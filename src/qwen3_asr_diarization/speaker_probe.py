"""Linear speaker probe: how much speaker identity each feature set carries.

For one episode with two dominant speakers, frames where exactly one of them talks are
labelled A or B. A class-balanced logistic regression is fitted on the first part of the
episode and scored on the last part (with a gap, so neighbouring frames never leak). The
score is balanced accuracy: 0.5 is chance, 1.0 is perfect. Speaker identities are
episode-local, so every episode gets its own probe and the results are averaged.

This measures *linearly* accessible identity, which is what the shared head's single
Linear adapter can reach. It is a diagnostic, not part of training.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from qwen3_asr_diarization.contracts import IntervalRecord
from qwen3_asr_diarization.grid import FRAME_SAMPLES, SAMPLE_RATE

FRAME_S = FRAME_SAMPLES / SAMPLE_RATE  # 0.08 s
SEGMENT_FRAMES = 12  # ~1 s: closer to the time scale diarization decides on


@dataclass(frozen=True)
class SpeakerFrames:
    """Frame indices on the 80 ms grid where exactly one of the two speakers talks."""

    speakers: tuple[str, str]
    index: Tensor  # (n,) long
    label: Tensor  # (n,) long, 0 = speakers[0], 1 = speakers[1]


def speaker_frames(
    intervals: Iterable[IntervalRecord], frames: int, *, min_seconds: float = 60.0
) -> SpeakerFrames | None:
    """Label frames by the speaker active at the frame centre; drop overlap and silence."""
    active: dict[str, Tensor] = {}
    for item in intervals:
        if item.kind != "speech" or item.speaker_id is None:
            continue
        # Frame k is labelled when its centre (k + 0.5) * FRAME_S lies in [start, end).
        first = max(0, math.ceil(round(item.start_s / FRAME_S - 0.5, 6)))
        last = min(frames, math.ceil(round(item.end_s / FRAME_S - 0.5, 6)))
        if last > first:
            row = active.setdefault(item.speaker_id, torch.zeros(frames, dtype=torch.bool))
            row[first:last] = True
    if len(active) < 2:
        return None
    talking = torch.stack(list(active.values())).sum(0)
    totals = sorted(
        ((int((row & (talking == 1)).sum()), name) for name, row in active.items()),
        reverse=True,
    )
    (count_a, a), (count_b, b) = totals[:2]
    if min(count_a, count_b) * FRAME_S < min_seconds:
        return None
    a_only, b_only = active[a] & (talking == 1), active[b] & (talking == 1)
    index = torch.nonzero(a_only | b_only).squeeze(1)
    return SpeakerFrames((a, b), index, b_only[index].long())


def split_by_time(
    frames: SpeakerFrames, *, train_fraction: float = 0.6, gap_frames: int = 125
) -> tuple[Tensor, Tensor] | None:
    """Positions (into frames.index) for train (early) and test (late), with a 10 s gap."""
    if len(frames.index) == 0:
        return None
    cut = int(frames.index.max().item() * train_fraction)
    train = torch.nonzero(frames.index < cut).squeeze(1)
    test = torch.nonzero(frames.index >= cut + gap_frames).squeeze(1)
    for part in (train, test):
        counts = torch.bincount(frames.label[part], minlength=2)
        if int(counts.min()) < 100:
            return None
    return train, test


def balanced_accuracy(predicted: Tensor, label: Tensor) -> float:
    recalls = [
        float((predicted[label == k] == k).float().mean()) for k in (0, 1) if (label == k).any()
    ]
    return sum(recalls) / len(recalls)


def segment_runs(index: Tensor, label: Tensor, size: int = SEGMENT_FRAMES) -> list[Tensor]:
    """Group positions into ~1 s chunks of consecutive frames with the same label."""
    chunks: list[Tensor] = []
    start = 0
    for position in range(1, len(index) + 1):
        broken = (
            position == len(index)
            or index[position] != index[position - 1] + 1
            or label[position] != label[position - 1]
        )
        if broken:
            run = torch.arange(start, position)
            chunks.extend(run[i : i + size] for i in range(0, len(run) - size + 1, size))
            start = position
    return chunks


def fit_probe(
    features: Tensor,
    label: Tensor,
    *,
    steps: int = 300,
    lr: float = 0.01,
    weight_decay: float = 1e-3,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Class-balanced logistic regression on standardised features."""
    mean = features.mean(0)
    std = features.std(0).clamp_min(1e-5)
    x = (features - mean) / std
    y = label.float()
    positive = y.mean().clamp(1e-3, 1 - 1e-3)
    weights = torch.where(y > 0, 0.5 / positive, 0.5 / (1 - positive))
    weight = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    bias = torch.zeros((), device=x.device, requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            x @ weight + bias, y, weight=weights
        )
        loss.backward()
        optimizer.step()
    return mean, std, weight.detach(), bias.detach()


def probe(
    features: Tensor, frames: SpeakerFrames, split: tuple[Tensor, Tensor]
) -> dict[str, float]:
    """Frame-level and ~1 s segment-level balanced accuracy of one feature set."""
    train, test = split
    selected = features[frames.index.to(features.device)].float()
    labels = frames.label.to(features.device)
    with torch.enable_grad():
        mean, std, weight, bias = fit_probe(selected[train], labels[train])
    logits = ((selected[test] - mean) / std) @ weight + bias
    test_labels = labels[test]
    result = {
        "frame": balanced_accuracy((logits > 0).long(), test_labels),
        "train_frame": balanced_accuracy(
            ((((selected[train] - mean) / std) @ weight + bias) > 0).long(), labels[train]
        ),
    }
    chunks = segment_runs(frames.index[test.cpu()], frames.label[test.cpu()])
    if chunks:
        pooled = torch.stack([logits[chunk.to(logits.device)].mean() for chunk in chunks])
        chunk_labels = torch.stack([test_labels[chunk[0].to(logits.device)] for chunk in chunks])
        result["segment_1s"] = balanced_accuracy((pooled > 0).long(), chunk_labels)
    return result


def summarize(per_episode: Sequence[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Mean and worst episode per feature set and metric."""
    summary: dict[str, dict[str, float]] = {}
    for name in per_episode[0] if per_episode else ():
        for metric in ("frame", "segment_1s", "train_frame"):
            values = [item[name][metric] for item in per_episode if metric in item[name]]
            if values:
                summary.setdefault(name, {})[f"{metric}_mean"] = sum(values) / len(values)
                summary[name][f"{metric}_min"] = min(values)
    return summary
