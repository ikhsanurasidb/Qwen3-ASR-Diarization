"""Speaker geometry of frame embeddings: probes and a speaker-contrastive adapter.

The Streaming Sortformer speaker cache keeps frames and lets attention compare them, so
it needs embeddings where frames of one speaker are close and different speakers are far
apart. `pair_auc` measures exactly that without labels at inference time; the
`SpeakerAdapter` with `supcon_loss` tries to make speaker identity the dominant geometry
of Qwen features using teacher labels.
"""

from __future__ import annotations

import random
import wave
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from qwen3_asr_diarization.contracts import EpisodeRecord, IntervalRecord
from qwen3_asr_diarization.grid import FRAME_SAMPLES, SAMPLE_RATE
from qwen3_asr_diarization.speaker_probe import SpeakerFrames, segment_runs, speaker_frames

NEST_CHUNK_S = 180  # NEST runs offline per chunk to bound memory


def nest_embeddings(model: Any, wav: Path, end: int, device: str) -> Tensor:
    """Sortformer encoder_proj output (its transformer input) on the 80 ms grid, [0, end)."""
    chunk = NEST_CHUNK_S * SAMPLE_RATE
    parts = []
    with wave.open(str(wav), "rb") as handle:
        for start in range(0, end, chunk):
            stop = min(end, start + chunk)
            handle.setpos(start)
            raw = handle.readframes(stop - start)
            audio = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
            audio = audio[None].to(device)
            length = torch.tensor([audio.shape[1]], device=device)
            with torch.inference_mode():
                signal, signal_length = model.process_signal(
                    audio_signal=audio, audio_signal_length=length
                )
                embeddings, _ = model.frontend_encoder(signal, signal_length)
            expected = (stop - start + FRAME_SAMPLES - 1) // FRAME_SAMPLES
            values = embeddings[0, :expected].float()
            if len(values) < expected:  # pad a short tail by repeating the last frame
                values = torch.cat([values, values[-1:].expand(expected - len(values), -1)])
            parts.append(values)
    return torch.cat(parts)


def stack_context(values: Tensor, context: int) -> Tensor:
    """Concatenate frames t-context..t+context (edges repeated)."""
    if not context:
        return values
    padded = torch.cat([values[:1].expand(context, -1), values, values[-1:].expand(context, -1)])
    return torch.cat([padded[i : i + len(values)] for i in range(2 * context + 1)], dim=1)


def ridge(x: Tensor, y: Tensor, alpha: float) -> Tensor:
    """Ridge weights with alpha relative to the mean Gram diagonal."""
    x = x.double()
    gram = x.T @ x
    gram.diagonal().add_(alpha * gram.diagonal().mean())
    return torch.linalg.solve(gram, x.T @ y.double()).float()


def r2(prediction: Tensor, target: Tensor, mean: Tensor) -> float:
    residual = (target - prediction).square().sum()
    total = (target - mean).square().sum()
    return float(1 - residual / total)


def _auc(positive: Tensor, negative: Tensor) -> float:
    if not len(positive) or not len(negative):
        return float("nan")
    scores = torch.cat([positive, negative])
    ranks = scores.argsort().argsort().double() + 1
    wins = ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2
    return float(wins / (len(positive) * len(negative)))


def pair_auc(
    values: Tensor,
    labelled: SpeakerFrames,
    *,
    segment: bool = True,
    max_items: int = 1500,
    seed: int = 0,
) -> float:
    """Same- vs different-speaker cosine AUC; 0.5 = chance.

    segment=True compares ~1 s single-speaker segment means, otherwise single frames.
    The episode mean is removed first so a shared offset does not dominate the cosine.
    """
    index = labelled.index.to(values.device)
    centred = values - values.mean(0)
    if segment:
        chunks = segment_runs(labelled.index, labelled.label)
        if len(chunks) > max_items:
            chunks = random.Random(seed).sample(chunks, max_items)
        if not chunks:
            return float("nan")
        means = torch.stack([centred[index[c.to(values.device)]].mean(0) for c in chunks])
        speakers = torch.stack([labelled.label[c[0]] for c in chunks]).to(values.device)
    else:
        picks = torch.tensor(
            random.Random(seed).sample(range(len(index)), min(max_items, len(index)))
        )
        means = centred[index[picks.to(values.device)]]
        speakers = labelled.label[picks].to(values.device)
    unit = nn.functional.normalize(means.float(), dim=1)
    similarity = unit @ unit.T
    upper = torch.triu(torch.ones_like(similarity, dtype=torch.bool), diagonal=1)
    same = (speakers[:, None] == speakers[None, :]) & upper
    different = (speakers[:, None] != speakers[None, :]) & upper
    return _auc(similarity[same], similarity[different])


def split_by_show(
    episodes: Sequence[EpisodeRecord],
    usable: Callable[[EpisodeRecord], bool],
    fit_count: int,
    test_count: int,
) -> tuple[list[EpisodeRecord], list[EpisodeRecord]]:
    """Fit episodes round-robin over the larger shows; test episodes from the smallest
    shows, which never appear in the fit set."""
    shows: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for episode in episodes:
        if usable(episode):
            shows[episode.show_id].append(episode)
    order = sorted(shows, key=lambda show: (-len(shows[show]), show))
    if len(order) <= test_count:
        raise ValueError("need more shows than test episodes")
    test = [shows[show][0] for show in order[-test_count:]] if test_count else []
    fit_shows = order[: len(order) - test_count]
    fit: list[EpisodeRecord] = []
    for round_index in range(max(len(shows[s]) for s in fit_shows)):
        for show in fit_shows:
            if len(fit) < fit_count and round_index < len(shows[show]):
                fit.append(shows[show][round_index])
    return fit, test


def load_episodes(
    episodes: Sequence[EpisodeRecord],
    intervals: dict[str, list[IntervalRecord]],
    *,
    audio_root: Path,
    qwen: Any,
    layers: Sequence[int],
    minutes: float,
    device: str,
    nest: Any = None,
    nest_for: set[str] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, dict[str, Any]]:
    """Raw Qwen layer grids, optional NEST embeddings and teacher speaker frames for the
    first `minutes` (whole 30 s blocks) of each episode."""
    from qwen3_asr_diarization.training import layer_grids

    limit = int(minutes * 60 * SAMPLE_RATE)
    data = {}
    for episode in episodes:
        wav = audio_root / episode.audio_path
        with wave.open(str(wav), "rb") as handle:
            end = min(limit, handle.getnframes())
        end -= end % (30 * SAMPLE_RATE)
        with torch.inference_mode():
            grids = layer_grids(qwen, wav, 0, end, tuple(layers), device)
            target = (
                nest_embeddings(nest, wav, end, device)
                if nest is not None and (nest_for is None or episode.episode_id in nest_for)
                else None
            )
        frames = min(len(grids[layers[0]]), len(target) if target is not None else 1 << 30)
        data[episode.episode_id] = {
            "layers": {k: v[:frames].float().clone() for k, v in grids.items()},
            "nest": None if target is None else target[:frames].clone(),
            "labels": speaker_frames(intervals[episode.episode_id], frames),
        }
        log(f"{episode.episode_id}: {frames} frames")
    return data


def standardise(
    data: dict[str, dict[str, Any]], fit_ids: Sequence[str], floor: float
) -> dict[int, tuple[Tensor, Tensor]]:
    """Per-layer channel mean/std from the fit episodes, applied to all as item["norm"]."""
    layers = next(iter(data.values()))["layers"].keys()
    stats = {}
    for layer in layers:
        values = torch.cat([data[e]["layers"][layer] for e in fit_ids])
        mean, std = values.mean(0), values.std(0)
        stats[layer] = (mean, torch.maximum(std, floor * std.median()))
    for item in data.values():
        item["norm"] = {k: (v - stats[k][0]) / stats[k][1] for k, v in item["layers"].items()}
    return stats


class SpeakerAdapter(nn.Module):
    """Qwen features -> 192-d frames where speaker identity should dominate.

    kind="linear": LayerNorm + Linear (the shape of the recipe v4 head adapter).
    kind="dwconv": linear, then a residual depthwise temporal conv over `kernel` frames of
                   the 192-d output with dropout: temporal smoothing for ~2 k extra
                   parameters, small enough not to memorise a few dozen speakers.
    kind="conv":   LayerNorm + Linear -> GELU -> residual temporal conv over `kernel`
                   frames (7 x 80 ms ~ 0.56 s, long enough to average over phonemes but
                   short next to a speaker turn) -> Linear. ~2-5 M parameters.
    """

    def __init__(
        self,
        inputs: int,
        *,
        kind: str = "conv",
        hidden: int = 512,
        kernel: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if kind not in {"linear", "dwconv", "conv"} or kernel % 2 == 0:
            raise ValueError("kind must be linear, dwconv or conv, with an odd kernel")
        self.kind = kind
        self.norm = nn.LayerNorm(inputs)
        if kind in {"linear", "dwconv"}:
            self.project = nn.Linear(inputs, 192)
        if kind == "dwconv":
            self.depthwise = nn.Conv1d(192, 192, kernel, padding=kernel // 2, groups=192)
            self.dropout = nn.Dropout(dropout)
        if kind == "conv":
            self.inner = nn.Linear(inputs, hidden)
            self.conv = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2)
            self.project = nn.Linear(hidden, 192)

    def forward(self, values: Tensor) -> Tensor:
        """(frames, inputs) -> (frames, 192)."""
        hidden = self.norm(values)
        if self.kind == "linear":
            return self.project(hidden)
        if self.kind == "dwconv":
            projected = self.project(hidden)
            smoothed = self.depthwise(self.dropout(projected).T.unsqueeze(0)).squeeze(0).T
            return projected + smoothed
        hidden = nn.functional.gelu(self.inner(hidden))
        temporal = self.conv(hidden.T.unsqueeze(0)).squeeze(0).T
        return self.project(hidden + nn.functional.gelu(temporal))


def supcon_loss(embeddings: Tensor, speakers: Tensor, temperature: float = 0.1) -> Tensor:
    """Supervised contrastive loss: frames of one speaker attract, others repel."""
    unit = nn.functional.normalize(embeddings - embeddings.mean(0), dim=1)
    logits = unit @ unit.T / temperature
    eye = torch.eye(len(unit), dtype=torch.bool, device=unit.device)
    logits = logits.masked_fill(eye, float("-inf"))
    positive = (speakers[:, None] == speakers[None, :]) & ~eye
    log_prob = logits.log_softmax(dim=1)
    counts = positive.sum(1)
    valid = counts > 0
    loss = -(log_prob.masked_fill(~positive, 0).sum(1)[valid] / counts[valid])
    return loss.mean()


def train_contrastive(
    adapter: SpeakerAdapter,
    episodes: Sequence[tuple[Tensor, SpeakerFrames]],
    *,
    steps: int,
    window_frames: int = 2250,
    sample_frames: int = 768,
    lr: float = 1e-3,
    seed: int = 0,
    evaluate: Callable[[int], dict[str, float]] | None = None,
    every: int = 250,
) -> list[dict[str, float]]:
    """Train on random windows of one episode at a time (speakers are episode-local)."""
    generator = random.Random(seed)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    for step in range(1, steps + 1):
        adapter.train()
        features, labelled = episodes[generator.randrange(len(episodes))]
        start = generator.randrange(max(1, len(features) - window_frames + 1))
        stop = start + window_frames
        inside = (labelled.index >= start) & (labelled.index < stop)
        positions = torch.nonzero(inside).squeeze(1)
        if len(positions) < 32 or len(labelled.label[positions].unique()) < 2:
            continue
        picks = positions[torch.randperm(len(positions))[:sample_frames]]
        output = adapter(features[start:stop])
        frames = (labelled.index[picks] - start).to(output.device)
        loss = supcon_loss(output[frames], labelled.label[picks].to(output.device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        optimizer.step()
        if evaluate is not None and (step % every == 0 or step == steps):
            adapter.eval()
            with torch.no_grad():
                history.append({"step": step, "loss": float(loss), **evaluate(step)})
    return history
