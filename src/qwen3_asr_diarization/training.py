"""Train a frozen-Qwen shared head with resumable optimizer updates."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from torch import Tensor, nn

from qwen3_asr_diarization.contracts import (
    ContractError,
    load_intervals,
    load_manifest,
    sha256_file,
    validate_episode_audio,
)
from qwen3_asr_diarization.feature_grid import qwen_intervals
from qwen3_asr_diarization.grid import SAMPLE_RATE, Frame, TrainingWindow, training_windows
from qwen3_asr_diarization.head_diagnostics import CollapseMonitor, capture_stages, spread
from qwen3_asr_diarization.head_diagnostics import summarize as summarize_stages
from qwen3_asr_diarization.model_adapters import AudioBlock, FeatureEncoder, Transcript, wav_blocks
from qwen3_asr_diarization.shared_head import SharedHead, StreamConfig, build_head, grid_average

VARIANTS = {
    "block08": (8,),
    "block14": (14,),
    "block24": (24,),
    "weighted": (8, 12, 16, 20, 24),
}
HEAD_RECIPE = "nemo-streaming-v3"
# Base learning rates; the schedule scales them. The pretrained head moves slowly so it is
# not rewritten while the new adapter is still learning to feed it.
LEARNING_RATES = {"adapter": 3e-4, "representation": 3e-4, "head": 5e-5}
NORM_FLOOR = 0.05  # std floor, as a share of the layer's median std


class Representation(nn.Module):
    mean: Tensor
    std: Tensor

    def __init__(self, variant: str) -> None:
        super().__init__()
        self.layers = VARIANTS[variant]
        self.weights = nn.Parameter(torch.zeros(len(self.layers))) if len(self.layers) > 1 else None
        # Per-layer, per-channel standardisation measured on train features. Raw Qwen states
        # carry large near-constant channels; without this the head's LayerNorms keep that
        # offset and squash the frame-to-frame variation that holds speaker identity.
        # Identity by default, which is also what checkpoints from older recipes used.
        self.register_buffer("mean", torch.zeros(len(self.layers), 1024))
        self.register_buffer("std", torch.ones(len(self.layers), 1024))

    def set_statistics(self, mean: Tensor, std: Tensor) -> None:
        if mean.shape != self.mean.shape or std.shape != self.std.shape:
            raise ContractError("feature statistics do not match the variant's layers")
        self.mean.copy_(mean)
        self.std.copy_(std)

    def forward(self, block: Transcript) -> Tensor:
        if block.features is None or not set(self.layers) <= set(block.features):
            raise ContractError("missing Qwen features for the selected variant")
        values = [
            (block.features[layer].detach().float() - self.mean[index]) / self.std[index]
            for index, layer in enumerate(self.layers)
        ]
        if self.weights is None:
            return values[0]
        return (torch.stack(values) * self.weights.softmax(dim=0)[:, None, None]).sum(dim=0)


class TrainableDiarizer(nn.Module):
    def __init__(self, variant: str, head: SharedHead) -> None:
        super().__init__()
        self.variant = variant
        self.head = head
        self.representation = Representation(variant).to(head.adapter.weight.device)

    def encode_block(self, block: AudioBlock, source: Transcript) -> tuple[Tensor, list[Frame]]:
        if source.valid_mel_frames is None or source.valid_positions is None:
            raise ContractError("Qwen adapter must provide valid mel frames and packed positions")
        return self.representation(source), qwen_intervals(
            block.offset_sample,
            len(block.samples),
            source.valid_mel_frames,
            source.valid_positions,
        )


class FixtureEncoder:
    """Deterministic fake activations from PCM, shaped like Qwen's packed rows."""

    revision = "synthetic-encoder-v1"

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def encode(self, block: AudioBlock, layers=()) -> Transcript:
        source = self.transcribe(block, layers)
        return replace(source, text="", raw_text="")

    def transcribe(self, block: AudioBlock, feature_layers=()) -> Transcript:
        mel = max(1, (len(block.samples) + 159) // 160)
        positions = (mel // 100) * 13 + ((mel % 100) + 7) // 8
        spans = qwen_intervals(block.offset_sample, len(block.samples), mel, positions)
        pcm = torch.tensor(block.samples, device=self.device, dtype=torch.float32)
        energy = torch.stack(
            [
                pcm[s.start_sample - block.offset_sample : s.end_sample - block.offset_sample]
                .abs()
                .mean()
                for s in spans
            ]
        )
        channels = torch.linspace(0.25, 1.25, 1024, device=self.device)
        features = {
            layer: energy[:, None] * channels[None, :] * (layer / 16) for layer in feature_layers
        }
        text = "iya betul" if bool(pcm.abs().any()) else ""
        return Transcript(
            text,
            text,
            features=features,
            valid_positions=positions,
            valid_mel_frames=mel,
            encoder_calls=1,
        )


def window_grid(
    model: TrainableDiarizer, encoder: FeatureEncoder, wav: Path, start: int, end: int
) -> Tensor:
    features = []
    spans = []
    for block in wav_blocks(wav, start=start, end=end):
        # Training only needs encoder activations; skip Qwen's autoregressive text decoder.
        with torch.no_grad():
            source = encoder.encode(block, model.representation.layers)
        mixed, positions = model.encode_block(block, source)
        features.append(mixed)
        spans.extend(positions)
    return grid_average(torch.cat(features), spans, start, end)[0]


def layer_grids(
    encoder: FeatureEncoder,
    wav: Path,
    start: int,
    end: int,
    layers: tuple[int, ...],
    device: str,
) -> dict[int, Tensor]:
    """Raw (unnormalised) Qwen layers averaged onto the 80 ms grid for [start, end)."""
    parts: dict[int, list[Tensor]] = {layer: [] for layer in layers}
    spans = []
    for block in wav_blocks(wav, start=start, end=end):
        with torch.no_grad():
            source = encoder.encode(block, layers)
        if source.features is None or source.valid_mel_frames is None:
            raise ContractError("encoder must return features and valid frame counts")
        if source.valid_positions is None:
            raise ContractError("encoder must return valid positions")
        spans.extend(
            qwen_intervals(
                block.offset_sample,
                len(block.samples),
                source.valid_mel_frames,
                source.valid_positions,
            )
        )
        for layer in layers:
            parts[layer].append(source.features[layer].to(device).float())
    return {
        layer: grid_average(torch.cat(values), spans, start, end)[0]
        for layer, values in parts.items()
    }


def feature_statistics(
    encoder: FeatureEncoder,
    audio_root: Path,
    windows: list[TrainingWindow],
    layers: tuple[int, ...],
    device: str,
) -> tuple[Tensor, Tensor]:
    """Per-layer channel mean and floored std over the given training windows."""
    total = torch.zeros(len(layers), 1024, dtype=torch.float64, device=device)
    squares = torch.zeros_like(total)
    frames = 0
    for window in windows:
        first = window.offset_sample
        grids = layer_grids(
            encoder,
            audio_root / window.audio_path,
            first,
            first + window.valid_samples,
            layers,
            device,
        )
        for index, layer in enumerate(layers):
            values = grids[layer].double()
            total[index] += values.sum(0)
            squares[index] += values.square().sum(0)
        frames += len(grids[layers[0]])
    if not frames:
        raise ContractError("no frames for feature statistics")
    mean = total / frames
    std = (squares / frames - mean.square()).clamp_min(0).sqrt()
    floor = NORM_FLOOR * std.median(dim=1, keepdim=True).values
    return mean.float(), torch.maximum(std, floor).clamp_min(1e-6).float()


def schedule(update: int, *, warmup: int, total: int, floor: float = 0.1) -> float:
    """Linear warmup, then cosine decay to `floor` of the base rate at `total` updates."""
    warm = min(1.0, update / max(1, warmup))
    progress = min(1.0, max(0, update - warmup) / max(1, total - warmup))
    return warm * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def masked_bce(logits: Tensor, labels: Tensor, mask: Tensor) -> tuple[Tensor, int]:
    if logits.shape != labels.shape or logits.shape[-1] != 4 or mask.shape != logits.shape[:-1]:
        raise ContractError("expected aligned logits/labels with four slots and a frame mask")
    denominator = int(mask.sum().item()) * 4
    return nn.functional.binary_cross_entropy_with_logits(
        logits[mask], labels[mask], reduction="sum"
    ), denominator


def _save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as file:
        staging = Path(file.name)
    try:
        with staging.open("wb") as file:
            torch.save(state, file)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def restore_head(
    path: Path, *, device: str, nemo: Path | None, fixture: bool
) -> tuple[TrainableDiarizer, dict[str, Any]]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema_version") != 1:
        raise ContractError("unsupported checkpoint schema")
    config = state["config"]
    if config["fixture"] != fixture or (
        not fixture and (nemo is None or sha256_file(nemo) != config["nemo_sha256"])
    ):
        raise ContractError("checkpoint mode or NeMo base differs from the requested runtime")
    head = build_head(
        StreamConfig(**config["stream"]), checkpoint=str(nemo) if nemo else None, device=device
    )
    model = TrainableDiarizer(config["variant"], head)
    weights = dict(state["model"])
    for name in ("mean", "std"):
        # Recipes before v3 had no input standardisation: keep their identity buffers.
        weights.setdefault(f"representation.{name}", getattr(model.representation, name))
    model.load_state_dict(weights)
    return model, state


def train(
    *,
    manifest: Path,
    intervals: Path,
    audio_root: Path,
    checkpoint: Path,
    encoder: FeatureEncoder,
    variant: str,
    device: str,
    dtype: str,
    nemo: Path | None,
    fixture: bool,
    updates: int,
    accumulation: int,
    seed: int,
    resume: bool,
    teacher_labels: bool = False,
    window_s: int = 180,
    stride_s: int = 90,
    report_update: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
    freeze_updates: int = 100,
    warmup_updates: int = 50,
    total_updates: int | None = None,
    clip_norm: float = 1.0,
    norm_windows: int = 32,
    collapse_stop: bool = True,
) -> list[dict[str, Any]]:
    """Train the adapter (and, after freeze_updates, the pretrained head) on Qwen features.

    The learning-rate schedule runs over total_updates (default: this run's updates), so a
    run split into several resumes keeps one schedule when every part passes the same total.
    """
    if min(updates, accumulation) <= 0:
        raise ContractError("updates and accumulation must be positive")
    total_updates = updates if total_updates is None else total_updates
    if min(freeze_updates, warmup_updates, norm_windows) < 0 or total_updates <= 0:
        raise ContractError("schedule settings must be non-negative and total_updates positive")
    if clip_norm <= 0:
        raise ContractError("clip_norm must be positive")
    if checkpoint.exists() and not resume:
        raise ContractError("checkpoint already exists; use --resume or choose a new file")
    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    episodes = [ep for ep in load_manifest(manifest) if ep.split == "train"]
    if teacher_labels:
        # Model slots are episode-local and cannot add audited person IDs to the locked manifest.
        episodes = [
            replace(ep, draft_speaker_slots=("SPK0", "SPK1", "SPK2", "SPK3")) for ep in episodes
        ]
    labels = load_intervals(intervals, episodes)
    windows: list[TrainingWindow] = []
    for episode in episodes:
        validate_episode_audio(episode, audio_root)
        episode_labels = [item for item in labels if item.episode_id == episode.episode_id]
        if not episode_labels:
            raise ContractError(f"missing annotations for {episode.episode_id}")
        windows.extend(
            training_windows(
                episode,
                episode_labels,
                window_samples=window_s * SAMPLE_RATE,
                stride_samples=stride_s * SAMPLE_RATE,
            )
        )
    if not windows:
        raise ContractError("no nonempty training windows")
    random.Random(seed).shuffle(windows)
    stream = StreamConfig(core=8, right=2, fifo=8, update=4, cache=8) if fixture else StreamConfig()
    config = {
        "variant": variant,
        "stream": asdict(stream),
        "fixture": fixture,
        "seed": seed,
        "accumulation": accumulation,
        "teacher_labels": teacher_labels,
        "window_s": window_s,
        "stride_s": stride_s,
        # v2: cache/FIFO embeddings keep gradients and NeMo reorders cached speakers.
        # v3: per-channel input standardisation, adapter-only warmup with the head frozen,
        # warmup + cosine learning rate, gradient clipping and a collapse alarm.
        "head_recipe": HEAD_RECIPE,
        "freeze_updates": freeze_updates,
        "warmup_updates": warmup_updates,
        "total_updates": total_updates,
        "clip_norm": clip_norm,
        "norm_windows": norm_windows,
        "encoder_revision": encoder.revision,
        "encoder_dtype": dtype,
        "manifest_sha256": sha256_file(manifest),
        "labels_sha256": sha256_file(intervals),
        "nemo_sha256": sha256_file(nemo) if nemo else None,
        "learning_rates": LEARNING_RATES,
        "torch_version": str(torch.__version__),
    }

    state = None
    if resume:
        model, state = restore_head(checkpoint, device=device, nemo=nemo, fixture=fixture)
        stored_config = {"teacher_labels": False, **state["config"]}
        if stored_config.get("head_recipe") != HEAD_RECIPE:
            raise ContractError(
                f"checkpoint uses recipe {stored_config.get('head_recipe')}; resume needs "
                f"{HEAD_RECIPE}. Start a new run instead."
            )
        if stored_config != config:
            changed = sorted(
                k
                for k in config.keys() | stored_config.keys()
                if config.get(k) != stored_config.get(k)
            )
            raise ContractError(
                "resume requires the same training configuration and input hashes; "
                f"different: {', '.join(changed)}"
            )
    else:
        head = build_head(stream, checkpoint=str(nemo) if nemo else None, device=device)
        model = TrainableDiarizer(variant, head)
        if norm_windows:
            started = time.monotonic()
            mean, std = feature_statistics(
                encoder, audio_root, windows[:norm_windows], model.representation.layers, device
            )
            model.representation.set_statistics(mean, std)
            print(
                f"feature statistics from {min(norm_windows, len(windows))} windows in "
                f"{time.monotonic() - started:.0f} s; channel std median "
                f"{float(std.median()):.3f}, max |mean| {float(mean.abs().max()):.1f}",
                flush=True,
            )
    head_parameters = [*model.head.transformer.parameters(), *model.head.classifier.parameters()]
    optimizer = torch.optim.AdamW(
        [
            {"name": "adapter", "params": model.head.adapter.parameters()},
            {"name": "head", "params": model.head.transformer.parameters()},
            {"name": "head", "params": model.head.classifier.parameters()},
            {"name": "representation", "params": model.representation.parameters()},
        ],
        lr=LEARNING_RATES["adapter"],
    )
    model.train()
    cursor = 0
    start_update = 0
    if state:
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if device.startswith("cuda") and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        cursor, start_update = state["cursor"], state["update"]
    monitor = CollapseMonitor(after=freeze_updates)
    reports = []
    for update in range(start_update + 1, start_update + updates + 1):
        if stop_requested is not None and stop_requested():
            break
        # Adapter-only warmup: the pretrained transformer and classifier stay fixed until
        # the new adapter produces inputs they can use (gradients still flow through them).
        frozen = update <= freeze_updates
        for parameter in head_parameters:
            parameter.requires_grad_(not frozen)
        factor = schedule(update, warmup=warmup_updates, total=total_updates)
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATES[group["name"]] * factor
        optimizer.zero_grad(set_to_none=True)
        denominator = 0
        loss_sum = 0.0
        diagnostics: dict[str, Any] = {}
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        for step in range(accumulation):
            window = windows[cursor % len(windows)]
            cursor += 1
            first = window.offset_sample
            features = window_grid(
                model, encoder, audio_root / window.audio_path, first, first + window.valid_samples
            )
            target = torch.tensor(
                window.targets[: len(features)], dtype=torch.float32, device=device
            )
            mask = torch.tensor(window.mask[: len(features)], dtype=torch.bool, device=device)
            if step == accumulation - 1:
                # Measure the last window of each update at every head stage.
                with capture_stages(model.head) as capture:
                    logits = model.head(features)
                diagnostics = summarize_stages(capture, logits.sigmoid(), target, mask)
                diagnostics["input"] = spread(features)
            else:
                logits = model.head(features)
            loss, valid = masked_bce(logits, target, mask)
            if valid:
                loss.backward()
                denominator += valid
                loss_sum += float(loss.detach().item())
        if not denominator:
            raise ContractError("training update has no valid targets")
        parameters = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        if not all(
            bool(torch.isfinite(parameter.grad).all())
            for parameter in parameters.values()
            if parameter.grad is not None
        ):
            raise ContractError("training produced nonfinite gradients")
        for parameter in parameters.values():
            if parameter.grad is not None:
                parameter.grad.div_(denominator)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(list(parameters.values()), clip_norm))
        optimizer.step()
        stop_reason, warning = monitor.update(update, diagnostics)
        reports.append(
            {
                "update": update,
                "loss": loss_sum / denominator,
                "valid_targets": denominator,
                "gradient_groups": sorted({".".join(name.split(".")[:2]) for name in parameters}),
                "peak_vram_bytes": torch.cuda.max_memory_allocated(device)
                if device.startswith("cuda")
                else None,
                "variant": variant,
                "mixture_weights": model.representation.weights.detach().softmax(0).cpu().tolist()
                if model.representation.weights is not None
                else None,
                "head_frozen": frozen,
                "lr_factor": factor,
                "grad_norm": grad_norm,
                "diagnostics": diagnostics,
                "warning": warning,
                "alarm": stop_reason if collapse_stop else None,
            }
        )
        _save_checkpoint(
            checkpoint,
            {
                "schema_version": 1,
                "config": config,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "update": update,
                "cursor": cursor,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
            },
        )
        if report_update is not None:
            report_update(reports[-1])
        if stop_reason and collapse_stop:
            raise ContractError(
                f"{stop_reason}. Checkpoint update {update} disimpan untuk diagnosis "
                "(scripts/diagnose_head.py)."
            )
        if stop_requested is not None and stop_requested():
            break
    return reports
