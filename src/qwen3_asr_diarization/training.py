"""Train a frozen-Qwen shared head with resumable optimizer updates."""

from __future__ import annotations

import random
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
from qwen3_asr_diarization.model_adapters import AudioBlock, FeatureEncoder, Transcript, wav_blocks
from qwen3_asr_diarization.shared_head import SharedHead, StreamConfig, build_head, grid_average

VARIANTS = {"block14": (14,), "block24": (24,), "weighted": (8, 12, 16, 20, 24)}


class Representation(nn.Module):
    def __init__(self, variant: str) -> None:
        super().__init__()
        self.layers = VARIANTS[variant]
        self.weights = nn.Parameter(torch.zeros(len(self.layers))) if len(self.layers) > 1 else None

    def forward(self, block: Transcript) -> Tensor:
        if block.features is None or set(block.features) != set(self.layers):
            raise ContractError("missing Qwen features for the selected variant")
        values = [block.features[layer].detach().float() for layer in self.layers]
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
    model.load_state_dict(state["model"])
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
) -> list[dict[str, Any]]:
    if min(updates, accumulation) <= 0:
        raise ContractError("updates and accumulation must be positive")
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
        # Cache/FIFO embeddings keep gradients and NeMo reorders cached speakers in training.
        "head_recipe": "nemo-streaming-v2",
        "encoder_revision": encoder.revision,
        "encoder_dtype": dtype,
        "manifest_sha256": sha256_file(manifest),
        "labels_sha256": sha256_file(intervals),
        "nemo_sha256": sha256_file(nemo) if nemo else None,
        "learning_rates": {"adapter": 0.0003, "head": 0.0001},
        "torch_version": str(torch.__version__),
    }

    state = None
    if resume:
        model, state = restore_head(checkpoint, device=device, nemo=nemo, fixture=fixture)
        stored_config = {"teacher_labels": False, **state["config"]}
        if stored_config != config:
            raise ContractError("resume requires the same training configuration and input hashes")
    else:
        head = build_head(stream, checkpoint=str(nemo) if nemo else None, device=device)
        model = TrainableDiarizer(variant, head)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head.adapter.parameters(), "lr": 0.0003},
            {"params": model.head.transformer.parameters(), "lr": 0.0001},
            {"params": model.head.classifier.parameters(), "lr": 0.0001},
            {"params": model.representation.parameters(), "lr": 0.0001},
        ]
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
    reports = []
    for update in range(start_update + 1, start_update + updates + 1):
        if stop_requested is not None and stop_requested():
            break
        optimizer.zero_grad(set_to_none=True)
        denominator = 0
        loss_sum = 0.0
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(accumulation):
            window = windows[cursor % len(windows)]
            cursor += 1
            first = window.offset_sample
            features = window_grid(
                model, encoder, audio_root / window.audio_path, first, first + window.valid_samples
            )
            logits = model.head(features)
            target = torch.tensor(
                window.targets[: len(features)], dtype=torch.float32, device=device
            )
            mask = torch.tensor(window.mask[: len(features)], dtype=torch.bool, device=device)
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
        optimizer.step()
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
        if stop_requested is not None and stop_requested():
            break
    return reports
