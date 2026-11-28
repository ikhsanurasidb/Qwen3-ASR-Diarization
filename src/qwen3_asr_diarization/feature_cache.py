"""Encoder-only Qwen features on the 80 ms grid, stored once per episode and layer.

Each 30 s block is 375 grid frames, so a block's grid rows never share a frame with the
next block. Concatenating per-block grids therefore gives exactly the rows that the
per-window grid in training produced, and because the layer mix and the grid average are
both linear, mixing after loading the cache equals mixing before it.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy
import torch

from qwen3_asr_diarization.contracts import ContractError, EpisodeRecord, validate_episode_audio
from qwen3_asr_diarization.feature_grid import qwen_intervals
from qwen3_asr_diarization.grid import FRAME_SAMPLES
from qwen3_asr_diarization.model_adapters import (
    FEATURE_LAYERS,
    MAX_BLOCK_SAMPLES,
    FeatureEncoder,
    wav_blocks,
)
from qwen3_asr_diarization.shared_head import grid_average

CACHE_SCHEMA = 1
CACHE_DTYPE = "float16"
# Bump when qwen_intervals, contributions or grid_average change their output.
TIME_MAP_VERSION = "qwen1.7b-packed-v1;grid80ms-overlap-mean-v1"
FLOAT16_MAX = 65504.0
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def expected_metadata(
    episode: EpisodeRecord,
    sample_count: int,
    layers: Sequence[int],
    encoder_revision: str,
    encoder_dtype: str,
) -> dict[str, Any]:
    """Everything that decides the cached values (A15: audio, segmentation, dtype, revision)."""
    return {
        "schema_version": CACHE_SCHEMA,
        "episode_id": episode.episode_id,
        "audio_sha256": episode.audio_sha256,
        "sample_count": sample_count,
        "frames": (sample_count + FRAME_SAMPLES - 1) // FRAME_SAMPLES,
        "block_samples": MAX_BLOCK_SAMPLES,
        "frame_samples": FRAME_SAMPLES,
        "layers": sorted(layers),
        "dtype": CACHE_DTYPE,
        "encoder_revision": encoder_revision,
        "encoder_dtype": encoder_dtype,
        "time_map_version": TIME_MAP_VERSION,
    }


def episode_dir(root: Path, episode_id: str) -> Path:
    if not _SAFE_ID.fullmatch(episode_id):
        raise ContractError(f"episode id cannot be used as a cache directory: {episode_id!r}")
    return root / episode_id


def _read_metadata(directory: Path) -> dict[str, Any] | None:
    try:
        return json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _matches(stored: dict[str, Any] | None, expected: dict[str, Any]) -> bool:
    return stored is not None and all(stored.get(key) == value for key, value in expected.items())


def _layer_path(directory: Path, layer: int) -> Path:
    return directory / f"layer{layer:02d}.npy"


def build_episode_cache(
    encoder: FeatureEncoder,
    episode: EpisodeRecord,
    *,
    audio_root: Path,
    cache_root: Path,
    layers: Sequence[int] = FEATURE_LAYERS,
    encoder_dtype: str,
    device: str = "cpu",
    progress: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Write one episode's cache; return (metadata, built). Reuse a cache that already matches."""
    if not layers or len(set(layers)) != len(layers) or any(not 1 <= x <= 24 for x in layers):
        raise ContractError("cache layers must be unique Qwen audio blocks between 1 and 24")
    sample_count, _ = validate_episode_audio(episode, audio_root)
    expected = expected_metadata(episode, sample_count, layers, encoder.revision, encoder_dtype)
    directory = episode_dir(cache_root, episode.episode_id)
    if _matches(_read_metadata(directory), expected) and all(
        _layer_path(directory, layer).is_file() for layer in layers
    ):
        return _read_metadata(directory) or expected, False

    frames = expected["frames"]
    cache_root.mkdir(parents=True, exist_ok=True)
    staging = cache_root / f".staging-{episode.episode_id}-{uuid4().hex[:8]}"
    staging.mkdir()
    try:
        arrays = {
            layer: numpy.lib.format.open_memmap(
                _layer_path(staging, layer), mode="w+", dtype=numpy.float16, shape=(frames, 1024)
            )
            for layer in layers
        }
        stats = {layer: [0.0, 0.0, 0.0] for layer in layers}  # sum, sum of squares, max |x|
        covered = 0
        blocks = (sample_count + MAX_BLOCK_SAMPLES - 1) // MAX_BLOCK_SAMPLES
        for index, block in enumerate(wav_blocks(audio_root / episode.audio_path)):
            if block.offset_sample != covered * FRAME_SAMPLES:
                raise ContractError("feature cache blocks must start on the 80 ms grid")
            with torch.no_grad():
                source = encoder.encode(block, layers)
                if (
                    source.features is None
                    or source.valid_mel_frames is None
                    or source.valid_positions is None
                ):
                    raise ContractError("encoder must return features, mel frames and positions")
                spans = qwen_intervals(
                    block.offset_sample,
                    len(block.samples),
                    source.valid_mel_frames,
                    source.valid_positions,
                )
                end = block.offset_sample + len(block.samples)
                rows = None
                for layer in layers:
                    grid = grid_average(
                        source.features[layer].to(device), spans, block.offset_sample, end
                    )[0]
                    peak = float(grid.abs().max())
                    if not torch.isfinite(grid).all() or peak > FLOAT16_MAX:
                        raise ContractError(
                            f"{episode.episode_id} layer {layer}: features overflow {CACHE_DTYPE}"
                        )
                    rows = len(grid)
                    arrays[layer][covered : covered + rows] = grid.half().cpu().numpy()
                    values = grid.double()
                    stats[layer][0] += float(values.sum())
                    stats[layer][1] += float(values.square().sum())
                    stats[layer][2] = max(stats[layer][2], peak)
            covered += rows or 0
            if progress is not None:
                progress(index + 1, blocks)
        if covered != frames:
            raise ContractError(f"{episode.episode_id}: cache covers {covered}/{frames} frames")
        for array in arrays.values():
            array.flush()
        del arrays
        count = frames * 1024
        metadata = {
            **expected,
            "layer_stats": {
                str(layer): {
                    "mean": total / count,
                    "std": max(0.0, squares / count - (total / count) ** 2) ** 0.5,
                    "max_abs": peak,
                }
                for layer, (total, squares, peak) in stats.items()
            },
            "torch_version": str(torch.__version__),
        }
        (staging / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if directory.exists():
            shutil.rmtree(directory)
        staging.replace(directory)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return metadata, True


def open_episode_cache(
    cache_root: Path,
    episode: EpisodeRecord,
    *,
    sample_count: int,
    layers: Sequence[int],
    encoder_revision: str,
    encoder_dtype: str,
) -> dict[int, Any]:
    """Memory-map the requested layers, refusing any cache whose metadata does not match."""
    directory = episode_dir(cache_root, episode.episode_id)
    stored = _read_metadata(directory)
    wanted = expected_metadata(episode, sample_count, layers, encoder_revision, encoder_dtype)
    # A cache may hold more layers than a variant needs; every other key must match exactly.
    if stored is None or not set(layers) <= set(stored.get("layers", ())):
        raise ContractError(f"{episode.episode_id}: feature cache is missing or lacks layers")
    mismatched = sorted(
        key for key, value in wanted.items() if key != "layers" and stored.get(key) != value
    )
    if mismatched:
        raise ContractError(
            f"{episode.episode_id}: feature cache metadata differs: {', '.join(mismatched)}"
        )
    arrays = {}
    for layer in layers:
        array = numpy.load(_layer_path(directory, layer), mmap_mode="r")
        if array.dtype != numpy.float16 or array.shape != (wanted["frames"], 1024):
            raise ContractError(f"{episode.episode_id}: layer {layer} cache has the wrong shape")
        arrays[layer] = array
    return arrays
