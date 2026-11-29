"""Trainable Qwen projection and streaming Sortformer head (optional PyTorch runtime)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from qwen3_asr_diarization.contracts import ContractError
from qwen3_asr_diarization.feature_grid import Contribution, contributions
from qwen3_asr_diarization.grid import FRAME_SAMPLES, Frame


def grid_average(
    values: Tensor, spans: list[Frame], start: int, end: int
) -> tuple[Tensor, list[Contribution]]:
    if start < 0 or start % FRAME_SAMPLES or end <= start or not spans:
        raise ContractError("expected a nonempty grid-aligned sample range")
    if len(spans) != len(values) or spans[0].start_sample != start or spans[-1].end_sample != end:
        raise ContractError("feature intervals must cover the requested audio exactly once")
    mapping = contributions(spans)
    rows = (end - start + FRAME_SAMPLES - 1) // FRAME_SAMPLES
    source_indices = torch.tensor([item.source_index for item in mapping], device=values.device)
    target_indices = torch.tensor(
        [item.target_index - start // FRAME_SAMPLES for item in mapping], device=values.device
    )
    weights = torch.tensor(
        [item.overlap for item in mapping], device=values.device, dtype=torch.float32
    )
    sums = values.new_zeros((rows, values.shape[-1]), dtype=torch.float32)
    sums.index_add_(0, target_indices, values[source_indices].float() * weights[:, None])
    denominators = [min(FRAME_SAMPLES, end - start - i * FRAME_SAMPLES) for i in range(rows)]
    return sums / weights.new_tensor(denominators)[:, None], mapping


@dataclass(frozen=True)
class StreamConfig:
    core: int = 340
    right: int = 40
    fifo: int = 40
    update: int = 300
    cache: int = 188

    def __post_init__(self) -> None:
        if min(self.core, self.update) <= 0 or min(self.right, self.fifo, self.cache) < 0:
            raise ValueError("invalid streaming frame sizes")


@dataclass
class StreamState:
    fifo: Tensor
    cache: Tensor
    next_frame: int = 0
    native: Any = None
    # Last adapter frames before the temporal conv, so a dwconv adapter sees the same left
    # neighbours across chunk boundaries as it would over the whole grid.
    adapter_tail: Tensor | None = None


ADAPTER_KINDS = ("linear", "dwconv")


class TemporalSmoothing(nn.Module):
    """Residual depthwise temporal conv over 192-d adapter frames (the "dwconv" adapter).

    Zero padding at the stream edges, `left` frames from the previous chunk in between, so
    chunked streaming with a right context of at least kernel // 2 frames reproduces the
    whole-grid result exactly.
    """

    def __init__(self, width: int = 192, kernel: int = 9, dropout: float = 0.1) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("temporal kernel must be odd")
        self.pad = kernel // 2
        self.conv = nn.Conv1d(width, width, kernel, groups=width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: Tensor, left: Tensor | None = None) -> Tensor:
        """(frames, width) -> (frames, width); `left` holds earlier frames, newest last."""
        before = values.new_zeros((self.pad, values.shape[1]))
        if left is not None and len(left):
            left = left[-self.pad :]
            before = torch.cat((before[: self.pad - len(left)], left))
        padded = torch.cat((before, values, values.new_zeros((self.pad, values.shape[1]))))
        smoothed = self.conv(self.dropout(padded).T.unsqueeze(0)).squeeze(0).T
        return values + smoothed


class FixtureTransformer(nn.Module):
    """Small CPU surrogate. Checkpoints from this head are labelled fixture-only."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(192, 192)

    def forward(self, encoder_states: Tensor, encoder_mask: Tensor) -> Tensor:
        context = encoder_states.mean(dim=1, keepdim=True)
        return torch.tanh(self.layer(encoder_states + context))


class SpeakerClassifier(nn.Module):
    def __init__(self, first: nn.Module | None = None, slots: nn.Module | None = None) -> None:
        super().__init__()
        self.first = first if first is not None else nn.Linear(192, 192)
        self.slots = slots if slots is not None else nn.Linear(192, 4)
        self.dropout = nn.Dropout(0.0)

    def forward(self, values: Tensor) -> Tensor:
        values = self.dropout(torch.relu(values))
        return self.slots(self.dropout(torch.relu(self.first(values))))


class SharedHead(nn.Module):
    native_cache: Any

    def __init__(
        self,
        transformer: nn.Module,
        classifier: SpeakerClassifier,
        config: StreamConfig,
        *,
        native_cache: Any = None,
        adapter_norm: bool = False,
        adapter_kind: str = "linear",
    ) -> None:
        super().__init__()
        if adapter_kind not in ADAPTER_KINDS:
            raise ContractError(f"adapter kind must be one of {ADAPTER_KINDS}")
        # Recipe v4 puts a LayerNorm before the adapter (the shape the speaker-contrastive
        # probe validated). Identity keeps the state dict of earlier checkpoints unchanged.
        self.adapter_norm: nn.Module = nn.LayerNorm(1024) if adapter_norm else nn.Identity()
        self.adapter = nn.Linear(1024, 192)
        self.adapter_temporal = TemporalSmoothing() if adapter_kind == "dwconv" else None
        self.transformer = transformer
        self.classifier = classifier
        self.config = config
        # Keep NeMo's memory policy separate from the trainable Torch modules and state dict.
        object.__setattr__(self, "native_cache", native_cache)

    def train(self, mode: bool = True) -> SharedHead:
        # NeMo enables its training-only cache behaviour (random speaker reordering at each
        # compression, the paper's streaming augmentation) from the module's training flag.
        super().train(mode)
        if self.native_cache is not None:
            self.native_cache.train(mode)
        return self

    def project(self, values: Tensor, left: Tensor | None = None) -> Tensor:
        """Contiguous Qwen feature frames (T, 1024) -> head embeddings (T, 192).

        `left` are earlier pre-temporal adapter frames (see StreamState.adapter_tail).
        """
        base = self.adapter(self.adapter_norm(values))
        if self.adapter_temporal is None:
            return base
        return self.adapter_temporal(base, left)

    def initial_state(self, example: Tensor, use_cache: bool) -> StreamState:
        empty = example.new_zeros((1, 0, 192))
        native = None
        if use_cache and self.native_cache is not None:
            native = self.native_cache.init_streaming_state(batch_size=1, device=example.device)
            native.spkcache = empty
            native.fifo = empty
            native.mean_sil_emb = example.new_zeros((1, 192))
        return StreamState(empty, empty, native=native)

    def step(
        self, core: Tensor, right: Tensor, state: StreamState, *, use_cache: bool
    ) -> tuple[Tensor, StreamState, dict[str, int]]:
        if core.ndim != 2 or right.ndim != 2 or core.shape[1] != 1024 or right.shape[1] != 1024:
            raise ContractError("core and right context must be T x 1024")
        if not 0 < len(core) <= self.config.core or len(right) > self.config.right:
            raise ContractError("core or right context is outside streaming config")

        frames = torch.cat((core, right), dim=0)
        tail = None
        if self.adapter_temporal is None:
            projected = self.project(frames).unsqueeze(0)
        else:
            base = self.adapter(self.adapter_norm(frames))
            projected = self.adapter_temporal(base, state.adapter_tail).unsqueeze(0)
            previous = state.adapter_tail if state.adapter_tail is not None else base[:0]
            tail = torch.cat((previous, base[: len(core)]))[-self.adapter_temporal.pad :]
        cache = state.cache if use_cache else projected[:, :0]
        sequence = torch.cat((cache, state.fifo, projected), dim=1)
        mask = torch.ones(sequence.shape[:2], dtype=torch.bool, device=sequence.device)
        hidden = self.transformer(encoder_states=sequence, encoder_mask=mask)
        logits = self.classifier(hidden)
        if logits.shape != (1, sequence.shape[1], 4):
            raise ContractError("classifier must output one row of four logits per valid frame")

        start = cache.shape[1] + state.fifo.shape[1]
        end = start + len(core)
        # In training NeMo reorders the cached speaker blocks at each compression, so the slots
        # of this step's output follow that order. NeMo maps its stored predictions back to
        # arrival order with the permutation that was active when this input was assembled;
        # apply the same inverse here so the loss always sees arrival-ordered slots.
        permutation = getattr(state.native, "spk_perm", None) if use_cache else None
        ordered = logits
        if permutation is not None:
            ordered = logits[:, :, torch.argsort(permutation[0])]

        popped = 0
        # Embeddings stay attached to the graph, as in NeMo: the loss also trains the adapter
        # through frames held in the FIFO and speaker cache. Only the probabilities that pick
        # cache frames are detached.
        fifo = torch.cat((state.fifo, projected[:, : len(core)]), dim=1)
        if fifo.shape[1] > self.config.fifo:
            popped = min(fifo.shape[1], max(self.config.update, fifo.shape[1] - self.config.fifo))
        if use_cache and state.native is not None:
            native, _ = self.native_cache.streaming_update(
                state.native, projected, logits.detach().sigmoid(), rc=len(right)
            )
            cache, fifo = native.spkcache, native.fifo
        else:
            if use_cache and self.config.cache:
                # Fixture policy exercises state flow; real runs use the NeMo updater above.
                cache = torch.cat((cache, fifo[:, :popped]), dim=1)[:, -self.config.cache :]
            fifo = fifo[:, popped:]
            native = None
        next_state = StreamState(fifo, cache, state.next_frame + len(core), native, tail)

        trace = {
            "first_frame": state.next_frame,
            "core": len(core),
            "right": len(right),
            "fifo_before": state.fifo.shape[1],
            "fifo_after": fifo.shape[1],
            "cache_before": state.cache.shape[1],
            "cache_after": cache.shape[1],
            "fifo_popped": popped,
            "feature_width": projected.shape[-1],
        }
        return ordered[0, start:end], next_state, trace

    def forward(self, grid: Tensor, *, use_cache: bool = True) -> Tensor:
        if not len(grid):
            raise ContractError("empty feature grid")
        state = self.initial_state(grid, use_cache)
        outputs = []
        for offset in range(0, len(grid), self.config.core):
            end = min(offset + self.config.core, len(grid))
            logits, state, _ = self.step(
                grid[offset:end], grid[end : end + self.config.right], state, use_cache=use_cache
            )
            outputs.append(logits)
        return torch.cat(outputs, dim=0)


def build_head(
    config: StreamConfig,
    *,
    checkpoint: str | None,
    device: str,
    adapter_norm: bool = False,
    adapter_kind: str = "linear",
) -> SharedHead:
    if checkpoint is None:
        return SharedHead(
            FixtureTransformer(),
            SpeakerClassifier(),
            config,
            adapter_norm=adapter_norm,
            adapter_kind=adapter_kind,
        ).to(device)

    from copy import deepcopy

    from nemo.collections.asr.models import SortformerEncLabelModel

    original = SortformerEncLabelModel.restore_from(restore_path=checkpoint, map_location="cpu")
    if not original.streaming_mode:
        raise ContractError("shared head requires Streaming Sortformer v2.1")
    transformer = original.transformer_encoder
    modules = original.sortformer_modules
    first = modules.first_hidden_to_hidden
    slots = modules.single_hidden_to_spks
    if (
        len(transformer.layers) != 18
        or tuple(first.weight.shape) != (192, 192)
        or tuple(slots.weight.shape) != (4, 192)
    ):
        raise ContractError(
            "checkpoint must contain the 18-layer 192-wide transformer and four-slot head"
        )
    classifier = SpeakerClassifier(first, slots)
    classifier.dropout = deepcopy(modules.dropout)
    modules.fc_d_model = 192
    modules.fifo_len, modules.chunk_len = config.fifo, config.core
    modules.chunk_right_context, modules.spkcache_len = config.right, config.cache
    modules.spkcache_update_period = config.update
    modules._check_streaming_parameters()
    modules.eval().to(device)
    return SharedHead(
        transformer,
        classifier,
        config,
        native_cache=modules,
        adapter_norm=adapter_norm,
        adapter_kind=adapter_kind,
    ).to(device)
