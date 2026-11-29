"""Measure where frame-to-frame variation survives inside the shared head.

A head that outputs the same probabilities for every frame has lost the variation
somewhere between the Qwen features and the classifier. For each stage this records:

- temporal_std: standard deviation over frames, averaged over channels;
- rms: root mean square of the values;
- offset_share: the share of each frame's energy that is the time-constant mean vector.
  Near 1.0 means every frame is almost the same vector (the content is a constant offset);
  LayerNorm then keeps the offset and squashes what changes between frames.

Hooks only read activations; they never change the forward pass.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor, nn

from qwen3_asr_diarization.shared_head import SharedHead


def spread(values: Tensor) -> dict[str, float]:
    """Statistics of a (frames, channels) tensor."""
    x = values.detach().float().reshape(-1, values.shape[-1])
    energy = x.square().sum(1).mean().clamp_min(1e-12)
    return {
        "temporal_std": float(x.std(0).mean()) if len(x) > 1 else 0.0,
        "rms": float((energy / x.shape[1]).sqrt()),
        "offset_share": float(x.mean(0).square().sum() / energy),
    }


class StageCapture:
    """Collects the newest frames of each streaming step at every head stage."""

    def __init__(self) -> None:
        self.parts: dict[str, list[Tensor]] = {}
        self.new_frames = 0

    def add(self, name: str, value: Tensor) -> None:
        tail = value.detach().reshape(-1, value.shape[-1])
        if self.new_frames and name != "adapter":
            tail = tail[-self.new_frames :]
        self.parts.setdefault(name, []).append(tail.float())

    def stages(self) -> dict[str, Tensor]:
        return {name: torch.cat(parts) for name, parts in self.parts.items()}


@contextmanager
def capture_stages(head: SharedHead) -> Iterator[StageCapture]:
    """Hook the adapter, every transformer layer and the classifier's first layer."""
    capture = StageCapture()
    handles = []

    def adapter_hook(_module: nn.Module, _inputs: Any, output: Tensor) -> None:
        capture.new_frames = output.shape[-2]
        capture.add("adapter", output)

    adapter_output = head.adapter_temporal if head.adapter_temporal is not None else head.adapter
    handles.append(adapter_output.register_forward_hook(adapter_hook))
    layers = getattr(head.transformer, "layers", None)
    if layers is None:  # fixture transformer
        layers = [head.transformer]
    for index, layer in enumerate(layers):

        def layer_hook(_module: nn.Module, _inputs: Any, output: Any, index: int = index) -> None:
            value = output[0] if isinstance(output, tuple) else output
            capture.add(f"transformer.{index:02d}", value)

        handles.append(layer.register_forward_hook(layer_hook))

    def classifier_hook(_module: nn.Module, inputs: Any, output: Tensor) -> None:
        capture.add("classifier.input_relu", inputs[0])
        capture.add("classifier.hidden_relu", torch.relu(output))

    handles.append(head.classifier.first.register_forward_hook(classifier_hook))
    try:
        yield capture
    finally:
        for handle in handles:
            handle.remove()


def alive_share(relu_values: Tensor) -> float:
    """Share of units that are positive on at least one frame."""
    return float((relu_values > 0).any(0).float().mean())


def summarize(
    capture: StageCapture,
    probabilities: Tensor,
    targets: Tensor | None = None,
    mask: Tensor | None = None,
    *,
    every_layer: bool = False,
) -> dict[str, Any]:
    """Compact per-stage report; every_layer adds each transformer layer."""
    stages = capture.stages()
    layer_names = sorted(name for name in stages if name.startswith("transformer."))
    report: dict[str, Any] = {}
    if "adapter" in stages:
        report["adapter"] = spread(stages["adapter"])
    if every_layer:
        report.update({name: spread(stages[name]) for name in layer_names})
    if layer_names:
        report["transformer.out"] = spread(stages[layer_names[-1]])
    if "classifier.input_relu" in stages:
        report["relu_in_alive"] = alive_share(stages["classifier.input_relu"])
        report["hidden_alive"] = alive_share(stages["classifier.hidden_relu"])
    probs = probabilities.detach().float()
    target = None if targets is None else targets.detach().float()
    if mask is not None:
        probs = probs[mask]
        target = None if target is None else target[mask]
    slots = probs.shape[-1]
    if not len(probs):  # no valid frames: report zeros rather than NaN
        probs = probs.new_zeros((1, slots))
        target = None if target is None else probs
    report["prob_std"] = [float(v) for v in probs.std(0)] if len(probs) > 1 else [0.0] * slots
    report["prob_mean"] = [float(v) for v in probs.mean(0)]
    report["pred_active"] = [float(v) for v in (probs > 0.5).float().mean(0)]
    if target is not None:
        report["target_active"] = [float(v) for v in target.mean(0)]
    return report


class CollapseMonitor:
    """Flags a flat output (hard stop) and a missing second speaker (warning)."""

    def __init__(self, *, after: int, patience: int = 20, flat_std: float = 0.01) -> None:
        self.after = after
        self.patience = patience
        self.flat_std = flat_std
        self.flat_streak = 0
        self.speaker_streak = 0

    def update(self, update: int, report: dict[str, Any]) -> tuple[str | None, str | None]:
        """Returns (stop_reason, warning) for this update."""
        if update <= self.after:
            return None, None
        flat = max(report["prob_std"][:2]) < self.flat_std
        self.flat_streak = self.flat_streak + 1 if flat else 0
        target, predicted = report.get("target_active"), report["pred_active"]
        missing = target is not None and target[1] > 0.10 and predicted[1] < 0.01
        self.speaker_streak = self.speaker_streak + 1 if missing else 0
        stop = None
        if self.flat_streak >= self.patience:
            stop = (
                f"collapse: output speaker flat (std < {self.flat_std}) selama "
                f"{self.flat_streak} update berturut-turut"
            )
        warning = None
        if self.speaker_streak >= self.patience:
            warning = (
                f"speaker kedua hampir tidak pernah diprediksi selama {self.speaker_streak} "
                "update, padahal ada di label"
            )
        return stop, warning
