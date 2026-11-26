"""Assign one speaker slot to each source word on the valid evaluation grid."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from qwen3_asr_diarization.grid import FRAME_SAMPLES, SAMPLE_RATE, Frame, overlap_samples

Method = Literal["duration-majority", "mean-probability"]


def _word_span(word: Mapping[str, Any], sample_count: int) -> Frame | None:
    start = word.get("start_s")
    end = word.get("end_s")
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, (float, int))
        or not isinstance(end, (float, int))
        or not 0 <= start < end <= sample_count / SAMPLE_RATE
    ):
        return None
    span = Frame(round(start * SAMPLE_RATE), round(end * SAMPLE_RATE))
    return span if span.valid_samples else None


def attribute_words(
    words: Iterable[Mapping[str, Any]],
    probabilities: Sequence[Sequence[float]],
    *,
    sample_count: int,
    speaker_slots: Sequence[str],
    method: Method,
    thresholds: float | Sequence[float] = 0.5,
    fallback_spans: Mapping[str, Frame] | None = None,
) -> list[dict[str, Any]]:
    """Attribute words for one episode, preserving original text and order.

    The caller may retry failed alignment before providing a turn or block span
    in samples, keyed by word_id. Without a valid span, use the lowest slot ID.
    """
    if method not in ("duration-majority", "mean-probability"):
        raise ValueError(f"unsupported attribution method: {method}")
    slots = tuple(speaker_slots)
    if not 1 <= len(slots) <= 4 or len(set(slots)) != len(slots) or not all(slots):
        raise ValueError("expected one to four unique nonempty speaker slots")
    if isinstance(thresholds, (int, float)):
        thresholds = [thresholds] * len(slots)
    if len(thresholds) != len(slots) or not all(0 <= value <= 1 for value in thresholds):
        raise ValueError("expected one threshold in [0, 1] per slot")
    if (
        sample_count <= 0
        or len(probabilities) != (sample_count + FRAME_SAMPLES - 1) // FRAME_SAMPLES
    ):
        raise ValueError("probabilities must contain exactly one row per valid 80 ms frame")
    for row in probabilities:
        if len(row) != len(slots) or not all(0 <= value <= 1 for value in row):
            raise ValueError("each frame must have finite probabilities in [0, 1] for all slots")

    attributed = []
    for word in words:
        span = _word_span(word, sample_count)
        fallback = None
        tie_break = False
        overlap = None
        alignment_status = word.get("alignment_status", "aligned")
        if span is None:
            candidate = fallback_spans.get(word["word_id"]) if fallback_spans else None
            if candidate and 0 <= candidate.start_sample < candidate.end_sample <= sample_count:
                span = candidate
                fallback = "turn-or-block-span"
                alignment_status = "fallback"
            else:
                fallback = "lowest-slot-no-valid-time"
                alignment_status = "failed"

        if span is None:
            selected = min(slots)
        else:
            scores = [0.0] * len(slots)
            overlap = False
            first = span.start_sample // FRAME_SAMPLES
            last = (span.end_sample - 1) // FRAME_SAMPLES
            middle = (span.start_sample + span.end_sample - 1) // 2
            nearest = probabilities[middle // FRAME_SAMPLES]
            for i in range(first, last + 1):
                start = i * FRAME_SAMPLES
                frame = Frame(start, min(sample_count, start + FRAME_SAMPLES))
                duration = overlap_samples(span, frame)
                row = probabilities[i]
                active = [
                    value >= threshold for value, threshold in zip(row, thresholds, strict=True)
                ]
                overlap |= sum(active) > 1
                for slot, value in enumerate(row):
                    if method == "duration-majority":
                        scores[slot] += duration * active[slot]
                    else:
                        scores[slot] += duration * value / span.valid_samples
            best = max(scores)
            tied = [
                i
                for i, score in enumerate(scores)
                if math.isclose(score, best, rel_tol=0, abs_tol=1e-12)
            ]
            tie_break = len(tied) > 1
            selected = slots[min(tied, key=lambda i: (-nearest[i], slots[i]))]

        result = dict(word)
        if fallback:
            result["start_s"] = span.start_sample / SAMPLE_RATE if span else None
            result["end_s"] = span.end_sample / SAMPLE_RATE if span else None
        result.update(
            speaker_slot=selected,
            method=method,
            overlap=overlap,
            alignment_status=alignment_status,
            attribution_fallback=fallback,
            attribution_tie_break=tie_break,
        )
        attributed.append(result)
    return attributed
