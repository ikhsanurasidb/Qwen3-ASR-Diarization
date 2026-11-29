"""Frame-level diagnostic comparison of two diarizations (not the official scorer).

DER here is computed on a fixed frame grid without a collar, with the speaker mapping
that maximises overlap. It is meant to compare experiments quickly and consistently;
final numbers come from scoring.py (pyannote.metrics). When the hypothesis activity
probabilities are available, threshold-free speaker discrimination (AUC) and confidence
over time are reported as well.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy

FRAME_S = 0.01


def read_segments(path: Path) -> list[tuple[float, float, str]]:
    """(start, end, speaker) rows of an RTTM file; other lines are ignored."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            start, duration = float(fields[3]), float(fields[4])
            if duration > 0:
                rows.append((start, start + duration, fields[7]))
    return rows


def activity(
    segments: list[tuple[float, float, str]], frames: int, frame_s: float = FRAME_S
) -> tuple[numpy.ndarray, list[str]]:
    """Boolean (frames, speakers) matrix, frame k covering [k, k+1) * frame_s."""
    speakers = sorted({speaker for _, _, speaker in segments})
    matrix = numpy.zeros((frames, len(speakers)), dtype=bool)
    for start, end, speaker in segments:
        first = max(0, round(start / frame_s))
        last = min(frames, round(end / frame_s))
        matrix[first:last, speakers.index(speaker)] = True
    return matrix, speakers


def best_mapping(reference: numpy.ndarray, hypothesis: numpy.ndarray) -> list[int | None]:
    """For each reference speaker, the hypothesis column that maximises total overlap."""
    overlap = reference.T.astype(numpy.int64) @ hypothesis.astype(numpy.int64)
    n_ref, n_hyp = overlap.shape
    if max(n_ref, n_hyp) > 8:
        raise ValueError("more than 8 speakers; use the official scorer")
    best_score = -1
    best: list[int | None] = [None] * n_ref
    columns: list[int | None] = [*range(n_hyp), *([None] * n_ref)]
    for choice in itertools.permutations(columns, n_ref):
        score = sum(overlap[i, j] for i, j in enumerate(choice) if j is not None)
        if score > best_score:
            best_score, best = score, list(choice)
    return best


def error_rates(
    reference: numpy.ndarray, hypothesis: numpy.ndarray, mapping: list[int | None]
) -> dict[str, float]:
    """DER = (missed + false alarm + confusion) / reference speech, all as fractions."""
    n_ref = reference.sum(1)
    n_hyp = hypothesis.sum(1)
    correct = numpy.zeros(len(reference), dtype=numpy.int64)
    for ref_index, hyp_index in enumerate(mapping):
        if hyp_index is not None:
            correct += reference[:, ref_index] & hypothesis[:, hyp_index]
    total = int(n_ref.sum())
    if not total:
        return {"der": 0.0, "miss": 0.0, "false_alarm": 0.0, "confusion": 0.0, "speech_s": 0.0}
    miss = numpy.maximum(n_ref - n_hyp, 0).sum()
    false_alarm = numpy.maximum(n_hyp - n_ref, 0).sum()
    confusion = (numpy.minimum(n_ref, n_hyp) - correct).sum()
    return {
        "der": float((miss + false_alarm + confusion) / total),
        "miss": float(miss / total),
        "false_alarm": float(false_alarm / total),
        "confusion": float(confusion / total),
        "speech_s": total * FRAME_S,
    }


def segment_stats(segments: list[tuple[float, float, str]]) -> dict[str, dict[str, float]]:
    lengths: dict[str, list[float]] = defaultdict(list)
    for start, end, speaker in segments:
        lengths[speaker].append(end - start)
    return {
        speaker: {
            "minutes": sum(values) / 60,
            "segments": len(values),
            "median_s": float(numpy.median(values)),
        }
        for speaker, values in sorted(lengths.items())
    }


def auc(positive: numpy.ndarray, negative: numpy.ndarray) -> float | None:
    """Probability that a positive score exceeds a negative one (ties count half)."""
    if not len(positive) or not len(negative):
        return None
    values = numpy.concatenate([positive, negative])
    order = values.argsort(kind="mergesort")
    ranks = numpy.empty(len(values))
    ranks[order] = numpy.arange(1, len(values) + 1)
    # Average ranks of ties.
    _, inverse, counts = numpy.unique(values, return_inverse=True, return_counts=True)
    sums = numpy.bincount(inverse, weights=ranks)
    ranks = (sums / counts)[inverse]
    wins = ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2
    return float(wins / (len(positive) * len(negative)))


def compare(
    reference_path: Path,
    hypothesis_path: Path,
    *,
    probabilities: numpy.ndarray | None = None,
    probability_frame_s: float = 0.08,
    window_s: float = 300.0,
) -> dict[str, Any]:
    reference_rows = read_segments(reference_path)
    hypothesis_rows = read_segments(hypothesis_path)
    end = max(e for _, e, _ in reference_rows + hypothesis_rows)
    frames = int(numpy.ceil(end / FRAME_S)) + 1
    reference, ref_names = activity(reference_rows, frames)
    hypothesis, hyp_names = activity(hypothesis_rows, frames)
    mapping = best_mapping(reference, hypothesis)
    report: dict[str, Any] = {
        "reference": str(reference_path),
        "hypothesis": str(hypothesis_path),
        "duration_min": end / 60,
        "overall": error_rates(reference, hypothesis, mapping),
        "mapping": {
            ref_names[i]: (hyp_names[j] if j is not None else None) for i, j in enumerate(mapping)
        },
        "speech_share": {
            "reference": float(reference.any(1).mean()),
            "hypothesis": float(hypothesis.any(1).mean()),
        },
        "overlap_share": {
            "reference": float((reference.sum(1) > 1).mean()),
            "hypothesis": float((hypothesis.sum(1) > 1).mean()),
        },
        "segments": {
            "reference": segment_stats(reference_rows),
            "hypothesis": segment_stats(hypothesis_rows),
        },
    }
    step = round(window_s / FRAME_S)
    report["windows"] = [
        {
            "start_min": start * FRAME_S / 60,
            **error_rates(
                reference[start : start + step], hypothesis[start : start + step], mapping
            ),
        }
        for start in range(0, frames, step)
    ]
    if probabilities is not None:
        report["discrimination"] = discrimination(
            reference, ref_names, mapping, hyp_names, probabilities, probability_frame_s, window_s
        )
    return report


def discrimination(
    reference: numpy.ndarray,
    ref_names: list[str],
    mapping: list[int | None],
    hyp_names: list[str],
    probabilities: numpy.ndarray,
    probability_frame_s: float,
    window_s: float,
) -> dict[str, Any]:
    """Threshold-free speaker separation of the two busiest reference speakers.

    On frames where exactly one of them talks, AUC of (p[slot of A] - p[slot of B]) for
    telling A from B. 0.5 is chance; it ignores calibration and threshold entirely.
    Slots come from the RTTM labels SPK<n>, which index the probability columns.
    """
    ratio = round(probability_frame_s / FRAME_S)
    grid = reference[::ratio][: len(probabilities)]
    probabilities = probabilities[: len(grid)]
    busiest = numpy.argsort(-grid.sum(0))[:2]
    if len(busiest) < 2:
        return {"note": "reference has fewer than two speakers"}
    slots = []
    for ref_index in busiest:
        hyp_index = mapping[ref_index]
        name = hyp_names[hyp_index] if hyp_index is not None else None
        if name is None or not name.startswith("SPK") or not name[3:].isdigit():
            return {"note": "hypothesis labels are not SPK<n> slots; AUC skipped"}
        slots.append(int(name[3:]))
    a, b = busiest
    a_only = grid[:, a] & ~grid[:, b]
    b_only = grid[:, b] & ~grid[:, a]
    score = probabilities[:, slots[0]] - probabilities[:, slots[1]]
    speech = grid.any(1)
    step = round(window_s / probability_frame_s)
    windows = []
    for start in range(0, len(grid), step):
        part = slice(start, start + step)
        windows.append(
            {
                "start_min": start * probability_frame_s / 60,
                "auc": auc(score[part][a_only[part]], score[part][b_only[part]]),
                "mean_max_prob_on_speech": float(probabilities[part][speech[part]].max(1).mean())
                if speech[part].any()
                else None,
            }
        )
    return {
        "speakers": [ref_names[a], ref_names[b]],
        "slots": slots,
        "auc": auc(score[a_only], score[b_only]),
        "frames": {"a_only": int(a_only.sum()), "b_only": int(b_only.sum())},
        "windows": windows,
    }


def render(report: dict[str, Any]) -> str:
    """Human-readable summary of compare()."""
    o = report["overall"]
    lines = [
        f"reference : {report['reference']}",
        f"hypothesis: {report['hypothesis']}",
        f"duration {report['duration_min']:.1f} min · frame {FRAME_S * 1000:.0f} ms · no collar",
        "",
        (
            f"DER {100 * o['der']:.1f}%  = miss {100 * o['miss']:.1f}% + false alarm "
            f"{100 * o['false_alarm']:.1f}% + confusion {100 * o['confusion']:.1f}%"
        ),
        (
            f"speech: ref {100 * report['speech_share']['reference']:.1f}% · hyp "
            f"{100 * report['speech_share']['hypothesis']:.1f}%   overlap: ref "
            f"{100 * report['overlap_share']['reference']:.1f}% · hyp "
            f"{100 * report['overlap_share']['hypothesis']:.1f}%"
        ),
        "mapping (ref -> hyp): "
        + ", ".join(f"{ref}->{hyp}" for ref, hyp in report["mapping"].items()),
        "",
    ]
    for side in ("reference", "hypothesis"):
        stats = report["segments"][side]
        lines.append(
            f"{side:<10}: "
            + " | ".join(
                f"{k} {v['minutes']:.1f} min, {v['segments']} seg, median {v['median_s']:.2f} s"
                for k, v in stats.items()
            )
        )
    discrimination = report.get("discrimination") or {}
    by_window = {w["start_min"]: w for w in discrimination.get("windows", [])}
    lines += [
        "",
        f"{'window':>8}{'DER':>8}{'miss':>8}{'FA':>8}{'conf':>8}"
        + (f"{'AUC':>8}{'maxP':>8}" if by_window else ""),
    ]
    for window in report["windows"]:
        row = (
            f"{window['start_min']:>6.0f}m {100 * window['der']:>7.1f}{100 * window['miss']:>8.1f}"
            f"{100 * window['false_alarm']:>8.1f}{100 * window['confusion']:>8.1f}"
        )
        extra = by_window.get(window["start_min"])
        if extra:
            row += f"{_fmt(extra['auc']):>8}{_fmt(extra['mean_max_prob_on_speech']):>8}"
        lines.append(row)
    if "auc" in discrimination:
        lines += [
            "",
            (
                f"speaker discrimination AUC {_fmt(discrimination['auc'])} "
                f"({discrimination['speakers'][0]} vs {discrimination['speakers'][1]}, slots "
                f"{discrimination['slots']}; 0.5 = chance, threshold-free)"
            ),
        ]
    elif "note" in discrimination:
        lines += ["", discrimination["note"]]
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.3f}"
