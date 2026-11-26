"""Score paired episode exports with pyannote.metrics and MeetEval."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from qwen3_asr_diarization.contracts import ContractError, load_manifest, load_uem

COLLARS = (0.0, 0.25)
NORMALIZATION = "id-nfkc-casefold-v1"


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str


def read_rttm(path: Path, episode_id: str, duration: float) -> list[Segment]:
    segments = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            try:
                if len(fields) != 10 or fields[:3] != ["SPEAKER", episode_id, "1"]:
                    raise ValueError
                start = float(fields[3])
                end = round(start + float(fields[4]), 10)
                if not 0 <= start < end <= duration + 1e-9:
                    raise ValueError
            except ValueError as exc:
                raise ContractError(f"{path}:{number}: invalid RTTM row for {episode_id}") from exc
            segments.append(Segment(start, min(end, duration), fields[7]))
    return segments


def normalize(text: str) -> str:
    text = re.sub(r"\[overlap\]", " ", unicodedata.normalize("NFKC", text).casefold())
    return " ".join("".join(char if char.isalnum() else " " for char in text).split())


def read_seglst(path: Path, episode_id: str, duration: float) -> list[dict[str, Any]]:
    contents = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(contents, list):
        raise ContractError(f"{path}: expected a SegLST array")
    for row in contents:
        if (
            not isinstance(row, dict)
            or row.get("session_id") != episode_id
            or not isinstance(row.get("speaker"), str)
            or not row["speaker"].strip()
            or not isinstance(row.get("words"), str)
            or type(row.get("start_time")) not in (int, float)
            or type(row.get("end_time")) not in (int, float)
            or not 0 <= row["start_time"] < row["end_time"] <= duration + 1e-9
        ):
            raise ContractError(f"{path}: invalid SegLST segment for {episode_id}")
    return contents


def _ordered(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Source order breaks exact ties independently of speaker ID permutation.
    return sorted(rows, key=lambda row: (row["start_time"], row["end_time"]))


def _score_text(
    reference: list[dict[str, Any]], hypothesis: list[dict[str, Any]]
) -> dict[str, Any]:
    from meeteval.wer.wer.cp import cp_word_error_rate
    from meeteval.wer.wer.siso import siso_word_error_rate

    def streams(rows: list[dict[str, Any]]) -> tuple[str, dict[str, str]]:
        speakers: dict[str, list[str]] = defaultdict(list)
        combined = []
        for row in _ordered(rows):
            words = normalize(row["words"])
            if words:
                speakers[row["speaker"]].append(words)
                combined.append(words)
        return " ".join(combined), {speaker: " ".join(words) for speaker, words in speakers.items()}

    ref, ref_spk = streams(reference)
    hyp, hyp_spk = streams(hypothesis)

    def counts(error: Any) -> dict[str, float]:
        return {
            "substitutions": int(error.substitutions),
            "deletions": int(error.deletions),
            "insertions": int(error.insertions),
            "reference_words": int(error.length),
        }

    wer = counts(siso_word_error_rate(ref, hyp))
    cpwer = (
        counts(cp_word_error_rate(ref_spk, hyp_spk, reference_sort=False, hypothesis_sort=False))
        if ref_spk and hyp_spk
        else dict(wer)
    )
    return {"wer": wer, "cpwer": cpwer}


def score_episode(
    episode_id: str,
    ref_rttm: list[Segment],
    hyp_rttm: list[Segment],
    uem: list[tuple[float, float]],
    ref_text: list[dict[str, Any]],
    hyp_text: list[dict[str, Any]],
) -> dict[str, Any]:
    from pyannote.core import Annotation, Timeline
    from pyannote.core import Segment as PySegment
    from pyannote.metrics.diarization import DiarizationErrorRate

    if not uem:
        raise ContractError(f"no UEM regions for {episode_id}")

    def annotation(segments: list[Segment]) -> Any:
        tracks = Annotation(uri=episode_id)
        for track, segment in enumerate(segments):
            tracks[PySegment(segment.start, segment.end), track] = segment.speaker
        return tracks

    ref, hyp = annotation(ref_rttm), annotation(hyp_rttm)
    region = Timeline([PySegment(*span) for span in uem], uri=episode_id)
    results = {}
    for collar in COLLARS:
        metric = DiarizationErrorRate(collar=collar, skip_overlap=False)
        details = metric(ref, hyp, uem=region, detailed=True)
        item = {
            "missed_speech": float(details["missed detection"]),
            "false_alarm": float(details["false alarm"]),
            "confusion": float(details["confusion"]),
            "reference_speaker_seconds": float(details["total"]),
            "hypothesis_to_reference": metric.optimal_mapping(
                *metric.uemify(ref, hyp, uem=region, collar=collar, skip_overlap=False)
            ),
        }
        results[str(collar)] = item
    return {"episode_id": episode_id, "der": results, **_score_text(ref_text, hyp_text)}


def _with_rate(
    counts: dict[str, Any], numerator: tuple[str, ...], denominator: str
) -> dict[str, Any]:
    return {
        **counts,
        "rate": math.fsum(counts[key] for key in numerator) / counts[denominator]
        if counts[denominator]
        else None,
    }


def score_corpus(pairs: list[tuple[Path, Path]]) -> dict[str, Any]:
    episodes = []
    seen = set()
    for reference, hypothesis in pairs:
        (episode,) = load_manifest(reference / "manifest.jsonl")
        (hyp_episode,) = load_manifest(hypothesis / "manifest.jsonl")
        identity = (
            "episode_id",
            "audio_sha256",
            "duration_s",
            "sample_rate_hz",
            "channels",
            "split",
        )
        if any(getattr(episode, name) != getattr(hyp_episode, name) for name in identity):
            raise ContractError(f"reference and hypothesis manifest differ: {episode.episode_id}")
        if episode.episode_id in seen:
            raise ContractError(f"duplicate episode: {episode.episode_id}")
        seen.add(episode.episode_id)
        args = (episode.episode_id, episode.duration_s)
        episodes.append(
            score_episode(
                episode.episode_id,
                read_rttm(reference / "diar.rttm", *args),
                read_rttm(hypothesis / "diar.rttm", *args),
                [(start, end) for _, start, end in load_uem(reference / "uem.jsonl", [episode])],
                read_seglst(reference / "transcript.seglst.json", *args),
                read_seglst(hypothesis / "transcript.seglst.json", *args),
            )
        )
    if not episodes:
        raise ContractError("provide at least one episode pair")

    aggregate: dict[str, Any] = {"der": {}}
    der_numerator = ("missed_speech", "false_alarm", "confusion")
    text_numerator = ("substitutions", "deletions", "insertions")
    for collar in map(str, COLLARS):
        denom = "reference_speaker_seconds"
        aggregate["der"][collar] = _with_rate(
            {
                key: math.fsum(ep["der"][collar][key] for ep in episodes)
                for key in (*der_numerator, denom)
            },
            der_numerator,
            denom,
        )
        for ep in episodes:
            ep["der"][collar] = _with_rate(ep["der"][collar], der_numerator, denom)
    for metric in ("wer", "cpwer"):
        denom = "reference_words"
        aggregate[metric] = _with_rate(
            {key: sum(ep[metric][key] for ep in episodes) for key in (*text_numerator, denom)},
            text_numerator,
            denom,
        )
        for ep in episodes:
            ep[metric] = _with_rate(ep[metric], text_numerator, denom)
    return {
        "protocol": {
            "normalization": NORMALIZATION,
            "skip_overlap": False,
            "collar_seconds": COLLARS,
            "pyannote.metrics": version("pyannote.metrics"),
            "meeteval": version("meeteval"),
        },
        "episodes": episodes,
        "corpus": aggregate,
    }
