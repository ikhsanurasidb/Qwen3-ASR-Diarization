"""Dependency-free data contracts used before model-specific processing."""

from __future__ import annotations

import hashlib
import json
import math
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, cast


class ContractError(ValueError):
    """Raised when a record violates the project data contract."""


@dataclass(frozen=True)
class EpisodeRecord:
    episode_id: str
    show_id: str
    person_ids: tuple[str, ...]
    speaker_map: dict[str, str]
    split: str
    duration_s: float
    audio_path: str
    sample_rate_hz: int
    channels: int
    audio_sha256: str
    draft_speaker_slots: tuple[str, ...] = ()

    @property
    def speaker_slots(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.speaker_map, *self.draft_speaker_slots)))


@dataclass(frozen=True)
class IntervalRecord:
    episode_id: str
    start_s: float
    end_s: float
    speaker_id: str | None
    kind: str
    text: str | None = None
    provenance: str | None = None
    turn_id: str | None = None
    timing_source: str | None = None
    text_source: str | None = None


_SPLITS = {"train", "dev", "test"}
_INTERVAL_KINDS = {"speech", "silence", "overlap"}
_PROVENANCE = {"teacher", "human", "aligner", "imported"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as audio_file:
        for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_string(record: dict[str, Any], key: str, line_number: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"line {line_number}: '{key}' must be a non-empty string")
    return value


def parse_episode_record(value: Any, line_number: int) -> EpisodeRecord:
    if not isinstance(value, dict):
        raise ContractError(f"line {line_number}: each JSONL line must be an object")

    episode_id = _require_string(value, "episode_id", line_number)
    show_id = _require_string(value, "show_id", line_number)
    split = _require_string(value, "split", line_number)
    if split not in _SPLITS:
        raise ContractError(f"line {line_number}: split must be one of {sorted(_SPLITS)}")

    person_ids = value.get("person_ids")
    if (
        not isinstance(person_ids, list)
        or not person_ids
        or any(not isinstance(person_id, str) or not person_id.strip() for person_id in person_ids)
    ):
        raise ContractError(f"line {line_number}: 'person_ids' must be a non-empty string list")
    if len(set(person_ids)) != len(person_ids):
        raise ContractError(f"line {line_number}: 'person_ids' contains duplicates")
    speaker_map = value.get("speaker_map")
    if (
        not isinstance(speaker_map, dict)
        or not speaker_map
        or any(
            not isinstance(slot, str)
            or not slot.strip()
            or not isinstance(person_id, str)
            or person_id not in person_ids
            for slot, person_id in speaker_map.items()
        )
    ):
        raise ContractError(
            f"line {line_number}: 'speaker_map' must map local speaker slots to person_ids"
        )

    duration_s = value.get("duration_s")
    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
        raise ContractError(f"line {line_number}: 'duration_s' must be numeric seconds")
    duration_s = float(duration_s)
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ContractError(
            f"line {line_number}: 'duration_s' must be finite and greater than zero"
        )

    audio_path = _require_string(value, "audio_path", line_number).replace("\\", "/")
    parsed_path = PurePosixPath(audio_path)
    if parsed_path.is_absolute() or ".." in parsed_path.parts:
        raise ContractError(f"line {line_number}: 'audio_path' must be a safe relative path")

    sample_rate_hz = value.get("sample_rate_hz")
    if (
        isinstance(sample_rate_hz, bool)
        or not isinstance(sample_rate_hz, int)
        or sample_rate_hz <= 0
    ):
        raise ContractError(f"line {line_number}: 'sample_rate_hz' must be a positive integer")
    channels = value.get("channels")
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        raise ContractError(f"line {line_number}: 'channels' must be a positive integer")

    audio_sha256 = _require_string(value, "audio_sha256", line_number).lower()
    if len(audio_sha256) != 64 or any(char not in "0123456789abcdef" for char in audio_sha256):
        raise ContractError(
            f"line {line_number}: 'audio_sha256' must contain 64 hexadecimal characters"
        )

    draft_slots = value.get("draft_speaker_slots", [])
    if not isinstance(draft_slots, list) or any(
        not isinstance(slot, str) or not slot.strip() or any(c.isspace() for c in slot)
        for slot in draft_slots
    ):
        raise ContractError(f"line {line_number}: draft_speaker_slots must list local slot IDs")

    return EpisodeRecord(
        episode_id=episode_id,
        show_id=show_id,
        person_ids=tuple(person_ids),
        speaker_map=speaker_map,
        split=split,
        duration_s=duration_s,
        audio_path=audio_path,
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        audio_sha256=audio_sha256,
        draft_speaker_slots=tuple(draft_slots),
    )


def parse_interval_record(value: Any, line_number: int, duration_s: float) -> IntervalRecord:
    if not isinstance(value, dict):
        raise ContractError(f"line {line_number}: interval must be a JSON object")
    episode_id = _require_string(value, "episode_id", line_number)
    kind = _require_string(value, "kind", line_number)
    if kind not in _INTERVAL_KINDS:
        raise ContractError(f"line {line_number}: kind must be one of {sorted(_INTERVAL_KINDS)}")

    start_s = value.get("start_s")
    end_s = value.get("end_s")
    if any(
        isinstance(point, bool) or not isinstance(point, (int, float)) for point in (start_s, end_s)
    ):
        raise ContractError(f"line {line_number}: interval endpoints must be numeric seconds")
    start_s = float(cast(int | float, start_s))
    end_s = float(cast(int | float, end_s))
    if not math.isfinite(start_s) or not math.isfinite(end_s) or start_s < 0 or end_s <= start_s:
        raise ContractError(f"line {line_number}: interval must satisfy 0 <= start_s < end_s")
    if end_s > duration_s:
        raise ContractError(
            f"line {line_number}: end_s {end_s} exceeds episode duration {duration_s}"
        )

    speaker_id = value.get("speaker_id")
    if kind in {"speech", "overlap"}:
        if not isinstance(speaker_id, str) or not speaker_id.strip():
            raise ContractError(f"line {line_number}: speech intervals require a speaker_id")
    elif speaker_id is not None:
        raise ContractError(f"line {line_number}: silence intervals must not have a speaker_id")

    text = value.get("text")
    if text is not None and not isinstance(text, str):
        raise ContractError(f"line {line_number}: 'text' must be a string when provided")
    provenance = value.get("provenance")
    if provenance is not None and (
        not isinstance(provenance, str) or provenance not in _PROVENANCE
    ):
        raise ContractError(f"line {line_number}: unsupported provenance value")

    turn_id = _require_string(value, "turn_id", line_number) if "turn_id" in value else None
    sources = []
    for key in ("timing_source", "text_source"):
        source = value.get(key)
        if source is not None and (not isinstance(source, str) or source not in _PROVENANCE):
            raise ContractError(f"line {line_number}: unsupported {key}")
        sources.append(source)
    return IntervalRecord(
        episode_id,
        start_s,
        end_s,
        speaker_id,
        kind,
        text,
        provenance,
        turn_id,
        sources[0],
        sources[1],
    )


def validate_episode_audio(episode: EpisodeRecord, audio_root: Path) -> tuple[int, int]:
    resolved_root = audio_root.resolve()
    audio_file = (resolved_root / Path(episode.audio_path)).resolve()
    if not audio_file.is_relative_to(resolved_root):
        raise ContractError(f"episode {episode.episode_id}: audio_path escapes the audio root")
    if not audio_file.is_file():
        raise ContractError(
            f"episode {episode.episode_id}: audio file does not exist: {episode.audio_path}"
        )
    digest = sha256_file(audio_file)
    if digest != episode.audio_sha256:
        raise ContractError(
            f"episode {episode.episode_id}: audio_sha256 does not match file contents"
        )
    try:
        with wave.open(str(audio_file), "rb") as wav:
            sample_rate_hz = wav.getframerate()
            channels = wav.getnchannels()
            frame_count = wav.getnframes()
            width = wav.getsampwidth()
    except (wave.Error, EOFError) as exc:
        raise ContractError(
            f"episode {episode.episode_id}: audio file is not a readable WAV"
        ) from exc
    actual_duration_s = frame_count / sample_rate_hz
    if sample_rate_hz != episode.sample_rate_hz or channels != episode.channels:
        raise ContractError(
            f"episode {episode.episode_id}: manifest audio format does not match WAV header"
        )
    if abs(actual_duration_s - episode.duration_s) > 1 / sample_rate_hz:
        raise ContractError(
            f"episode {episode.episode_id}: manifest duration does not match WAV sample count"
        )
    return frame_count, width


def load_manifest(
    path: Path, audio_root: Path | None = None, *, check_split: bool = True
) -> list[EpisodeRecord]:
    records: list[EpisodeRecord] = []
    seen_ids: set[str] = set()
    person_splits: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            if not line.strip():
                continue
            try:
                raw_record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
            record = parse_episode_record(raw_record, line_number)
            if record.episode_id in seen_ids:
                raise ContractError(
                    f"line {line_number}: duplicate episode_id '{record.episode_id}'"
                )
            seen_ids.add(record.episode_id)
            for person_id in record.person_ids:
                previous_split = person_splits.setdefault(person_id, record.split)
                if check_split and previous_split != record.split:
                    raise ContractError(
                        f"line {line_number}: person_id '{person_id}' occurs in both "
                        f"'{previous_split}' and '{record.split}' splits"
                    )
            if audio_root is not None:
                validate_episode_audio(record, audio_root)
            records.append(record)
    if not records:
        raise ContractError("manifest contains no episode records")
    return records


def load_intervals(
    path: Path, episodes: list[EpisodeRecord], *, allow_empty: bool = False
) -> list[IntervalRecord]:
    episode_by_id = {episode.episode_id: episode for episode in episodes}
    records: list[IntervalRecord] = []
    with path.open("r", encoding="utf-8") as intervals_file:
        for line_number, line in enumerate(intervals_file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise ContractError(f"line {line_number}: interval must be a JSON object")
            episode_id = value.get("episode_id")
            if episode_id not in episode_by_id:
                raise ContractError(f"line {line_number}: unknown episode_id '{episode_id}'")
            record = parse_interval_record(
                value,
                line_number,
                episode_by_id[episode_id].duration_s,
            )
            speaker_slots = episode_by_id[record.episode_id].speaker_slots
            if record.speaker_id is not None and record.speaker_id not in speaker_slots:
                raise ContractError(
                    f"line {line_number}: speaker_id '{record.speaker_id}' is not in episode speaker slots"
                )
            records.append(record)
    if not records and not allow_empty:
        raise ContractError("interval file contains no records")
    return records


def load_uem(path: Path, episodes: list[EpisodeRecord]) -> list[tuple[str, float, float]]:
    episode_by_id = {episode.episode_id: episode for episode in episodes}
    regions: list[tuple[str, float, float]] = []
    with path.open("r", encoding="utf-8") as uem_file:
        for line_number, line in enumerate(uem_file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise ContractError(f"line {line_number}: UEM record must be an object")
            episode_id = value.get("episode_id")
            if episode_id not in episode_by_id:
                raise ContractError(f"line {line_number}: unknown episode_id '{episode_id}'")
            start_s = value.get("start_s")
            end_s = value.get("end_s")
            if any(
                isinstance(point, bool) or not isinstance(point, (int, float))
                for point in (start_s, end_s)
            ):
                raise ContractError(f"line {line_number}: UEM endpoints must be numeric seconds")
            start_s = float(cast(int | float, start_s))
            end_s = float(cast(int | float, end_s))
            if (
                not math.isfinite(start_s)
                or not math.isfinite(end_s)
                or start_s < 0
                or end_s <= start_s
            ):
                raise ContractError(f"line {line_number}: UEM must satisfy 0 <= start_s < end_s")
            if end_s > episode_by_id[episode_id].duration_s:
                raise ContractError(f"line {line_number}: UEM end exceeds episode duration")
            regions.append((episode_id, start_s, end_s))
    if not regions:
        raise ContractError("UEM file contains no regions")
    return regions


def validate_run_metadata(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as metadata_file:
        value = json.load(metadata_file)
    if not isinstance(value, dict):
        raise ContractError("run metadata must be a JSON object")
    required = {
        "schema_version",
        "run_id",
        "status",
        "created_at",
        "git_revision",
        "config",
        "environment",
        "input_hashes",
        "artifacts",
    }
    missing = sorted(required - value.keys())
    if missing:
        raise ContractError(f"run metadata missing required fields: {', '.join(missing)}")
    if value["schema_version"] != 1:
        raise ContractError("run metadata schema_version must be 1")
    if not isinstance(value["run_id"], str) or not value["run_id"].strip():
        raise ContractError("run_id must be a non-empty string")
    if not isinstance(value["status"], str) or value["status"] not in {"complete", "failed"}:
        raise ContractError("status must be 'complete' or 'failed'")
    if value["status"] == "failed" and not value.get("failure_reason"):
        raise ContractError("failed runs require failure_reason")
    if not isinstance(value["git_revision"], str) or not value["git_revision"].strip():
        raise ContractError("git_revision must be a non-empty string")
    for key in ("config", "environment", "input_hashes", "artifacts"):
        if not isinstance(value[key], dict):
            raise ContractError(f"{key} must be a JSON object")
    try:
        timestamp = datetime.fromisoformat(value["created_at"])
    except (TypeError, ValueError) as exc:
        raise ContractError("created_at must be an ISO 8601 timestamp") from exc
    if timestamp.tzinfo is None:
        raise ContractError("created_at must include a timezone")
    return value


def load_words(
    path: Path, episodes: list[EpisodeRecord], *, allow_empty: bool = False
) -> list[dict[str, Any]]:
    episode_by_id = {episode.episode_id: episode for episode in episodes}
    words: list[dict[str, Any]] = []
    seen_word_ids: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8") as words_file:
        for line_number, line in enumerate(words_file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise ContractError(f"line {line_number}: word record must be an object")
            episode_id = value.get("episode_id")
            if episode_id not in episode_by_id:
                raise ContractError(f"line {line_number}: unknown episode_id '{episode_id}'")
            word_id = _require_string(value, "word_id", line_number)
            _require_string(value, "text", line_number)
            identity = (episode_id, word_id)
            if identity in seen_word_ids:
                raise ContractError(f"line {line_number}: duplicate word_id '{word_id}'")
            seen_word_ids.add(identity)
            status = value.get("alignment_status")
            if not isinstance(status, str) or status not in {
                "aligned",
                "failed",
                "fallback",
                "pending",
            }:
                raise ContractError(f"line {line_number}: unsupported alignment_status")
            start_s = value.get("start_s")
            end_s = value.get("end_s")
            if start_s is None or end_s is None:
                if start_s is not None or end_s is not None or status not in {"failed", "pending"}:
                    raise ContractError(
                        f"line {line_number}: missing timestamps require failed or pending alignment"
                    )
            else:
                if any(
                    isinstance(point, bool) or not isinstance(point, (int, float))
                    for point in (start_s, end_s)
                ):
                    raise ContractError(
                        f"line {line_number}: word endpoints must be numeric seconds"
                    )
                start_s = float(cast(int | float, start_s))
                end_s = float(cast(int | float, end_s))
                if (
                    not math.isfinite(start_s)
                    or not math.isfinite(end_s)
                    or start_s < 0
                    or end_s <= start_s
                    or end_s > episode_by_id[episode_id].duration_s
                ):
                    raise ContractError(f"line {line_number}: invalid word interval")
            slot = value.get("speaker_slot")
            if slot is not None and (
                not isinstance(slot, str) or slot not in episode_by_id[episode_id].speaker_slots
            ):
                raise ContractError(f"line {line_number}: unknown speaker_slot '{slot}'")
            provenance = value.get("provenance")
            if provenance is not None and (
                not isinstance(provenance, str) or provenance not in _PROVENANCE
            ):
                raise ContractError(f"line {line_number}: unsupported provenance value")
            words.append(value)
    if not words and not allow_empty:
        raise ContractError("word file contains no records")
    return words
