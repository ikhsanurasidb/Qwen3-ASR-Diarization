"""Normalize local audio and audit proposed episode splits."""

from __future__ import annotations

import subprocess
import tempfile
import wave
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from qwen3_asr_diarization.contracts import ContractError, EpisodeRecord, sha256_file


@dataclass(frozen=True)
class AudioReceipt:
    audio_path: str
    source_sha256: str
    audio_sha256: str
    sample_rate_hz: int
    channels: int
    sample_count: int
    duration_s: float
    reused: bool


def ingest_audio(source: Path, audio_root: Path) -> AudioReceipt:
    """Convert the first audio stream and store it under its normalized WAV hash."""
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ContractError("audio source must be a local file")
    source_hash = sha256_file(source)
    audio_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ingest-", dir=audio_root) as temporary:
        converted = Path(temporary) / "audio.wav"
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-protocol_whitelist",
                "file",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-map_metadata",
                "-1",
                "-fflags",
                "+bitexact",
                "-c:a",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(converted),
            ],
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
        )
        if result.returncode:
            raise ContractError(f"FFmpeg conversion failed: {result.stderr.strip()}")
        with wave.open(str(converted), "rb") as wav:
            rate, channels = wav.getframerate(), wav.getnchannels()
            count = wav.getnframes()
            if (rate, channels, wav.getsampwidth()) != (16000, 1, 2) or count <= 0:
                raise ContractError("conversion must produce non-empty PCM16 mono 16 kHz WAV")
        digest = sha256_file(converted)
        destination = audio_root / f"{digest}.wav"
        # A hard link publishes a complete file without replacing an existing one.
        try:
            destination.hardlink_to(converted)
            reused = False
        except FileExistsError:
            if destination.is_symlink() or sha256_file(destination) != digest:
                raise ContractError(f"existing WAV does not match its content hash: {destination}")
            reused = True
    return AudioReceipt(
        destination.name, source_hash, digest, rate, channels, count, count / rate, reused
    )


def audit_split(episodes: list[EpisodeRecord]) -> tuple[dict[str, object], bool]:
    """Report connected components and split intersections before locking a manifest."""
    by_id = {episode.episode_id: episode for episode in episodes}
    people: dict[str, list[str]] = defaultdict(list)
    hashes: dict[str, list[str]] = defaultdict(list)
    splits: dict[str, list[EpisodeRecord]] = {split: [] for split in ("train", "dev", "test")}
    for episode in episodes:
        splits[episode.split].append(episode)
        hashes[episode.audio_sha256].append(episode.episode_id)
        for person in episode.person_ids:
            people[person].append(episode.episode_id)

    visited: set[str] = set()
    expanded_people: set[str] = set()
    components = []
    for episode_id in sorted(by_id):
        if episode_id in visited:
            continue
        pending = [episode_id]
        members = []
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            members.append(current)
            for person in by_id[current].person_ids:
                if person not in expanded_people:
                    expanded_people.add(person)
                    pending.extend(people[person])
        components.append(
            {
                "episode_ids": sorted(members),
                "splits": sorted({by_id[member].split for member in members}),
                "duration_s": sum(by_id[member].duration_s for member in sorted(members)),
            }
        )

    intersections = {}
    for left, right in combinations(splits, 2):
        left_people = {person for episode in splits[left] for person in episode.person_ids}
        right_people = {person for episode in splits[right] for person in episode.person_ids}
        intersections[f"{left}/{right}"] = sorted(left_people & right_people)

    duplicates = {digest: sorted(ids) for digest, ids in sorted(hashes.items()) if len(ids) > 1}
    report: dict[str, object] = {
        "splits": {
            name: {
                "episode_count": len(records),
                "duration_s": sum(episode.duration_s for episode in records),
            }
            for name, records in splits.items()
        },
        "components": components,
        "person_intersections": intersections,
        "duplicate_audio": duplicates,
    }
    return report, not (any(intersections.values()) or duplicates)
