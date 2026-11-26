"""Local annotation snapshots and optimistic autosave over SQLite."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from qwen3_asr_diarization.contracts import ContractError, EpisodeRecord, IntervalRecord
from qwen3_asr_diarization.grid import SAMPLE_RATE

Record = dict[str, Any]
PASSES = ("diarization", "transcript")


class RevisionConflict(ContractError):
    def __init__(self, base_revision: int, current_revision: int) -> None:
        self.current_revision = current_revision
        super().__init__(
            f"base revision {base_revision} is stale; current revision {current_revision}"
        )


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _bounds(record: Record, length: int) -> tuple[int, int]:
    if not isinstance(record, dict):
        raise ContractError("expected a range object")
    start, end = record.get("start_sample"), record.get("end_sample")
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= length:
        raise ContractError("expected integer samples satisfying 0 <= start < end <= WAV length")
    return start, end


def _samples(seconds: float) -> int:
    return round(seconds * SAMPLE_RATE)


def _indexed(records: list[Record], field: str) -> dict[str, Record]:
    if not isinstance(records, list):
        raise ContractError(f"expected a list of records with {field}")
    indexed = {}
    for record in records:
        if not isinstance(record, dict):
            raise ContractError(f"expected an object with {field}")
        identifier = record.get(field)
        if not isinstance(identifier, str) or not identifier.strip() or identifier in indexed:
            raise ContractError(f"{field} must be nonempty and unique: {identifier!r}")
        indexed[identifier] = record
    return indexed


def _validate_draft(body: Record, episode: Record) -> None:
    length = episode["sample_count"]
    turns = _indexed(body["turns"], "turn_id")
    words = _indexed(body["words"], "word_id")
    for turn in turns.values():
        _bounds(turn, length)
        speaker = turn.get("speaker_id")
        if not isinstance(speaker, str) or speaker not in (
            *episode["speaker_map"],
            *episode.get("draft_speaker_slots", []),
        ):
            raise ContractError(f"unknown speaker: {speaker}")
        if turn.get("kind") not in ("speech", "overlap") or not isinstance(turn.get("text"), str):
            raise ContractError("turn kind must be speech or overlap, with text as a string")
    for word in words.values():
        if not isinstance(word.get("text"), str) or not word["text"].strip():
            raise ContractError("word text must be a nonempty string")
        parent = word.get("turn_id")
        if parent is not None and (not isinstance(parent, str) or parent not in turns):
            raise ContractError(f"word {word['word_id']} refers to an unknown turn")
        if (word.get("start_sample"), word.get("end_sample")) != (None, None):
            start, end = _bounds(word, length)
            if parent is not None:
                left, right = _bounds(turns[parent], length)
                if not left <= start < end <= right:
                    word["needs_review"] = True
        if parent is None:
            word["needs_review"] = True
        if type(word.get("ordinal")) is not int or word["ordinal"] < 0:
            raise ContractError("word ordinal must be a nonnegative integer")
    ranges = body["reviewed_ranges"]
    if not isinstance(ranges, dict) or set(ranges) != set(PASSES):
        raise ContractError("reviewed_ranges must contain diarization and transcript ranges")
    for name in PASSES:
        if not isinstance(ranges[name], list):
            raise ContractError(f"{name} review ranges must be a list")
        for region in ranges[name]:
            _bounds(region, length)


def _make_draft(
    episode: EpisodeRecord,
    intervals: Iterable[IntervalRecord],
    words: Iterable[Record],
    uem: Iterable[tuple[str, float, float]],
) -> Record:
    turns: list[Record] = [
        {
            "turn_id": turn.turn_id or f"turn-{index}",
            "speaker_id": turn.speaker_id,
            "kind": turn.kind,
            "start_sample": _samples(turn.start_s),
            "end_sample": _samples(turn.end_s),
            "text": turn.text or "",
            "timing_source": turn.timing_source or turn.provenance or "teacher",
            "text_source": turn.text_source or turn.provenance or "teacher",
        }
        for index, turn in enumerate(intervals, start=1)
        if turn.episode_id == episode.episode_id and turn.kind != "silence"
    ]
    draft_words = []
    assigned_text: dict[str, list[str]] = {}
    for ordinal, word in enumerate(words):
        if word["episode_id"] != episode.episode_id:
            continue
        start = _samples(word["start_s"]) if word["start_s"] is not None else None
        end = _samples(word["end_s"]) if word["end_s"] is not None else None
        parent = word.get("turn_id")
        if start is not None and end is not None and parent is None:
            overlaps = [
                max(0, min(end, turn["end_sample"]) - max(start, turn["start_sample"]))
                for turn in turns
            ]
            best = max(overlaps, default=0)
            if best and overlaps.count(best) == 1:
                parent = turns[overlaps.index(best)]["turn_id"]
        timing_source = None
        if start is not None:
            timing_source = word.get("timing_source") or (
                "human" if word.get("provenance") == "human" else "aligner"
            )
        draft_words.append(
            {
                "word_id": word["word_id"],
                "turn_id": parent,
                "ordinal": ordinal,
                "text": word["text"],
                "start_sample": start,
                "end_sample": end,
                "timing_source": timing_source,
                "text_source": word.get("text_source") or word.get("provenance") or "imported",
                "needs_review": parent is None
                or word["alignment_status"] != "aligned"
                or word.get("needs_review", False),
                "alignment_status": word["alignment_status"],
                **(
                    {"alignment_failure": word["alignment_failure"]}
                    if word.get("alignment_failure")
                    else {}
                ),
            }
        )
        if isinstance(parent, str):
            assigned_text.setdefault(parent, []).append(word["text"])
    for turn in turns:
        if not turn["text"] and turn["turn_id"] in assigned_text:
            turn["text"] = " ".join(assigned_text[turn["turn_id"]])
            turn["text_source"] = "imported"
    return {
        "turns": turns,
        "words": draft_words,
        "uem": [
            {"start_sample": _samples(start), "end_sample": _samples(end)}
            for episode_id, start, end in uem
            if episode_id == episode.episode_id
        ]
        or [{"start_sample": 0, "end_sample": _samples(episode.duration_s)}],
        "reviewed_ranges": {name: [] for name in PASSES},
    }


class AnnotationStore:
    """Persist an immutable snapshot per edit, with one active revision per episode."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with self._database() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY, metadata TEXT NOT NULL, source_hash TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS revisions (
                    episode_id TEXT NOT NULL REFERENCES episodes,
                    revision INTEGER NOT NULL,
                    operation_id TEXT NOT NULL,
                    request TEXT NOT NULL,
                    author TEXT NOT NULL,
                    saved_at TEXT NOT NULL,
                    finalized INTEGER NOT NULL,
                    document TEXT NOT NULL,
                    PRIMARY KEY (episode_id, revision),
                    UNIQUE (episode_id, operation_id)
                );
            """)

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    @staticmethod
    def _read(db: sqlite3.Connection, episode_id: str, revision: int | None = None) -> Record:
        row = db.execute(
            """
            SELECT metadata, revision, document, finalized, author, saved_at
            FROM episodes JOIN revisions USING (episode_id)
            WHERE episode_id = ? AND (? IS NULL OR revision = ?)
            ORDER BY revision DESC LIMIT 1
            """,
            (episode_id, revision, revision),
        ).fetchone()
        if row is None:
            raise ContractError(f"unknown episode or revision: {episode_id} / {revision}")
        return {
            "episode": json.loads(row["metadata"]),
            "revision": row["revision"],
            "finalized": bool(row["finalized"]),
            "author": row["author"],
            "saved_at": row["saved_at"],
            **json.loads(row["document"]),
        }

    def read(self, episode_id: str, revision: int | None = None) -> Record:
        with self._database() as db:
            return self._read(db, episode_id, revision)

    def import_draft(
        self,
        episode: EpisodeRecord,
        intervals: Iterable[IntervalRecord],
        words: Iterable[Record] = (),
        uem: Iterable[tuple[str, float, float]] = (),
    ) -> Record:
        if episode.sample_rate_hz != SAMPLE_RATE or episode.channels != 1:
            raise ContractError("annotations require mono WAV at 16 kHz")
        metadata = {**asdict(episode), "sample_count": _samples(episode.duration_s)}
        if not episode.draft_speaker_slots:
            metadata.pop("draft_speaker_slots")
        for token in (episode.episode_id, *episode.speaker_slots):
            if any(char.isspace() for char in token) or token.startswith("#"):
                raise ContractError("episode and speaker IDs must be valid RTTM/UEM tokens")
        body = _make_draft(episode, intervals, words, uem)
        _validate_draft(body, metadata)
        for region in body["uem"]:
            _bounds(region, metadata["sample_count"])
        source_hash = hashlib.sha256(_json([metadata, body]).encode()).hexdigest()

        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT source_hash FROM episodes WHERE episode_id = ?", (episode.episode_id,)
            ).fetchone()
            if row is not None:
                if row["source_hash"] != source_hash:
                    raise ContractError("episode is already imported with different source data")
                return self._read(db, episode.episode_id)
            db.execute(
                "INSERT INTO episodes VALUES (?, ?, ?)",
                (episode.episode_id, _json(metadata), source_hash),
            )
            self._write(db, episode.episode_id, 1, "", "", "import", False, body)
            return self._read(db, episode.episode_id)

    @staticmethod
    def _write(
        db: sqlite3.Connection,
        episode_id: str,
        revision: int,
        operation_id: str,
        request: str,
        author: str,
        finalized: bool,
        body: Record,
    ) -> None:
        db.execute(
            "INSERT INTO revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                episode_id,
                revision,
                operation_id,
                request,
                author,
                datetime.now(UTC).isoformat(),
                int(finalized),
                _json(body),
            ),
        )

    def autosave(
        self,
        episode_id: str,
        *,
        base_revision: int,
        operation_id: str,
        author: str,
        turns: list[Record],
        words: list[Record],
        reviewed_ranges: Mapping[str, list[Record]] | None = None,
        finalize: bool = False,
    ) -> Record:
        """Save the editor's document. A replay returns the original acknowledgement."""
        if not operation_id.strip() or not author.strip():
            raise ContractError("operation_id and author are required")
        request = hashlib.sha256(
            _json([base_revision, author, turns, words, reviewed_ranges, finalize]).encode()
        ).hexdigest()
        with self._database() as db:
            db.execute("BEGIN IMMEDIATE")
            current = self._read(db, episode_id)
            duplicate = db.execute(
                "SELECT revision, request FROM revisions WHERE episode_id = ? AND operation_id = ?",
                (episode_id, operation_id),
            ).fetchone()
            if duplicate is not None:
                if duplicate["request"] != request:
                    raise ContractError("operation_id already belongs to a different save")
                return self._read(db, episode_id, duplicate["revision"])
            if current["revision"] != base_revision:
                raise RevisionConflict(base_revision, current["revision"])

            body = {
                "turns": [dict(turn) for turn in _indexed(turns, "turn_id").values()],
                "words": [dict(word) for word in _indexed(words, "word_id").values()],
                "uem": current["uem"],
                "reviewed_ranges": (
                    reviewed_ranges
                    if reviewed_ranges is not None
                    else {name: [] for name in PASSES}
                    if current["finalized"]
                    else current["reviewed_ranges"]
                ),
            }
            _validate_draft(body, current["episode"])
            _preserve_provenance(body, current)
            if finalize:
                if any(
                    turn["speaker_id"] not in current["episode"]["speaker_map"]
                    for turn in body["turns"]
                ):
                    raise ContractError("resolve teacher-only speaker slots before finalizing")
                _check_finalization(body, current["episode"]["sample_count"])
            revision = base_revision + 1
            self._write(db, episode_id, revision, operation_id, request, author, finalize, body)
            return self._read(db, episode_id, revision)


def _preserve_provenance(body: Record, previous: Record) -> None:
    for group, field in (("turns", "turn_id"), ("words", "word_id")):
        old_records = _indexed(previous[group], field)
        for identifier, record in _indexed(body[group], field).items():
            old = old_records.get(identifier, {})
            old_bounds = (old.get("start_sample"), old.get("end_sample"))
            new_bounds = (record.get("start_sample"), record.get("end_sample"))
            record["timing_source"] = (
                old.get("timing_source")
                if old_bounds == new_bounds
                else None
                if new_bounds == (None, None)
                else "human"
            )
            record["text_source"] = (
                old.get("text_source") if old.get("text") == record["text"] else "human"
            )
            if group == "words":
                changed_text = old.get("text") != record["text"]
                if old_bounds != new_bounds:
                    record["alignment_status"] = (
                        "pending" if new_bounds == (None, None) else "aligned"
                    )
                else:
                    record["alignment_status"] = old.get("alignment_status", "pending")
                    if changed_text:
                        record["needs_review"] = True


def _check_finalization(body: Record, length: int) -> None:
    if any(word.get("turn_id") is None or word.get("needs_review") for word in body["words"]):
        raise ContractError("resolve pending word reviews before finalizing")
    for name in PASSES:
        covered = 0
        for start, end in sorted(
            _bounds(region, length) for region in body["reviewed_ranges"][name]
        ):
            if start > covered:
                break
            covered = max(covered, end)
        if covered != length:
            raise ContractError(f"{name} review must cover the entire episode")


def export_revision(snapshot: Record, destination: Path) -> None:
    """Publish all files from the supplied snapshot in a new directory."""
    if destination.exists():
        raise ContractError(f"export directory already exists: {destination}")
    episode = snapshot["episode"]
    episode_id = episode["episode_id"]
    turns = sorted(
        snapshot["turns"],
        key=lambda turn: (turn["start_sample"], turn["end_sample"], turn["turn_id"]),
    )
    transcript = [
        {
            **turn,
            "episode_id": episode_id,
            "start_s": turn["start_sample"] / SAMPLE_RATE,
            "end_s": turn["end_sample"] / SAMPLE_RATE,
            "provenance": turn["text_source"],
        }
        for turn in turns
    ]
    segments = [
        {
            "session_id": episode_id,
            "speaker": turn["speaker_id"],
            "start_time": turn["start_s"],
            "end_time": turn["end_s"],
            "words": turn["text"],
        }
        for turn in transcript
    ]
    speaker_by_turn = {turn["turn_id"]: turn["speaker_id"] for turn in turns}
    words = [
        {
            **word,
            "episode_id": episode_id,
            "speaker_slot": speaker_by_turn.get(word["turn_id"]),
            "start_s": word["start_sample"] / SAMPLE_RATE
            if word["start_sample"] is not None
            else None,
            "end_s": word["end_sample"] / SAMPLE_RATE if word["end_sample"] is not None else None,
            "provenance": word["text_source"],
        }
        for word in sorted(snapshot["words"], key=lambda word: word["ordinal"])
    ]
    files = {
        "diar.rttm": "".join(
            f"SPEAKER {episode_id} 1 {turn['start_s']:.8f} "
            f"{(turn['end_sample'] - turn['start_sample']) / SAMPLE_RATE:.8f} "
            f"<NA> <NA> {turn['speaker_id']} <NA> <NA>\n"
            for turn in transcript
        ),
        "score.uem": "".join(
            f"{episode_id} 1 {region['start_sample'] / SAMPLE_RATE:.8f} "
            f"{region['end_sample'] / SAMPLE_RATE:.8f}\n"
            for region in snapshot["uem"]
        ),
        "uem.jsonl": "".join(
            _json(
                {
                    "episode_id": episode_id,
                    "start_s": region["start_sample"] / SAMPLE_RATE,
                    "end_s": region["end_sample"] / SAMPLE_RATE,
                }
            )
            + "\n"
            for region in snapshot["uem"]
        ),
        "transcript.jsonl": "".join(_json(turn) + "\n" for turn in transcript),
        "transcript.seglst.json": _json(segments) + "\n",
        "words.jsonl": "".join(_json(word) + "\n" for word in words),
        "manifest.jsonl": _json(
            {
                **episode,
                "annotation_revision": snapshot["revision"],
                "finalized": snapshot["finalized"],
                "rttm_path": "diar.rttm",
                "uem_path": "uem.jsonl",
                "transcript_path": "transcript.jsonl",
                "words_path": "words.jsonl",
                "seglst_path": "transcript.seglst.json",
            }
        )
        + "\n",
    }
    with TemporaryDirectory(prefix=".annotation-", dir=destination.parent) as temporary:
        root = Path(temporary) / "bundle"
        root.mkdir()
        for filename, contents in files.items():
            (root / filename).write_text(contents, encoding="utf-8", newline="\n")
        root.rename(destination)
