"""Offline draft generation with independent model loading stages."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from qwen3_asr_diarization.annotations import AnnotationStore, export_revision
from qwen3_asr_diarization.contracts import ContractError, EpisodeRecord, IntervalRecord
from qwen3_asr_diarization.grid import SAMPLE_RATE
from qwen3_asr_diarization.model_adapters import (
    ASR,
    AlignedWord,
    Aligner,
    AudioBlock,
    Diarization,
    Diarizer,
    SpeakerTurn,
    Transcript,
    wav_blocks,
)


@contextmanager
def _publication(destination: Path) -> Iterator[Path]:
    if destination.exists():
        raise ContractError(f"output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".teacher-", dir=destination.parent) as temporary:
        yield Path(temporary)
        (Path(temporary) / "bundle").rename(destination)


def _transcribe(wav: Path, factory: Callable[[], ASR]) -> tuple[str, list[dict[str, Any]]]:
    asr = factory()
    blocks = []
    for block in wav_blocks(wav):
        result = asr.transcribe(block)
        blocks.append(
            {
                "offset_sample": block.offset_sample,
                "sample_count": len(block.samples),
                "raw_text": result.raw_text,
                "text": result.text,
                "token_ids": result.token_ids,
                "encoder_calls": result.encoder_calls,
            }
        )
    return asr.revision, blocks


def _align(
    wav: Path, blocks: list[dict[str, Any]], factory: Callable[[], Aligner], episode_id: str
) -> tuple[str, list[dict[str, Any]]]:
    aligner = factory()
    words: list[dict[str, Any]] = []
    for block, transcript in zip(wav_blocks(wav), blocks, strict=True):
        for word in aligner.align(block, transcript["text"]):
            words.append(
                {
                    "episode_id": episode_id,
                    "word_id": f"asr-{len(words) + 1}",
                    "text": word.text,
                    "start_s": word.start_s,
                    "end_s": word.end_s,
                    "alignment_status": "failed" if word.failure else "aligned",
                    "alignment_failure": word.failure,
                    "text_source": "teacher",
                    "timing_source": "aligner" if word.start_s is not None else None,
                    "provenance": "teacher",
                }
            )
    return aligner.revision, words


def _diarize(
    wav: Path, sample_count: int, factory: Callable[[], Diarizer]
) -> tuple[str, Diarization]:
    diarizer = factory()
    return diarizer.revision, diarizer.diarize(wav, sample_count)


def write_teacher_draft(
    episode: EpisodeRecord,
    wav: Path,
    destination: Path,
    *,
    asr: Callable[[], ASR],
    aligner: Callable[[], Aligner],
    diarizer: Callable[[], Diarizer],
    configuration: dict[str, Any],
    report_stage: Callable[[str, float | None], None] | None = None,
) -> None:
    """Generate an A07-compatible draft. Publish it only after every stage succeeds."""
    sample_count = round(episode.duration_s * SAMPLE_RATE)
    stage_seconds: dict[str, float] = {}

    @contextmanager
    def stage(name: str) -> Iterator[None]:
        if report_stage is not None:
            report_stage(name, None)
        started = perf_counter()
        yield
        elapsed = perf_counter() - started
        stage_seconds[name] = elapsed
        if report_stage is not None:
            report_stage(name, elapsed)

    with _publication(destination) as temporary:
        with stage("diarization"):
            diar_revision, diar = _diarize(wav, sample_count, diarizer)
        with stage("asr"):
            asr_revision, blocks = _transcribe(wav, asr)
        with stage("alignment"):
            align_revision, words = _align(wav, blocks, aligner, episode.episode_id)
        slots = sorted({turn.speaker_slot for turn in diar.turns} - set(episode.speaker_map))
        episode = replace(episode, draft_speaker_slots=tuple(slots))
        intervals = [
            IntervalRecord(
                episode.episode_id,
                turn.start_s,
                turn.end_s,
                turn.speaker_slot,
                "speech",
                provenance="teacher",
            )
            for turn in diar.turns
        ]
        snapshot = AnnotationStore(temporary / "editor.sqlite").import_draft(
            episode, intervals, words
        )
        bundle = temporary / "bundle"
        export_revision(snapshot, bundle)
        metadata = {
            "schema_version": 1,
            "status": "draft",
            "episode_id": episode.episode_id,
            "audio_sha256": episode.audio_sha256,
            "split": episode.split,
            "models": {"asr": asr_revision, "aligner": align_revision, "diarizer": diar_revision},
            "configuration": configuration,
            "stage_seconds": stage_seconds,
        }
        for filename, contents in (
            ("teacher_metadata.json", metadata),
            ("asr_blocks.json", blocks),
            (
                "speaker_probabilities.json",
                {
                    "frame_ms": 80,
                    "slots": ["SPK0", "SPK1", "SPK2", "SPK3"],
                    "frames": diar.probabilities,
                },
            ),
        ):
            (bundle / filename).write_text(
                json.dumps(contents, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
            )


def write_diarization_labels(
    episode: EpisodeRecord,
    wav: Path,
    destination: Path,
    *,
    diarizer: Callable[[], Diarizer],
    configuration: dict[str, Any],
    report_stage: Callable[[str, float | None], None] | None = None,
) -> None:
    """Write Sortformer intervals in the training label format, without ASR or alignment."""
    if destination.exists():
        raise ContractError(f"output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sample_count = round(episode.duration_s * SAMPLE_RATE)
    started = perf_counter()
    if report_stage is not None:
        report_stage("diarization", None)
    diar_revision, diar = _diarize(wav, sample_count, diarizer)
    diarization_seconds = perf_counter() - started
    if report_stage is not None:
        report_stage("diarization", diarization_seconds)
    if not diar.turns:
        raise ContractError("Sortformer returned no speech turns; no training labels were written")
    if any(
        not (0 <= turn.start_s < turn.end_s <= episode.duration_s)
        or not turn.speaker_slot
        or any(char.isspace() for char in turn.speaker_slot)
        for turn in diar.turns
    ):
        raise ContractError("Sortformer returned an invalid speaker interval")

    speaker_slots = tuple(sorted({turn.speaker_slot for turn in diar.turns}))
    draft_episode = replace(
        episode,
        draft_speaker_slots=tuple(
            slot for slot in speaker_slots if slot not in episode.speaker_map
        ),
    )
    intervals = [
        {
            "episode_id": episode.episode_id,
            "turn_id": f"sortformer-{index}",
            "start_s": turn.start_s,
            "end_s": turn.end_s,
            "speaker_id": turn.speaker_slot,
            "kind": "speech",
            "timing_source": "teacher",
            "provenance": "teacher",
        }
        for index, turn in enumerate(diar.turns, start=1)
    ]
    metadata = {
        "schema_version": 1,
        "status": "training-labels",
        "mode": "sortformer-only",
        "episode_id": episode.episode_id,
        "audio_sha256": episode.audio_sha256,
        "split": episode.split,
        "models": {"asr": None, "aligner": None, "diarizer": diar_revision},
        "configuration": configuration,
        "stage_seconds": {"diarization": diarization_seconds},
    }
    with TemporaryDirectory(prefix=".teacher-labels-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "draft"
        staged.mkdir()
        manifest_line = (
            json.dumps(asdict(draft_episode), ensure_ascii=False, allow_nan=False) + "\n"
        )
        labels = "".join(
            json.dumps(interval, ensure_ascii=False, allow_nan=False) + "\n"
            for interval in intervals
        )
        (staged / "manifest.jsonl").write_text(manifest_line, encoding="utf-8")
        (staged / "labels.jsonl").write_text(labels, encoding="utf-8")
        # Keep the established teacher-draft training path usable by older dashboard code.
        (staged / "transcript.jsonl").write_text(labels, encoding="utf-8")
        (staged / "diar.rttm").write_text(
            "".join(
                f"SPEAKER {episode.episode_id} 1 {turn.start_s:.8f} "
                f"{turn.end_s - turn.start_s:.8f} <NA> <NA> {turn.speaker_slot} <NA> <NA>\n"
                for turn in diar.turns
            ),
            encoding="utf-8",
        )
        (staged / "teacher_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (staged / "speaker_probabilities.json").write_text(
            json.dumps(
                {
                    "frame_ms": 80,
                    "slots": ["SPK0", "SPK1", "SPK2", "SPK3"],
                    "frames": diar.probabilities,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        staged.rename(destination)


class FixtureTeacher:
    """Produce known answers for the repository audio fixture only."""

    revision = "synthetic-fixture-v1"
    audio_hash = "a7c7c6ab1edb5e5252370be220413272b9bb2c6ea5e53a82206c89b135bd9ee0"

    def transcribe(self, block: AudioBlock, feature_layers: Sequence[int] = ()) -> Transcript:
        return Transcript("iya betul ya", "iya betul ya")

    def align(self, block: AudioBlock, text: str) -> list[AlignedWord]:
        return [
            AlignedWord("iya", 2, 2.39),
            AlignedWord("betul", 3.81, 4.44),
            AlignedWord("ya", 12, 12.37),
        ]

    def diarize(self, wav: Path, sample_count: int) -> Diarization:
        return Diarization(
            (
                SpeakerTurn(2, 4.13, "SPK0"),
                SpeakerTurn(3.81, 4.44, "SPK1"),
                SpeakerTurn(12, 12.37, "SPK2"),
            )
        )
