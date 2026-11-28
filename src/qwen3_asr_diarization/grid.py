"""Sample-based target grid and episode windows for mono 16 kHz WAV."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from qwen3_asr_diarization.contracts import ContractError, EpisodeRecord, IntervalRecord

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 1_280
TRAIN_SAMPLES = 60 * SAMPLE_RATE
STRIDE_SAMPLES = 30 * SAMPLE_RATE


@dataclass(frozen=True)
class Frame:
    start_sample: int
    end_sample: int

    @property
    def valid_samples(self) -> int:
        return self.end_sample - self.start_sample


@dataclass(frozen=True)
class TrainingWindow:
    episode_id: str
    audio_path: str
    offset_sample: int
    valid_samples: int
    speaker_slots: tuple[str | None, ...]
    targets: tuple[tuple[int, ...], ...]
    mask: tuple[bool, ...]


def overlap_samples(a: Frame, b: Frame) -> int:
    return max(0, min(a.end_sample, b.end_sample) - max(a.start_sample, b.start_sample))


def episode_frames(sample_count: int) -> Iterator[Frame]:
    """Emit the global evaluation grid once, clipping the last frame to the WAV."""
    if sample_count < 0:
        raise ValueError("sample_count must be nonnegative")
    for start in range(0, sample_count, FRAME_SAMPLES):
        yield Frame(start, min(start + FRAME_SAMPLES, sample_count))


def _merge_activity(
    episode: EpisodeRecord, intervals: Iterable[IntervalRecord], sample_count: int
) -> dict[str, list[Frame]]:
    by_speaker: dict[str, list[Frame]] = defaultdict(list)
    for interval in intervals:
        if interval.episode_id != episode.episode_id or interval.kind == "silence":
            continue
        speaker = interval.speaker_id
        if speaker is None or speaker not in episode.speaker_slots:
            raise ContractError(f"unknown speaker in episode {episode.episode_id}: {speaker}")
        start = round(interval.start_s * SAMPLE_RATE)
        end = round(interval.end_s * SAMPLE_RATE)
        if not 0 <= start <= end <= sample_count:
            raise ContractError(f"interval outside episode {episode.episode_id}")
        if start < end:
            by_speaker[speaker].append(Frame(start, end))

    for speaker, spans in by_speaker.items():
        merged: list[Frame] = []
        for span in sorted(spans, key=lambda item: (item.start_sample, item.end_sample)):
            if merged and span.start_sample <= merged[-1].end_sample:
                merged[-1] = Frame(
                    merged[-1].start_sample, max(merged[-1].end_sample, span.end_sample)
                )
            else:
                merged.append(span)
        by_speaker[speaker] = merged
    return by_speaker


def training_windows(
    episode: EpisodeRecord,
    intervals: Iterable[IntervalRecord],
    *,
    window_samples: int = TRAIN_SAMPLES,
    stride_samples: int = STRIDE_SAMPLES,
) -> Iterator[TrainingWindow]:
    """Build independent windows and mask the padding after the valid audio.

    Windows start on 30 s block boundaries so Qwen features match the inference blocking.
    """
    if episode.split != "train" or episode.sample_rate_hz != SAMPLE_RATE or episode.channels != 1:
        raise ContractError("training windows require a train episode in mono 16 kHz format")
    if (
        window_samples <= 0
        or stride_samples <= 0
        or window_samples % STRIDE_SAMPLES
        or stride_samples % STRIDE_SAMPLES
    ):
        raise ContractError("training window and stride must be positive multiples of 30 s")
    sample_count = round(episode.duration_s * SAMPLE_RATE)
    activity = _merge_activity(episode, intervals, sample_count)
    if len(activity) > 4:
        raise ContractError(f"episode {episode.episode_id} exceeds four active speakers")

    cursors = dict.fromkeys(activity, 0)
    for offset in range(0, sample_count, stride_samples):
        valid_samples = min(window_samples, sample_count - offset)
        end = offset + valid_samples
        active: dict[str, list[Frame]] = {}
        for speaker, spans in activity.items():
            index = cursors[speaker]
            while index < len(spans) and spans[index].end_sample <= offset:
                index += 1
            cursors[speaker] = index
            window_spans = []
            while index < len(spans) and spans[index].start_sample < end:
                window_spans.append(spans[index])
                index += 1
            if window_spans:
                active[speaker] = window_spans
        ordered = sorted(
            active,
            key=lambda speaker: (
                max(offset, active[speaker][0].start_sample),
                activity[speaker][0].start_sample,
                speaker,
            ),
        )
        slots: tuple[str | None, ...] = (*ordered, *([None] * (4 - len(ordered))))
        frame_count = window_samples // FRAME_SAMPLES
        targets = [[0] * 4 for _ in range(frame_count)]
        for slot, speaker in enumerate(ordered):
            spans = active[speaker]
            index = 0
            for frame_no, local in enumerate(episode_frames(valid_samples)):
                frame = Frame(offset + local.start_sample, offset + local.end_sample)
                while index < len(spans) and spans[index].end_sample <= frame.start_sample:
                    index += 1
                speech = 0
                for span_index in range(index, len(spans)):
                    span = spans[span_index]
                    if span.start_sample >= frame.end_sample:
                        break
                    speech += overlap_samples(frame, span)
                targets[frame_no][slot] = int(2 * speech >= frame.valid_samples)
        yield TrainingWindow(
            episode.episode_id,
            episode.audio_path,
            offset,
            valid_samples,
            slots,
            tuple(tuple(target) for target in targets),
            tuple(i * FRAME_SAMPLES < valid_samples for i in range(frame_count)),
        )
