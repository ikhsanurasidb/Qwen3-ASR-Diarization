"""Run paired conditions from WAV and produce scorer-ready prediction bundles."""

from __future__ import annotations

import json
import math
import platform
import subprocess
import wave
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from qwen3_asr_diarization.attribution import Method, attribute_words
from qwen3_asr_diarization.contracts import ContractError, EpisodeRecord, sha256_file
from qwen3_asr_diarization.grid import SAMPLE_RATE, Frame, episode_frames
from qwen3_asr_diarization.model_adapters import (
    ASR,
    AlignedWord,
    AudioBlock,
    Diarization,
    SpeakerTurn,
    wav_blocks,
)
from qwen3_asr_diarization.model_runtime import load_nemo, load_qwen, load_scicom
from qwen3_asr_diarization.shared_head import StreamConfig, build_head, grid_average
from qwen3_asr_diarization.training import FixtureEncoder, TrainableDiarizer, restore_head

SLOTS = ("SPK0", "SPK1", "SPK2", "SPK3")


@dataclass(frozen=True)
class Runtime:
    device: str
    dtype: str
    fixture: bool
    qwen: Path | None = None
    qwen_revision: str = ""
    scicom: Path | None = None
    scicom_revision: str = ""
    nemo: Path | None = None
    postprocessing: Path | None = None


@dataclass(frozen=True)
class Condition:
    name: str
    checkpoint: Path | None
    threshold: float
    use_cache: bool
    untrained_variant: str | None = None

    def __post_init__(self) -> None:
        if (
            not self.name
            or not 0 <= self.threshold <= 1
            or (self.checkpoint is not None and self.untrained_variant is not None)
        ):
            raise ContractError("invalid experiment condition")


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _probability_turns(
    probabilities: list[list[float]], frames: list[Frame], threshold: float
) -> tuple[SpeakerTurn, ...]:
    turns = []
    for slot, speaker in enumerate(SLOTS):
        start = None
        for span, row in zip(frames, probabilities, strict=True):
            if row[slot] >= threshold and start is None:
                start = span.start_sample
            elif row[slot] < threshold and start is not None:
                turns.append(
                    SpeakerTurn(start / SAMPLE_RATE, span.start_sample / SAMPLE_RATE, speaker)
                )
                start = None
        if start is not None:
            turns.append(
                SpeakerTurn(start / SAMPLE_RATE, frames[-1].end_sample / SAMPLE_RATE, speaker)
            )
    return tuple(sorted(turns, key=lambda turn: (turn.start_s, turn.end_s, turn.speaker_slot)))


def _fixture_baseline(wav: Path, sample_count: int, threshold: float) -> Diarization:
    with wave.open(str(wav), "rb") as handle:
        activity = []
        for frame in episode_frames(sample_count):
            pcm = np.frombuffer(handle.readframes(frame.valid_samples), dtype="<i2")
            strength = float(np.abs(pcm.astype(np.float32)).mean() / 32768)
            activity.append([min(1.0, strength * 10), 0.0, 0.0, 0.0])
    return Diarization(
        _probability_turns(activity, list(episode_frames(sample_count)), threshold),
        tuple(tuple(row) for row in activity),
    )


def _asr_and_shared(
    wav: Path,
    encoder: ASR,
    runtime: Runtime,
    condition: Condition,
) -> tuple[list[dict[str, Any]], list[list[float]], list[dict[str, int]], list[dict[str, Any]]]:
    if condition.checkpoint:
        model, checkpoint = restore_head(
            condition.checkpoint, device=runtime.device, nemo=runtime.nemo, fixture=runtime.fixture
        )
        if checkpoint["config"]["encoder_revision"] != encoder.revision or (
            checkpoint["config"]["encoder_dtype"] != runtime.dtype
        ):
            raise ContractError("encoder revision/dtype differs from training checkpoint")
    elif condition.untrained_variant:
        torch.manual_seed(19)
        config = (
            StreamConfig(core=8, right=2, fifo=8, update=4, cache=8)
            if runtime.fixture
            else StreamConfig()
        )
        head = build_head(
            config, checkpoint=str(runtime.nemo) if runtime.nemo else None, device=runtime.device
        )
        model = TrainableDiarizer(condition.untrained_variant, head)
    else:
        model = None
    if model is not None:
        model.eval()
        layers = model.representation.layers
        stream = model.head.config
        pending = torch.empty((0, 1024), device=runtime.device)
        state = model.head.initial_state(pending, condition.use_cache)
    else:
        layers = ()

    blocks = []
    probabilities: list[list[float]] = []
    traces = []
    example: list[dict[str, Any]] = []
    with torch.inference_mode():
        for block in wav_blocks(wav):
            output = encoder.transcribe(block, layers)
            blocks.append(
                {
                    "offset_sample": block.offset_sample,
                    "sample_count": len(block.samples),
                    "raw_text": output.raw_text,
                    "text": output.text,
                    "token_ids": output.token_ids,
                    "encoder_calls": output.encoder_calls,
                    "valid_positions": output.valid_positions,
                    "valid_mel_frames": output.valid_mel_frames,
                }
            )
            if model is not None:
                features, source = model.encode_block(block, output)
                grid, mapping = grid_average(
                    features, source, block.offset_sample, block.offset_sample + len(block.samples)
                )
                if not example:
                    example = [asdict(item) for item in mapping[:16]]
                pending = torch.cat((pending, grid))
                while len(pending) >= stream.core + stream.right:
                    logits, state, trace = model.head.step(
                        pending[: stream.core],
                        pending[stream.core : stream.core + stream.right],
                        state,
                        use_cache=condition.use_cache,
                    )
                    probabilities.extend(logits.sigmoid().cpu().tolist())
                    traces.append(trace)
                    pending = pending[stream.core :]
        if model is not None:
            while len(pending):
                core = min(len(pending), stream.core)
                logits, state, trace = model.head.step(
                    pending[:core],
                    pending[core:],
                    state,
                    use_cache=condition.use_cache,
                )
                probabilities.extend(logits.sigmoid().cpu().tolist())
                traces.append(trace)
                pending = pending[core:]
    return blocks, probabilities, traces, example


def _align(
    wav: Path, episode: EpisodeRecord, blocks: list[dict[str, Any]], runtime: Runtime
) -> tuple[list[dict[str, Any]], dict[str, Frame], str]:
    aligner = None
    if not runtime.fixture:
        if runtime.scicom is None:
            raise ContractError("Scicom snapshot is required")
        aligner = load_scicom(
            runtime.scicom, runtime.scicom_revision, runtime.device, runtime.dtype
        )
    words: list[dict[str, Any]] = []
    fallback = {}
    for block, transcript in zip(wav_blocks(wav), blocks, strict=True):
        text = transcript["text"]
        aligned = aligner.align(block, text) if aligner else _fixture_alignment(block, text)
        for word in aligned:
            identity = f"word-{len(words):06d}"
            words.append(
                {
                    "episode_id": episode.episode_id,
                    "word_id": identity,
                    "text": word.text,
                    "start_s": word.start_s,
                    "end_s": word.end_s,
                    "alignment_status": "failed" if word.failure else "aligned",
                    "alignment_failure": word.failure,
                }
            )
            fallback[identity] = Frame(
                block.offset_sample, block.offset_sample + len(block.samples)
            )
    return words, fallback, aligner.revision if aligner else "synthetic-aligner-v1"


def _fixture_alignment(block: AudioBlock, text: str) -> list[AlignedWord]:
    start = block.offset_sample / SAMPLE_RATE
    end = start + block.duration_s
    words = text.split()
    return [
        AlignedWord(
            word,
            start + (end - start) * i / len(words),
            start + (end - start) * (i + 1) / len(words),
        )
        for i, word in enumerate(words)
    ]


def _outputs(
    path: Path,
    episode: EpisodeRecord,
    frames: list[Frame],
    probabilities: list[list[float]],
    turns: tuple[SpeakerTurn, ...],
    blocks: list[dict[str, Any]],
    words: list[dict[str, Any]],
    fallback: dict[str, Frame],
    condition: Condition,
    traces: list[dict[str, int]],
    mapping: list[dict[str, Any]],
) -> None:
    if len(probabilities) != len(frames) or any(
        len(row) != 4 or not all(math.isfinite(value) and 0 <= value <= 1 for value in row)
        for row in probabilities
    ):
        raise ContractError("output must cover exactly the valid four-slot grid")
    if frames[-1].end_sample != round(episode.duration_s * SAMPLE_RATE):
        raise ContractError("frame coverage disagrees with final WAV sample")

    def assign(method: Method) -> list[dict[str, Any]]:
        return attribute_words(
            words,
            probabilities,
            method=method,
            sample_count=frames[-1].end_sample,
            speaker_slots=SLOTS,
            thresholds=condition.threshold,
            fallback_spans=fallback,
        )

    mean = assign("mean-probability")
    majority = assign("duration-majority")
    if [word["word_id"] for word in words] != [word["word_id"] for word in mean] or [
        word["word_id"] for word in words
    ] != [word["word_id"] for word in majority]:
        raise ContractError("attribution changed the word sequence")
    (path / "diar.rttm").write_text(
        "".join(
            f"SPEAKER {episode.episode_id} 1 {turn.start_s:.8f} {turn.end_s - turn.start_s:.8f} "
            f"<NA> <NA> {turn.speaker_slot} <NA> <NA>\n"
            for turn in turns
        ),
        encoding="utf-8",
    )
    np.savez(path / "activity.npz", probabilities=np.asarray(probabilities, dtype=np.float32))
    write_json(
        path / "frames.json",
        {"slots": SLOTS, "sample_rate": SAMPLE_RATE, "frames": [asdict(frame) for frame in frames]},
    )
    write_json(path / "asr_raw.json", blocks)
    write_json(path / "state_trace.json", traces)
    write_json(path / "time_map_example.json", mapping)
    for name, rows in (
        ("manifest.jsonl", [asdict(episode)]),
        ("words_aligned.jsonl", words),
        ("words_attributed.jsonl", mean),
        ("words_duration_majority.jsonl", majority),
    ):
        _write_jsonl(path / name, rows)
    for filename, attributed in (
        ("transcript.seglst.json", mean),
        ("transcript.duration-majority.seglst.json", majority),
    ):
        write_json(
            path / filename,
            [
                {
                    "session_id": episode.episode_id,
                    "speaker": word["speaker_slot"],
                    "start_time": word["start_s"],
                    "end_time": word["end_s"],
                    "words": word["text"],
                }
                for word in attributed
            ],
        )


def run_episode(
    episode: EpisodeRecord,
    wav: Path,
    destination: Path,
    runtime: Runtime,
    condition: Condition,
    *,
    warmup_id: str | None = None,
) -> dict[str, Any]:
    if destination.exists():
        raise ContractError(f"output exists: {destination}")
    run_id = uuid4().hex
    if any(char.isspace() for char in episode.episode_id) or episode.episode_id.startswith("#"):
        raise ContractError("episode ID is not a valid RTTM token")
    cuda = runtime.device.startswith("cuda")
    if runtime.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def now() -> float:
        if cuda:
            torch.cuda.synchronize(runtime.device)
        return perf_counter()

    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(runtime.device)
    start = now()
    stage = start
    with wave.open(str(wav), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (
            SAMPLE_RATE,
            1,
            2,
        ):
            raise ContractError("inference requires PCM16 mono 16 kHz WAV")
        count = audio.getnframes()
    frames = list(episode_frames(count))
    if not frames or sha256_file(wav) != episode.audio_sha256:
        raise ContractError("WAV is empty or its SHA-256 differs from the manifest")
    timings = {"input": now() - stage}
    stage = now()
    encoder: ASR
    if runtime.fixture:
        encoder = FixtureEncoder(runtime.device)
    else:
        if runtime.qwen is None:
            raise ContractError("Qwen snapshot is required")
        encoder = load_qwen(runtime.qwen, runtime.qwen_revision, runtime.device, runtime.dtype)
    revision = encoder.revision
    blocks, probabilities, traces, mapping = _asr_and_shared(wav, encoder, runtime, condition)
    del encoder
    timings["asr_and_shared"] = now() - stage

    stage = now()
    diar_revision = None
    if condition.checkpoint or condition.untrained_variant:
        turns = _probability_turns(probabilities, frames, condition.threshold)
    else:
        if runtime.fixture:
            diar = _fixture_baseline(wav, count, condition.threshold)
            diar_revision = "synthetic-baseline-v1"
        else:
            if runtime.nemo is None:
                raise ContractError("NeMo checkpoint is required for modular inference")
            baseline = load_nemo(runtime.nemo, runtime.device, runtime.postprocessing)
            diar_revision = baseline.revision
            diar = baseline.diarize(wav, count)
            del baseline
        probabilities = [list(row) for row in diar.probabilities]
        turns = diar.turns
    timings["diarization_postprocess_or_modular"] = now() - stage
    stage = now()
    words, fallback, align_revision = _align(wav, episode, blocks, runtime)
    timings["alignment"] = now() - stage

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".inference-", dir=destination.parent) as temporary:
        path = Path(temporary) / "bundle"
        path.mkdir()
        stage = now()
        _outputs(
            path,
            episode,
            frames,
            probabilities,
            turns,
            blocks,
            words,
            fallback,
            condition,
            traces,
            mapping,
        )
        timings["attribution_and_export"] = now() - stage
        elapsed = now() - start
        metrics = {
            "audio_seconds": count / SAMPLE_RATE,
            "wall_seconds": elapsed,
            "rtf": elapsed / (count / SAMPLE_RATE),
            "stage_seconds": timings,
            "loading_policy": "load_inside_each_episode",
            "warmup_episode_id": warmup_id,
        }
        memory = {
            "peak_vram_bytes": torch.cuda.max_memory_allocated(runtime.device) if cuda else None,
            "source": "torch.cuda.max_memory_allocated" if cuda else None,
        }
        write_json(path / "timing.json", metrics)
        write_json(path / "memory.json", memory)
        try:
            git_revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            git_revision = "unavailable"
        write_json(
            path / "run_metadata.json",
            {
                "schema_version": 1,
                "status": "complete",
                "run_id": run_id,
                "created_at": datetime.now(UTC).isoformat(),
                "git_revision": git_revision,
                "artifacts": {item.stem: item.name for item in path.iterdir()},
                "episode_id": episode.episode_id,
                "input_hashes": {"audio_sha256": episode.audio_sha256},
                "models": {
                    "encoder": revision,
                    "aligner": align_revision,
                    "modular_diarizer": diar_revision,
                },
                "config": {
                    "condition": condition.name,
                    "threshold": condition.threshold,
                    "speaker_cache": condition.use_cache,
                    "untrained_variant": condition.untrained_variant,
                    "checkpoint_sha256": sha256_file(condition.checkpoint)
                    if condition.checkpoint
                    else None,
                    "nemo_sha256": sha256_file(runtime.nemo) if runtime.nemo else None,
                    "postprocessing_sha256": sha256_file(runtime.postprocessing)
                    if runtime.postprocessing
                    else None,
                    "fixture": runtime.fixture,
                    "block_samples": 480000,
                },
                "environment": {
                    "platform": platform.platform(),
                    "torch": str(torch.__version__),
                    "device": runtime.device,
                    "dtype": runtime.dtype,
                    "gpu": torch.cuda.get_device_name(runtime.device) if cuda else None,
                    "cuda": torch.version.cuda if cuda else None,
                },
            },
        )
        # Windows may briefly lock newly written files while scanning the bundle.
        for attempt in range(5):
            try:
                path.rename(destination)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 4:
                    raise
                sleep(0.1 * (attempt + 1))
    return {**metrics, **memory, "bundle": str(destination), "run_id": run_id}


def run_matrix(
    episodes: list[tuple[EpisodeRecord, Path]],
    conditions: list[Condition],
    destination: Path,
    runtime: Runtime,
    *,
    repeats: int,
    warmup: tuple[EpisodeRecord, Path] | None,
    selected: str,
    frozen_config: dict[str, Any],
) -> dict[str, Any]:
    if repeats < 1:
        raise ContractError("repeats must be positive")
    for episode, _ in episodes:
        if (
            Path(episode.episode_id).name != episode.episode_id
            or any(char in episode.episode_id for char in '\\/:*?<>|"')
            or episode.episode_id in {".", ".."}
        ):
            raise ContractError(f"episode ID must be portable: {episode.episode_id}")

    common_config = None
    checkpoint_hashes: dict[str, str] = {}
    for condition in conditions:
        if condition.checkpoint:
            checkpoint = torch.load(condition.checkpoint, map_location="cpu", weights_only=True)
            expected = selected if condition.name == "selected-fifo" else condition.name
            if checkpoint["config"]["variant"] != expected:
                raise ContractError(f"{condition.name}: checkpoint must be for variant {expected}")
            config = checkpoint["config"]
            comparable = tuple(
                config[key]
                for key in (
                    "stream",
                    "fixture",
                    "seed",
                    "accumulation",
                    "encoder_revision",
                    "encoder_dtype",
                    "manifest_sha256",
                    "labels_sha256",
                    "nemo_sha256",
                )
            )
            if common_config is None:
                common_config = comparable
            elif common_config != comparable:
                raise ContractError(
                    "matrix checkpoints must use the same training and streaming configuration"
                )
            checkpoint_hashes[condition.name] = sha256_file(condition.checkpoint)
    destination.mkdir(parents=True, exist_ok=False)
    write_json(
        destination / "frozen_config.json",
        {
            **frozen_config,
            "resolved_checkpoint_hashes": checkpoint_hashes,
        },
    )
    names = [condition.name for condition in conditions]
    coverage = [
        {"repeat": repetition, "condition": condition, "episode_id": episode.episode_id}
        for repetition in range(1, repeats + 1)
        for condition in names
        for episode, _ in episodes
    ]
    completed: list[dict[str, Any]] = []
    try:
        if warmup:
            for condition in conditions:
                run_episode(*warmup, destination / "warmup" / condition.name, runtime, condition)
        for repetition in range(1, repeats + 1):
            order = conditions if repetition % 2 else list(reversed(conditions))
            for condition in order:
                for episode, wav in episodes:
                    output = (
                        destination / f"repeat-{repetition}" / condition.name / episode.episode_id
                    )
                    keys = {
                        "repeat": repetition,
                        "condition": condition.name,
                        "episode_id": episode.episode_id,
                    }
                    metrics = run_episode(
                        episode,
                        wav,
                        output,
                        runtime,
                        condition,
                        warmup_id=warmup[0].episode_id if warmup else None,
                    )
                    completed.append({**keys, **metrics})
    except Exception as exc:
        remaining = [
            key
            for key in coverage
            if not any(
                all(row.get(field) == value for field, value in key.items()) for row in completed
            )
        ]
        write_json(
            destination / "matrix.json",
            {
                "status": "failed",
                "reason": str(exc),
                "runs": completed,
                "unfinished": remaining,
            },
        )
        raise

    summaries = {}
    for name in names:
        rows = [result for result in completed if result["condition"] == name]
        seconds = math.fsum(row["audio_seconds"] for row in rows)
        wall = math.fsum(row["wall_seconds"] for row in rows)
        vram = [row["peak_vram_bytes"] for row in rows if row["peak_vram_bytes"] is not None]
        summaries[name] = {
            "audio_seconds": seconds,
            "wall_seconds": wall,
            "rtf": wall / seconds,
            "maximum_peak_vram_bytes": max(vram, default=None),
        }
    record = {
        "status": "complete",
        "runs": completed,
        "summary": summaries,
        "comparisons": {
            "RQ1": ["block14", "block24", "weighted"],
            "RQ2": [selected, "selected-fifo"],
            "RQ3": [selected, "modular"],
        },
    }
    write_json(destination / "matrix.json", record)
    return record
