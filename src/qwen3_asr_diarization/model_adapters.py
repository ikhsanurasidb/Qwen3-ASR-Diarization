"""Model boundaries for shared Qwen inference, Scicom alignment and NeMo baseline."""

from __future__ import annotations

import math
import sys
import wave
from array import array
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from qwen3_asr_diarization.contracts import ContractError
from qwen3_asr_diarization.grid import FRAME_SAMPLES, SAMPLE_RATE

MAX_BLOCK_SAMPLES = 30 * SAMPLE_RATE
FEATURE_LAYERS = (8, 12, 14, 16, 20, 24)


@dataclass(frozen=True)
class AudioBlock:
    offset_sample: int
    samples: Sequence[float]

    def __post_init__(self) -> None:
        if self.offset_sample < 0 or not 0 < len(self.samples) <= MAX_BLOCK_SAMPLES:
            raise ContractError("an audio block must contain 1 sample to 30 seconds at 16 kHz")

    @property
    def duration_s(self) -> float:
        return len(self.samples) / SAMPLE_RATE


def wav_blocks(
    path: Path, block_samples: int = MAX_BLOCK_SAMPLES, *, start: int = 0, end: int | None = None
) -> Iterator[AudioBlock]:
    if not 0 < block_samples <= MAX_BLOCK_SAMPLES:
        raise ContractError("block size must be at most 30 seconds at 16 kHz")
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ContractError("model input must be PCM16 mono WAV at 16 kHz")
        limit = wav.getnframes() if end is None else end
        if not 0 <= start < limit <= wav.getnframes() or start % block_samples:
            raise ContractError("WAV range must start on a block boundary and end within audio")
        wav.setpos(start)
        offset = start
        while offset < limit and (raw := wav.readframes(min(block_samples, limit - offset))):
            pcm = array("h", raw)
            if sys.byteorder == "big":
                pcm.byteswap()
            samples = array("f", (sample / 32768 for sample in pcm))
            yield AudioBlock(offset, samples)
            offset += len(samples)
        if offset != limit:
            raise ContractError("WAV ended before its declared sample count")


@dataclass(frozen=True)
class Transcript:
    text: str
    raw_text: str
    token_ids: tuple[int, ...] = ()
    features: dict[int, Any] | None = None
    valid_positions: int | None = None
    valid_mel_frames: int | None = None
    encoder_calls: int = 0


@dataclass(frozen=True)
class AlignedWord:
    text: str
    start_s: float | None
    end_s: float | None
    failure: str | None = None


def _word_timing(
    block: AudioBlock, word: str, start: Any, end: Any, *, tolerance: float = 0.0005
) -> AlignedWord:
    if (
        type(start) in (int, float)
        and type(end) in (int, float)
        and 0 <= start < min(end, block.duration_s)
        and end <= block.duration_s + tolerance
    ):
        offset = block.offset_sample / SAMPLE_RATE
        return AlignedWord(word, offset + start, offset + min(end, block.duration_s))
    return AlignedWord(word, None, None, "invalid-alignment-range")


@dataclass(frozen=True)
class SpeakerTurn:
    start_s: float
    end_s: float
    speaker_slot: str


@dataclass(frozen=True)
class Diarization:
    turns: tuple[SpeakerTurn, ...]
    probabilities: tuple[tuple[float, ...], ...] = ()


class ASR(Protocol):
    revision: str

    def transcribe(self, block: AudioBlock, feature_layers: Sequence[int] = ()) -> Transcript: ...


class FeatureEncoder(Protocol):
    revision: str

    def encode(self, block: AudioBlock, layers: Sequence[int]) -> Transcript: ...


class Aligner(Protocol):
    revision: str

    def align(self, block: AudioBlock, text: str) -> list[AlignedWord]: ...


class Diarizer(Protocol):
    revision: str

    def diarize(self, wav: Path, sample_count: int) -> Diarization: ...


class QwenTransformers:
    """Observe the same native generate call used for the ASR output."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        revision: str,
        prepare_waveform: Callable[[Sequence[float]], Any],
        parse_output: Callable[..., tuple[str, str]],
        *,
        language: str = "Indonesian",
        max_new_tokens: int = 512,
    ) -> None:
        self.model = model
        self.processor = processor
        self.revision = revision
        self.prepare_waveform = prepare_waveform
        self.parse_output = parse_output
        self.language = language
        self.max_new_tokens = max_new_tokens

    def _encoder(self) -> Any:
        encoder = self.model.thinker.audio_tower
        if len(encoder.layers) != 24:
            raise ContractError("expected a Qwen 1.7B audio encoder with 24 blocks")
        return encoder

    def _inputs(self, block: AudioBlock) -> Any:
        prompt = (
            self.processor.apply_chat_template(
                [
                    {"role": "system", "content": ""},
                    {"role": "user", "content": [{"type": "audio", "audio": ""}]},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            + f"language {self.language}<asr_text>"
        )
        return (
            self.processor(
                text=[prompt],
                audio=[self.prepare_waveform(block.samples)],
                return_tensors="pt",
                padding=True,
            )
            .to(self.model.device)
            .to(self.model.dtype)
        )

    def _observe(
        self, layers: Sequence[int], allowed: Sequence[int], run: Callable[[], Any]
    ) -> tuple[Any, dict[int, Any], int]:
        """Run once with layer hooks and check the packed T x 1024 layout of every capture."""
        if len(set(layers)) != len(layers) or any(layer not in allowed for layer in layers):
            raise ContractError(f"feature layers must be unique members of {tuple(allowed)}")
        encoder = self._encoder()
        captures: dict[int, Any] = {}
        calls: list[Any] = []

        def observe_encoder(_module: Any, _inputs: Any, output: Any) -> None:
            calls.append(output.last_hidden_state.shape)

        def observe_layer(layer: int) -> Callable[..., None]:
            def capture(_module: Any, _inputs: Any, output: Any) -> None:
                tensor = output[0] if isinstance(output, tuple) else output
                if layer in captures:
                    raise ContractError(f"audio block {layer} ran more than once")
                captures[layer] = tensor.detach()

            return capture

        hooks = []
        try:
            hooks.append(encoder.register_forward_hook(observe_encoder))
            for layer in layers:
                hooks.append(encoder.layers[layer - 1].register_forward_hook(observe_layer(layer)))
            result = run()
        finally:
            for hook in hooks:
                hook.remove()

        if len(calls) != 1 or len(calls[0]) != 2 or calls[0][-1] != 2048:
            raise ContractError("expected one audio encoder forward with a T x 2048 projection")
        positions = int(calls[0][0])
        if (
            positions <= 0
            or any(
                tuple(captures[layer].shape) != (positions, 1024)
                for layer in layers
                if layer in captures
            )
            or captures.keys() != set(layers)
        ):
            raise ContractError("Qwen layer output must match valid T x 1024 packed positions")
        return result, captures, positions

    def encode(self, block: AudioBlock, layers: Sequence[int]) -> Transcript:
        """Run only the audio tower, with the same processor call and mel mask as transcribe().

        The thinker's own feature path packs the valid mel frames exactly as generate() does,
        so the captured rows and the 80 ms time map match the ASR call. Text fields stay empty.
        """
        inputs = self._inputs(block)
        valid_mel = int(inputs["feature_attention_mask"].sum().item())
        thinker = self.model.thinker
        if not callable(getattr(thinker, "get_audio_features", None)):
            raise ContractError("Qwen thinker does not expose get_audio_features for encode()")

        # load_qwen freezes every parameter, so this forward builds no autograd graph.
        _, captures, positions = self._observe(
            layers,
            range(1, 25),
            lambda: thinker.get_audio_features(
                inputs["input_features"],
                feature_attention_mask=inputs["feature_attention_mask"],
            ),
        )
        return Transcript("", "", (), captures, positions, valid_mel, 1)

    def transcribe(self, block: AudioBlock, feature_layers: Sequence[int] = ()) -> Transcript:
        inputs = self._inputs(block)
        valid_mel = int(inputs["feature_attention_mask"].sum().item())
        generated, captures, positions = self._observe(
            feature_layers,
            FEATURE_LAYERS,
            lambda: self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            ),
        )
        tokens = generated.sequences[:, inputs["input_ids"].shape[1] :]
        (raw,) = self.processor.batch_decode(
            tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        _, text = self.parse_output(raw, user_language=self.language)
        return Transcript(text, raw, tuple(tokens[0].tolist()), captures, positions, valid_mel, 1)


class ScicomAligner:
    """Preserve original word order and convert block-local times to episode time."""

    def __init__(
        self,
        runtime: Any,
        revision: str,
        prepare_waveform: Callable[[Sequence[float]], Any],
        language: str = "id",
    ) -> None:
        self.runtime = runtime
        self.revision = revision
        self.prepare_waveform = prepare_waveform
        self.language = language

    def align(self, block: AudioBlock, text: str) -> list[AlignedWord]:
        words = text.split()
        if not words:
            return []
        rows = self.runtime.align(
            self.prepare_waveform(block.samples), words, language=self.language
        )
        if (
            isinstance(rows, Exception)
            or not isinstance(rows, list)
            or [row.get("word") for row in rows] != words
        ):
            reason = str(rows) if isinstance(rows, Exception) else "alignment-word-mismatch"
            return [AlignedWord(word, None, None, reason) for word in words]
        return [
            _word_timing(block, word, row.get("start"), row.get("end"))
            for word, row in zip(words, rows, strict=True)
        ]


class QwenForcedAligner:
    """Project Qwen timestamp units back onto the original whitespace-delimited words."""

    def __init__(
        self, runtime: Any, revision: str, prepare_waveform: Callable[[Sequence[float]], Any]
    ) -> None:
        self.runtime = runtime
        self.revision = revision
        self.prepare_waveform = prepare_waveform

    def align(self, block: AudioBlock, text: str) -> list[AlignedWord]:
        words = text.split()
        tokenize = self.runtime.aligner_processor.tokenize_space_lang
        groups = [tokenize(word) for word in words]
        expected = [unit for group in groups for unit in group]
        if not expected:
            return [AlignedWord(word, None, None, "empty-alignment-token") for word in words]

        # Indonesian uses the SDK's generic space tokenizer. This language is experimental.
        results = self.runtime.align(
            audio=(self.prepare_waveform(block.samples), SAMPLE_RATE),
            text=text,
            language="Indonesian",
        )
        if len(results) != 1 or [item.text for item in results[0]] != expected:
            return [AlignedWord(word, None, None, "alignment-word-mismatch") for word in words]
        items = iter(results[0])
        tolerance = self.runtime.timestamp_segment_time / 1000 + 0.0005
        aligned = []
        for word, group in zip(words, groups, strict=True):
            if not group:
                aligned.append(AlignedWord(word, None, None, "empty-alignment-token"))
                continue
            units = [next(items) for _ in group]
            aligned.append(
                _word_timing(
                    block, word, units[0].start_time, units[-1].end_time, tolerance=tolerance
                )
            )
        return aligned


class NemoSortformer:
    """Run the intact streaming model once per episode using batch size one."""

    def __init__(self, runtime: Any, revision: str, postprocessing: Path | None = None) -> None:
        self.runtime = runtime
        self.revision = revision
        self.postprocessing = postprocessing

    def diarize(self, wav: Path, sample_count: int) -> Diarization:
        if sample_count <= 0:
            raise ContractError("diarization requires nonempty WAV")
        turns, tensors = self.runtime.diarize(
            audio=[str(wav)],
            batch_size=1,
            include_tensor_outputs=True,
            postprocessing_yaml=str(self.postprocessing) if self.postprocessing else None,
            verbose=False,
        )
        (rows,), (tensor,) = turns, tensors
        full_frames, partial_samples = divmod(sample_count, FRAME_SAMPLES)
        valid = full_frames + bool(partial_samples)
        if len(tensor.shape) == 3 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if len(tensor.shape) != 2 or tensor.shape[0] < full_frames or tensor.shape[1] != 4:
            raise ContractError(
                f"NeMo output shape {tuple(tensor.shape)} must cover "
                f"{full_frames} complete 80 ms frames and four slots"
            )
        probabilities = tuple(tuple(row) for row in tensor[:valid].detach().cpu().tolist())
        # Sortformer can omit a trailing partial frame. Match the silent tail
        # in its intervals without extrapolating speaker activity.
        if partial_samples and len(probabilities) == full_frames:
            probabilities += ((0.0, 0.0, 0.0, 0.0),)
        if any(not 0 <= value <= 1 for row in probabilities for value in row):
            raise ContractError("NeMo output contains invalid probabilities")

        duration = sample_count / SAMPLE_RATE
        segments = []
        for row in rows:
            start_s, end_s, label = row.split()
            start, end = float(start_s), float(end_s)
            index = int(label.removeprefix("speaker_"))
            if not (
                math.isfinite(start) and math.isfinite(end) and 0 <= start < end and 0 <= index < 4
            ):
                raise ContractError(f"invalid NeMo speaker interval: {row}")
            if start < duration:
                segments.append(SpeakerTurn(start, min(end, duration), f"SPK{index}"))
        return Diarization(tuple(segments), probabilities)
