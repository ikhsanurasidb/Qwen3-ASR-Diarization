"""Exercise adapter logic with model-shaped CPU fakes."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from qwen3_asr_diarization.contracts import ContractError
from qwen3_asr_diarization.grid import FRAME_SAMPLES
from qwen3_asr_diarization.model_adapters import (
    AudioBlock,
    NemoSortformer,
    QwenForcedAligner,
    QwenTransformers,
    ScicomAligner,
)


class Hooks:
    def __init__(self) -> None:
        self.callbacks = []

    def register_forward_hook(self, callback):
        self.callbacks.append(callback)
        return SimpleNamespace(remove=lambda: self.callbacks.remove(callback))

    def emit(self, output):
        for callback in self.callbacks:
            assert callback(self, (), output) is None


class Array:
    def __init__(self, shape):
        self.shape = shape

    def detach(self):
        return self

    def __getitem__(self, _key):
        return self

    def tolist(self):
        return [41, 42]


class Processor:
    def apply_chat_template(self, *_args, **_kwargs):
        return "prompt"

    def __call__(self, **_kwargs):
        class Batch(dict):
            def to(self, _target):
                return self

        return Batch(
            input_ids=Array((1, 7)),
            input_features=Array((1, 128, 100)),
            feature_attention_mask=SimpleNamespace(sum=lambda: SimpleNamespace(item=lambda: 100)),
        )

    def batch_decode(self, *_args, **_kwargs):
        return ["iya"]


class AdapterTests(unittest.TestCase):
    def test_qwen_alignment_preserves_original_words_and_episode_offsets(self) -> None:
        def tokenize(text):
            return [part for token in text.split() if (part := token.strip(",!"))]

        def align(*, audio, text, language):
            self.assertEqual(audio[1], 16000)
            self.assertEqual(text, "Iya, ! betul!")
            self.assertEqual(language, "Indonesian")
            return [
                [
                    SimpleNamespace(text="Iya", start_time=0.08, end_time=0.24),
                    SimpleNamespace(text="betul", start_time=0.4, end_time=1.04),
                ]
            ]

        runtime = SimpleNamespace(
            aligner_processor=SimpleNamespace(tokenize_space_lang=tokenize),
            timestamp_segment_time=80,
            align=align,
        )
        adapter = QwenForcedAligner(runtime, "fixture", list)
        words = adapter.align(AudioBlock(30 * 16000, [0.0] * 16000), "Iya, ! betul!")
        self.assertEqual([word.text for word in words], ["Iya,", "!", "betul!"])
        self.assertEqual((words[0].start_s, words[0].end_s), (30.08, 30.24))
        self.assertEqual(words[1].failure, "empty-alignment-token")
        self.assertEqual((words[2].start_s, words[2].end_s), (30.4, 31.0))

    def test_sortformer_fills_only_a_missing_partial_frame(self) -> None:
        tensor = MagicMock(shape=(1, 4))
        tensor.__getitem__.return_value.detach.return_value.cpu.return_value.tolist.return_value = [
            [0.5, 0.25, 0.0, 0.0]
        ]
        runtime = SimpleNamespace(diarize=lambda **_: ([[]], [tensor]))
        adapter = NemoSortformer(runtime, "fixture")

        result = adapter.diarize(Path("fixture.wav"), FRAME_SAMPLES + 105)
        self.assertEqual(result.probabilities, ((0.5, 0.25, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)))
        with self.assertRaisesRegex(ContractError, "2 complete"):
            adapter.diarize(Path("fixture.wav"), 2 * FRAME_SAMPLES)

    def test_shared_hooks_leave_generation_and_decoder_tokens_intact(self) -> None:
        encoder = Hooks()
        encoder.layers = [Hooks() for _ in range(24)]

        def generate(**_kwargs):
            for layer in encoder.layers:
                layer.emit((Array((13, 1024)),))
            encoder.emit(SimpleNamespace(last_hidden_state=Array((13, 2048))))
            return SimpleNamespace(sequences=Array((1, 9)))

        model = SimpleNamespace(
            thinker=SimpleNamespace(audio_tower=encoder),
            device="cpu",
            dtype="float32",
            generate=generate,
        )
        adapter = QwenTransformers(
            model, Processor(), "fixture", list, lambda raw, **_: ("Indonesian", raw)
        )
        plain = adapter.transcribe(AudioBlock(0, [0.0] * 16000))
        shared = adapter.transcribe(AudioBlock(0, [0.0] * 16000), (14, 24))
        self.assertEqual(plain.token_ids, shared.token_ids)
        self.assertEqual(shared.encoder_calls, 1)
        self.assertEqual(shared.valid_positions, 13)
        self.assertEqual(shared.valid_mel_frames, 100)
        self.assertEqual(set(shared.features), {14, 24})
        self.assertFalse(encoder.callbacks or any(layer.callbacks for layer in encoder.layers))

    def test_encode_runs_only_the_audio_tower_with_the_generate_layout(self) -> None:
        encoder = Hooks()
        encoder.layers = [Hooks() for _ in range(24)]
        features = {}

        def forward(input_features, *, feature_attention_mask):
            self.assertEqual(input_features.shape, (1, 128, 100))
            self.assertEqual(feature_attention_mask.sum().item(), 100)
            for index, layer in enumerate(encoder.layers, start=1):
                features[index] = Array((13, 1024))
                layer.emit((features[index],))
            encoder.emit(SimpleNamespace(last_hidden_state=Array((13, 2048))))

        def generate(**_kwargs):
            raise AssertionError("encode() must not decode text")

        model = SimpleNamespace(
            thinker=SimpleNamespace(audio_tower=encoder, get_audio_features=forward),
            device="cpu",
            dtype="float32",
            generate=generate,
        )
        adapter = QwenTransformers(model, Processor(), "fixture", list, lambda raw, **_: raw)
        result = adapter.encode(AudioBlock(0, [0.0] * 16000), (3, 14, 24))
        self.assertEqual((result.text, result.token_ids), ("", ()))
        self.assertEqual((result.valid_positions, result.valid_mel_frames), (13, 100))
        self.assertEqual(result.encoder_calls, 1)
        self.assertIs(result.features[3], features[3])
        self.assertEqual(set(result.features), {3, 14, 24})
        self.assertFalse(encoder.callbacks or any(layer.callbacks for layer in encoder.layers))
        with self.assertRaisesRegex(ContractError, "unique members"):
            adapter.encode(AudioBlock(0, [0.0] * 16000), (0,))

    def test_alignment_recovers_episode_time_and_preserves_failed_words(self) -> None:
        def align(_audio, words, **_kwargs):
            return [
                {"word": words[0], "start": 0.1, "end": 0.4},
                {"word": words[1], "start": 1.0, "end": 1.0},
            ]

        adapter = ScicomAligner(SimpleNamespace(align=align), "fixture", list)
        result = adapter.align(AudioBlock(30 * 16000, [0.0] * 16000), "Iya, betul")
        self.assertEqual([word.text for word in result], ["Iya,", "betul"])
        self.assertEqual((result[0].start_s, result[0].end_s), (30.1, 30.4))
        self.assertEqual(result[1].failure, "invalid-alignment-range")
