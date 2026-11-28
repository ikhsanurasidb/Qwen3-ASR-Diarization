"""The per-episode cache reproduces the per-window training grid and refuses stale metadata."""

import json
import math
import tempfile
import unittest
import wave
from array import array
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

from qwen3_asr_diarization.contracts import ContractError, load_manifest, sha256_file
from qwen3_asr_diarization.grid import FRAME_SAMPLES, SAMPLE_RATE

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "manifest.jsonl"


def _write_wav(path: Path, samples: int) -> None:
    pcm = array(
        "h",
        (int(12000 * math.sin(i / 37) * (1 + (i // SAMPLE_RATE) % 3) / 3) for i in range(samples)),
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires PyTorch and NumPy")
class FeatureCacheTests(unittest.TestCase):
    def test_cache_matches_window_grid_and_checks_metadata(self) -> None:
        import torch

        from qwen3_asr_diarization.feature_cache import build_episode_cache, open_episode_cache
        from qwen3_asr_diarization.shared_head import StreamConfig, build_head
        from qwen3_asr_diarization.training import FixtureEncoder, TrainableDiarizer, window_grid

        samples = 70 * SAMPLE_RATE + 777  # three blocks, partial last frame
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_wav(root / "long.wav", samples)
            (base,) = load_manifest(FIXTURE)
            episode = replace(
                base,
                audio_path="long.wav",
                duration_s=samples / SAMPLE_RATE,
                audio_sha256=sha256_file(root / "long.wav"),
            )
            encoder = FixtureEncoder()
            cache = root / "cache"
            metadata, built = build_episode_cache(
                encoder, episode, audio_root=root, cache_root=cache, encoder_dtype="float32"
            )
            self.assertTrue(built)
            frames = (samples + FRAME_SAMPLES - 1) // FRAME_SAMPLES
            self.assertEqual(metadata["frames"], frames)
            _, rebuilt = build_episode_cache(
                encoder, episode, audio_root=root, cache_root=cache, encoder_dtype="float32"
            )
            self.assertFalse(rebuilt)

            arrays = open_episode_cache(
                cache,
                episode,
                sample_count=samples,
                layers=(8, 12, 16, 20, 24),
                encoder_revision=encoder.revision,
                encoder_dtype="float32",
            )
            head = build_head(StreamConfig(), checkpoint=None, device="cpu")
            model = TrainableDiarizer("weighted", head)
            with torch.no_grad():
                model.representation.weights.copy_(torch.tensor([0.3, -1.0, 0.5, 2.0, 0.1]))
                for start in (0, 30 * SAMPLE_RATE, 60 * SAMPLE_RATE):
                    end = min(start + 60 * SAMPLE_RATE, samples)
                    expected = window_grid(model, encoder, root / "long.wav", start, end)
                    first = start // FRAME_SAMPLES
                    rows = slice(first, first + len(expected))
                    weights = model.representation.weights.softmax(0)
                    cached = sum(
                        weight * torch.from_numpy(arrays[layer][rows].astype("float32"))
                        for weight, layer in zip(weights, model.representation.layers, strict=True)
                    )
                    torch.testing.assert_close(cached, expected, rtol=2e-3, atol=2e-3)

            with self.assertRaisesRegex(ContractError, "encoder_revision"):
                open_episode_cache(
                    cache,
                    episode,
                    sample_count=samples,
                    layers=(14,),
                    encoder_revision="other",
                    encoder_dtype="float32",
                )
            stale = replace(episode, audio_sha256="0" * 64)
            with self.assertRaisesRegex(ContractError, "audio_sha256"):
                open_episode_cache(
                    cache,
                    stale,
                    sample_count=samples,
                    layers=(14,),
                    encoder_revision=encoder.revision,
                    encoder_dtype="float32",
                )
            meta = json.loads((cache / episode.episode_id / "meta.json").read_text())
            self.assertEqual(set(meta["layer_stats"]), {"8", "12", "14", "16", "20", "24"})
