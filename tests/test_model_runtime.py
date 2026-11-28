"""Fast-only Whisper tokenizer snapshots become loadable as the slow tokenizer."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from qwen3_asr_diarization.model_runtime import prepare_slow_tokenizer

SPECIAL = ["<|startoftranscript|>", "<|id|>", "<|0.00|>"]


def snapshot(root: Path) -> None:
    """A tiny tokenizer saved the way the Scicom snapshot is (fast-only, v5 config)."""
    vocab = {"a": 0, "b": 1, "ab": 2, "Ġ": 3, "Ġab": 4}
    added = [
        {"id": 5 + i, "content": token, "special": True}
        for i, token in enumerate(["<|endoftext|>", *SPECIAL])
    ]
    tokenizer = {
        "added_tokens": added,
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"], ["Ġ", "ab"]]},
    }
    (root / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    config = {
        "backend": "tokenizers",
        "bos_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>",
        "extra_special_tokens": SPECIAL,
        "tokenizer_class": "WhisperTokenizer",
    }
    (root / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")


class SlowTokenizerTests(unittest.TestCase):
    def test_derives_vocab_merges_and_v4_config_once(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot(root)
            original = (root / "tokenizer_config.json").read_text(encoding="utf-8")
            self.assertEqual(
                prepare_slow_tokenizer(root), ["vocab.json", "merges.txt", "tokenizer_config.json"]
            )
            self.assertEqual(prepare_slow_tokenizer(root), [])
            self.assertEqual(
                (root / "merges.txt").read_text(encoding="utf-8"), "#version: 0.2\na b\nĠ ab\n"
            )
            config = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
            self.assertNotIn("extra_special_tokens", config)
            self.assertEqual(config["additional_special_tokens"], SPECIAL)
            self.assertEqual(
                (root / "tokenizer_config.orig.json").read_text(encoding="utf-8"), original
            )

    @unittest.skipUnless(find_spec("transformers"), "transformers is not installed")
    def test_slow_whisper_tokenizer_keeps_the_snapshot_ids(self) -> None:
        from transformers import WhisperTokenizer

        with TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot(root)
            prepare_slow_tokenizer(root)
            slow = WhisperTokenizer.from_pretrained(directory)
            added = json.loads((root / "tokenizer.json").read_text(encoding="utf-8"))
            for token in added["added_tokens"]:
                self.assertEqual(slow.convert_tokens_to_ids(token["content"]), token["id"])
            self.assertEqual(slow.encode(" ab", add_special_tokens=False), [4])

    def test_rejects_snapshots_without_a_tokenizer(self) -> None:
        with TemporaryDirectory() as directory, self.assertRaises(ValueError):
            prepare_slow_tokenizer(Path(directory))


if __name__ == "__main__":
    unittest.main()
