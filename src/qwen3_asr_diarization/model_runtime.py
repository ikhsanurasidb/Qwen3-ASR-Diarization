"""Optional model loaders. Checkpoints must already exist on the workstation."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from qwen3_asr_diarization.contracts import ContractError, sha256_file
from qwen3_asr_diarization.model_adapters import (
    NemoSortformer,
    QwenForcedAligner,
    QwenTransformers,
    ScicomAligner,
)

SORTFORMER_FRAMES = {
    "chunk_len": 340,
    "chunk_right_context": 40,
    "fifo_len": 40,
    "spkcache_update_period": 300,
    "spkcache_len": 188,
}
QWEN_ALIGNER_REVISION = "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"


def load_qwen(path: Path, revision: str, device: str, dtype: str) -> QwenTransformers:
    import numpy
    import torch
    from qwen_asr import Qwen3ASRModel
    from qwen_asr.inference.utils import parse_asr_output

    runtime = Qwen3ASRModel.from_pretrained(
        str(path.resolve(strict=True)),
        dtype=getattr(torch, dtype),
        local_files_only=True,
        max_inference_batch_size=1,
    )
    model = runtime.model.to(device).eval().requires_grad_(False)
    return QwenTransformers(
        model,
        runtime.processor,
        revision,
        lambda samples: numpy.asarray(samples, dtype=numpy.float32),
        parse_asr_output,
    )


def _replace_text(target: Path, text: str) -> None:
    staging = target.with_name(f".{target.name}.tmp")
    staging.write_text(text, encoding="utf-8")
    staging.replace(target)


def prepare_slow_tokenizer(path: Path) -> list[str]:
    """Make a fast-only Whisper tokenizer snapshot loadable as the slow WhisperTokenizer.

    The Scicom snapshot was saved by a newer transformers: it ships only tokenizer.json
    and lists its special tokens under extra_special_tokens. Its align.py loads the slow
    WhisperTokenizer, which with transformers 4.57 needs vocab.json and merges.txt and
    expects extra_special_tokens to be a mapping. Vocab and merges are the BPE model held
    in tokenizer.json, and the special-token list becomes additional_special_tokens, so
    token ids are unchanged. The original config is kept as tokenizer_config.orig.json.
    Returns the names of files written.
    """
    written = []
    vocab_path, merges_path = path / "vocab.json", path / "merges.txt"
    if not (vocab_path.is_file() and merges_path.is_file()):
        source = path / "tokenizer.json"
        if not source.is_file():
            raise ContractError(f"{path} has neither vocab.json/merges.txt nor tokenizer.json")
        model = json.loads(source.read_text(encoding="utf-8")).get("model") or {}
        vocab, merges = model.get("vocab"), model.get("merges")
        if (
            model.get("type") != "BPE"
            or not isinstance(vocab, dict)
            or not isinstance(merges, list)
        ):
            raise ContractError(f"{source} does not hold a BPE vocab and merges")
        # tokenizers >= 0.20 stores merges as pairs; older files use "a b" strings.
        lines = [" ".join(item) if isinstance(item, list) else str(item) for item in merges]
        for target, text in (
            (vocab_path, json.dumps(vocab, ensure_ascii=False)),
            (merges_path, "#version: 0.2\n" + "\n".join(lines) + "\n"),
        ):
            if not target.is_file():
                _replace_text(target, text)
                written.append(target.name)
    config_path = path / "tokenizer_config.json"
    if config_path.is_file():
        raw = config_path.read_text(encoding="utf-8")
        config = json.loads(raw)
        extra = config.get("extra_special_tokens")
        if isinstance(extra, list):
            backup = path / "tokenizer_config.orig.json"
            if not backup.is_file():
                _replace_text(backup, raw)
            config.pop("extra_special_tokens")
            listed = config.get("additional_special_tokens") or []
            config["additional_special_tokens"] = [*listed, *(t for t in extra if t not in listed)]
            _replace_text(config_path, json.dumps(config, ensure_ascii=False, indent=2) + "\n")
            written.append(config_path.name)
    return written


def load_scicom(path: Path, revision: str, device: str, dtype: str) -> ScicomAligner:
    import numpy
    import torch

    path = path.resolve(strict=True)
    # The official aligner ships its Python entry point alongside the weights.
    # Load precisely the file selected by the operator, without changing sys.path.
    source = path / "align.py"
    if not source.is_file():
        raise ContractError("Scicom snapshot must include its reviewed align.py")
    spec = spec_from_file_location("qwen_diar_scicom_align", source)
    if spec is None or spec.loader is None:
        raise ContractError("could not load Scicom align.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    prepare_slow_tokenizer(path)
    runtime = module.ForcedAligner(str(path), device=device, dtype=getattr(torch, dtype))
    return ScicomAligner(
        runtime,
        f"{revision};align.py-sha256={sha256_file(source)}",
        lambda samples: numpy.asarray(samples, dtype=numpy.float32),
    )


def load_qwen_aligner(path: Path, revision: str, device: str, dtype: str) -> QwenForcedAligner:
    import numpy
    import torch
    from qwen_asr import Qwen3ForcedAligner

    runtime = Qwen3ForcedAligner.from_pretrained(
        str(path.resolve(strict=True)),
        device_map=device,
        dtype=getattr(torch, dtype),
        local_files_only=True,
    )
    return QwenForcedAligner(
        runtime,
        f"Qwen3-ForcedAligner-0.6B@{revision}",
        lambda samples: numpy.asarray(samples, dtype=numpy.float32),
    )


def load_nemo(path: Path, device: str, postprocessing: Path | None = None) -> NemoSortformer:
    from nemo.collections.asr.models import SortformerEncLabelModel

    path = path.resolve(strict=True)
    model = SortformerEncLabelModel.restore_from(restore_path=str(path), map_location=device).eval()
    if not model.streaming_mode:
        raise ContractError("expected a streaming Sortformer checkpoint")
    for name, value in SORTFORMER_FRAMES.items():
        setattr(model.sortformer_modules, name, value)
    model.sortformer_modules._check_streaming_parameters()
    return NemoSortformer(model, f"sha256:{sha256_file(path)}", postprocessing)
