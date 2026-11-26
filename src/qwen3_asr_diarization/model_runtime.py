"""Optional model loaders. Checkpoints must already exist on the workstation."""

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
