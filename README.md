# Qwen3-ASR diarization research pipeline

The project targets Python 3.11 or later. Its core CLI and data-contract checks use only the Python standard library. Model, annotation and scoring dependencies are optional because the development VPS may not have a GPU.

## Install the lightweight environment

Linux/macOS:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
qwen-diar --help
qwen-diar doctor
qwen-diar validate-manifest fixtures/manifest.jsonl --audio-root fixtures
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
qwen-diar --help
qwen-diar doctor
qwen-diar validate-manifest fixtures/manifest.jsonl --audio-root fixtures
```

`doctor` checks Python, FFmpeg and FFprobe. `doctor --gpu` additionally imports PyTorch and executes a small CUDA operation. Install a PyTorch/CUDA build compatible with the target workstation before requesting that check. No model weights are downloaded by the core install.

## Optional dependency profiles

Install only the profile needed for the task. PyTorch/CUDA wheels should be selected for the actual workstation from the official PyTorch selector rather than assumed by the CPU VPS.

```sh
python -m pip install -e '.[annotation]'
python -m pip install -e '.[scoring]'
python -m pip install -e '.[teacher]'
python -m pip install -e '.[gpu]'
```

The GPU and research extras are initial dependency groups. Their compatible versions must be locked after the workstation pilot, especially where NeMo, Transformers and PyTorch constraints interact.

## Current scope

The JSONL contract and fixture use episode-relative audio paths, absolute seconds, half-open intervals `[start, end)`, and explicit annotation provenance. See `docs/IMPLEMENTATION_PLAN.md` for the ticket plan, experiment protocol, human data inventory, and project quality rules. The human inventory template is `docs/HUMAN_DATA_INVENTORY.md`.
