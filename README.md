# Qwen3-ASR diarization research pipeline

The project targets Python 3.11 or later. The core package and environment checks use only the Python standard library. Model, annotation and scoring dependencies are optional because the development VPS may not have a GPU.

## Install the lightweight environment

Linux/macOS:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
qwen-diar --help
qwen-diar doctor
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
qwen-diar --help
qwen-diar doctor
```

`doctor` reports Python, FFmpeg and FFprobe versions. Add `--gpu` to run an actual PyTorch CUDA operation. Install a PyTorch/CUDA build compatible with the target workstation before requesting that check. The core install does not download model weights.

## Optional dependency profiles

Install only the profile needed for the task. Select PyTorch/CUDA wheels for the actual workstation instead of assuming a GPU build on the CPU VPS.

```sh
python -m pip install -e '.[annotation]'
python -m pip install -e '.[scoring]'
python -m pip install -e '.[teacher]'
python -m pip install -e '.[gpu]'
```

The GPU and research extras are initial dependency groups. Lock compatible versions after the workstation pilot, especially where NeMo, Transformers and PyTorch constraints interact.
