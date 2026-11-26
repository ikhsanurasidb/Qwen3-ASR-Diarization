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

## Local annotation editor (A08)

Install Python 3.11+ and Node.js 22.12+ with npm. In an activated virtual
environment, run the following commands from the repository root. The same
commands work in Linux shells and Windows PowerShell.

```text
python -m pip install -e ".[web]"
npm --prefix annotation-web ci
npm --prefix annotation-web run build
python -c "from pathlib import Path; Path('data').mkdir(exist_ok=True)"
qwen-diar annotations data/a08-fixture.sqlite import E_FIXTURE_001 fixtures/manifest.jsonl fixtures/intervals.jsonl --audio-root fixtures --words fixtures/words.jsonl --uem fixtures/uem.jsonl
python -m qwen3_asr_diarization.annotation_web data/a08-fixture.sqlite E_FIXTURE_001 --audio-root fixtures --static annotation-web/dist
```

Open **http://127.0.0.1:8765** in a desktop browser. Try selecting
`betul`, playing the overlap, and changing its text. Both speakers should
highlight during the overlap, and the other turn should keep its text and
bounds. Enter times as decimal seconds. A word without valid timing plays its
parent turn. Use **Urungkan** to undo a draft edit.

The server opens one imported episode at a time. Substitute the database,
episode ID, and audio root to open a different episode. It verifies the WAV
against the imported metadata before serving byte ranges. The waveform uses a
min/max envelope calculated from the WAV in bounded chunks.

For frontend development, run the Python server on port 8765 and launch
`npm --prefix annotation-web run dev` in another terminal. Vite proxies
`/api` to that port. The editor autosaves to SQLite and keeps a local copy of pending changes.
Use **Ekspor revisi** to export the saved revision. Supply `--reference PATH`
to the server to score the export against a reference bundle. The reference
option requires the `scoring` profile. Review both passes before finalization.

## Full research workflow

See [Linux setup](docs/SETUP_LINUX.md) and
[Windows and WSL2 setup](docs/SETUP_WINDOWS.md) for CPU smoke runs,
checkpoint setup, corpus gathering, annotation, training, evaluation and inference.

For an RTX 5060 on Windows without virtualization, see the
[native Windows CUDA pilot](docs/SETUP_WINDOWS_NATIVE_GPU.md).
