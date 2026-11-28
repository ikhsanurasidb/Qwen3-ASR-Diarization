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

## Local YouTube audio ingest

From the repository root, install the YouTube profile in your venv. FFmpeg
must be on PATH. Node.js 22+ or Deno can run YouTube's JavaScript challenges.

```powershell
$py = ".\.venv-native-gpu\Scripts\python.exe"
& $py -m pip install -e ".[youtube]"
New-Item -ItemType Directory -Force data/private | Out-Null
& $py -m qwen3_asr_diarization.youtube_ingest_web
```

Place the Netscape-format cookie export at `data/private/youtube-cookies.txt`.
Keep it local. The dashboard shows whether it exists and uses a temporary
copy for yt-dlp. Open <http://127.0.0.1:8766/> to validate
`data/inventory.csv` and queue one episode or all eligible episodes.

The CSV needs `episode_id,source_url,source_title,permission_status,permission_reference,include_status,proposed_split,duration_s`.
Only included train, dev, and test rows with confirmed permission and a
permission reference can be queued. A malformed CSV blocks queueing and
the page reports the invalid rows.

The server runs one background worker and saves state in
`data/youtube-ingest.sqlite`. The worker continues when you refresh or close
the browser. Keep the server running while jobs are processing. Restarting
the server requeues interrupted jobs. Completed jobs are skipped when
queueing the same inventory again, and failed jobs can be retried from the
dashboard.

The worker requests audio-only formats and writes the original stream to
`data/raw/youtube/`. It then runs the existing PCM16 mono 16 kHz ingest,
writing the WAV to `data/wav16k/` and the receipt to
`data/receipts/<episode_id>.json`. The dashboard shows the measured WAV
duration after ingest. Use the receipts for the proposed manifest and H02
audit.

Open <http://127.0.0.1:8766/teacher> to run an unlocked, single-episode
GPU smoke test on an ingested train episode. Use the pinned local model
snapshots from the native Windows CUDA guide. Build the annotation frontend
using the commands above, then choose **Buat draf** and open **Buka editor**
when the draft has been imported. The run directory in `runs/` keeps its
temporary manifest, log, annotation database, and exports. The dashboard
shows elapsed time and, when available, sampled GPU-wide VRAM from
`nvidia-smi`. Keep the dashboard server running during the job. If the
server stops, start a new run from the page.
Use **Antrekan semua train** to generate any missing train drafts serially
with the selected aligner. Completed drafts and episodes already in the
queue are skipped. Pending jobs survive a server restart, and failed or
interrupted episodes can be submitted again with the same button.

The Teacher Draft page offers **Scicom** and **Qwen3-ForcedAligner-0.6B**.
Keep the Qwen aligner snapshot at `data/models/qwen-aligner` (revision
`c7cbfc2048c462b0d63a45797104fc9db3ad62b7`). Its Indonesian mode is
experimental because the aligner's published language list excludes
Indonesian. Each run records the selected backend in its metadata. For
CLI runs, select Qwen3 with `--aligner qwen3 --qwen-aligner data/models/qwen-aligner --qwen-aligner-revision c7cbfc2048c462b0d63a45797104fc9db3ad62b7`.

Open <http://127.0.0.1:8766/inference> to run `infer-episode` on one ingested
episode from any split (test and dev are listed first; a train episode shows a
bias warning because the head was trained on it), or paste a YouTube link. A
link that matches an ingested inventory episode reuses its WAV. Any other link
is downloaded with the same cookies as ingest, normalised into `data/wav16k/`,
and run as an ad-hoc `YT-<video id>` episode that never enters the inventory,
teacher drafts or training. Choose the modular Sortformer baseline, a shared head before
training, or a shared head from a local `.pt` checkpoint under `runs/`.
Shared modes expose the diarization threshold and FIFO-only ablation. The
dashboard uses Scicom alignment and shares one GPU worker with Teacher Draft.
Inference continues through a browser refresh while the server stays up.
Open **Lihat hasil** for logs, RTF, peak allocated VRAM, and output downloads.
The full prediction bundle is stored under `runs/inference-*/prediction/`.

Open <http://127.0.0.1:8766/training> to run `train-head` on the same GPU
worker. Smoke mode uses one completed train teacher draft. Corpus mode
requires the H02 lock and manifest under `data/locked/`, plus
`data/train-labels.jsonl` covering all train episodes. Resume adds optimizer
updates to a copy of a dashboard checkpoint with the original inputs,
variant, seed, and gradient accumulation. Qwen stays frozen. The page
reports each saved update and links the resulting checkpoint for download.

## Full research workflow

See [Linux setup](docs/SETUP_LINUX.md) and
[Windows and WSL2 setup](docs/SETUP_WINDOWS.md) for CPU smoke runs,
checkpoint setup, corpus gathering, annotation, training, evaluation and inference.

For an RTX 5060 on Windows without virtualization, see the
[native Windows CUDA pilot](docs/SETUP_WINDOWS_NATIVE_GPU.md).

To run the whole dashboard (ingest, teacher, training, inference) on a rented
RTX 5090 behind your own domain, see the
[vast.ai + Cloudflare Tunnel deploy kit](deploy/vastai/README.md).
