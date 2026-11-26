# Menjalankan pipeline di Windows

Pakai **PowerShell native** untuk fixture CPU dan editor. Untuk training dan
inferensi GPU di RTX 5060 tanpa virtualisasi, ikuti
[pilot GPU Windows native](SETUP_WINDOWS_NATIVE_GPU.md). Bagian WSL2 di bawah
menjelaskan jalur GPU alternatif. Simpan project dan file eksperimen dalam satu lingkungan
selama satu run. Git, FFmpeg/FFprobe, Python, dan Node yang dipakai harus berasal
dari lingkungan itu.

## 1. PowerShell native untuk CPU

Siapkan Git, Python 3.11+, Node.js 22.12+ dengan npm, dan FFmpeg/FFprobe pada
`PATH`. Buka PowerShell baru setelah instalasi. Jika MeetEval perlu dibangun
dari sumber, siapkan Visual Studio Build Tools dengan C++ dan Windows SDK,
atau jalankan langkah scoring di WSL2.

```powershell
git --version
py -3.11 --version
node --version
ffmpeg -version
ffprobe -version
git clone https://github.com/ikhsanurasidb/Qwen3-ASR-Diarization.git
Set-Location Qwen3-ASR-Diarization
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$qwen = ".\.venv\Scripts\qwen-diar.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install "meeteval @ git+https://github.com/fgnt/meeteval.git@0c2f67dfa160b4f39234a576e915dbf8de686f30"
& $py -m pip install -e ".[dev,web,head,scoring]"
& $py -m pip check
& $qwen doctor
npm --prefix annotation-web ci
npm --prefix annotation-web run build
New-Item -ItemType Directory -Force -Path data,runs | Out-Null
& $py -m pip freeze --exclude-editable | Set-Content -Encoding ascii runs/packages-windows.txt
git rev-parse HEAD | Set-Content -Encoding ascii runs/revision.txt
```

Pemanggilan executable venv langsung menghindari kebutuhan mengubah kebijakan
eksekusi PowerShell untuk aktivasi. MeetEval dipasang dari revisi upstream yang memuat perbaikan build MSVC.
Jika paket scoring tetap gagal dipasang, ulangi setup native dengan `.[dev,web,head]` dan kerjakan scoring dari WSL2.
Reproduksi environment dengan versi pada catatan paket setelah wheel Torch
platform tersebut dipasang. Pakai [pemilih PyTorch](https://pytorch.org/get-started/locally/)
dan lock npm yang dilacak repo. [Persyaratan Node untuk Vite](https://vite.dev/guide/)

## 2. Fixture CPU dan editor

Gunakan direktori atau nama checkpoint baru ketika mengulang alur.

```powershell
& $qwen ingest-audio fixtures/fixture_silence_overlap_partial.wav --audio-root "data/fixture ingest"
& $qwen audit-split fixtures/manifest.jsonl --audio-root fixtures
& $qwen teacher-draft fixtures/manifest.jsonl E_FIXTURE_001 data/fixture-draft --audio-root fixtures --fixture
& $qwen annotations data/fixture.sqlite import E_FIXTURE_001 data/fixture-draft/manifest.jsonl data/fixture-draft/transcript.jsonl --audio-root fixtures --words data/fixture-draft/words.jsonl --uem data/fixture-draft/uem.jsonl
& $py -m qwen3_asr_diarization.annotation_web data/fixture.sqlite E_FIXTURE_001 --audio-root fixtures --static annotation-web/dist
```

Buka **http://127.0.0.1:8765** pada browser Windows. Putar irisan overlap,
ubah satu giliran, tunggu **Tersimpan**, lalu muat ulang. Ekspor revisi.
Jika memakai `--reference PATH` pada server, tombol ekspor juga memberi
skor dan memerlukan profil `scoring`. Hentikan server dengan Ctrl+C saat
berpindah ke CLI, atau pakai terminal PowerShell lain dengan variabel venv
yang sama.

```powershell
foreach ($variant in "block14", "block24", "weighted") {
    & $qwen train-head fixtures/manifest.jsonl fixtures/intervals.jsonl "runs/$variant.pt" --audio-root fixtures --variant $variant --fixture --updates 2
    if ($LASTEXITCODE -ne 0) { throw "Training fixture gagal: $variant" }
}
& $qwen train-head fixtures/manifest.jsonl fixtures/intervals.jsonl runs/weighted.pt --audio-root fixtures --variant weighted --fixture --updates 1 --resume
& $qwen infer-episode fixtures/manifest.jsonl E_FIXTURE_001 runs/fixture-inference --audio-root fixtures --fixture --checkpoint runs/weighted.pt
& $qwen score --pair data/fixture-draft runs/fixture-inference
```

Periksa update 3 setelah resume, file `activity.npz`, `diar.rttm` dan
`words_attributed.jsonl`, serta bagian `episodes` dan `corpus` pada scorer.
Gunakan JSON matriks dari [panduan Linux](SETUP_LINUX.md#2-smoke-test-cpu-dari-gathering-sampai-inferensi)
di `runs/fixture-matrix.json`. Simpan sebagai UTF-8 tanpa BOM.

```powershell
& $qwen run-matrix fixtures/manifest.jsonl runs/fixture-matrix --config runs/fixture-matrix.json --audio-root fixtures --fixture --repeats 2
```

Untuk fixture, `matrix.json` memberi 10 run dan peak VRAM null. Hasil CPU
ini hanya untuk memeriksa aliran program.

## 3. Siapkan WSL2 dan GPU

Pasang driver NVIDIA CUDA yang sesuai di host Windows. Gunakan PowerShell
administrator untuk instalasi WSL jika diperlukan, lalu restart sesuai
petunjuk. Cek versi distro setelah masuk kembali.
[Panduan Microsoft WSL](https://learn.microsoft.com/en-us/windows/wsl/install) ·
[Panduan NVIDIA CUDA pada WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

```powershell
wsl --install -d Ubuntu
wsl --update
wsl --list --verbose
wsl -d Ubuntu
```

Kolom VERSION untuk distro harus 2. Jika perlu jalankan
`wsl --set-version Ubuntu 2` di PowerShell. Driver GPU berasal dari host
Windows, sesuai panduan NVIDIA. Di shell Bash Ubuntu, verifikasi:

```bash
nvidia-smi || /usr/lib/wsl/lib/nvidia-smi
mkdir -p ~/research
cd ~/research
git clone https://github.com/ikhsanurasidb/Qwen3-ASR-Diarization.git
cd Qwen3-ASR-Diarization
```

Ikuti prasyarat Ubuntu, pemilihan wheel, pemasangan `.[teacher,gpu,head,web,scoring]`,
unduhan snapshot lokal, dan pemeriksaan kernel pada [panduan Linux](SETUP_LINUX.md#3-workstation-gpu).
Bangun frontend di WSL dengan `npm --prefix annotation-web ci` lalu
`npm --prefix annotation-web run build`.

Pilih wheel **Linux** untuk venv di WSL2. Lakukan H03 sebelum training.
Simpan `packages-gpu.txt`, `gpu-info.txt`, dan hash model bersama run.

## 4. Alur korpus GPU dari Windows

Semua perintah blok ini dijalankan dari **Bash di WSL2** dalam venv GPU.
Contoh sumber Windows `C:\Users\Nama\Downloads\E017.mp4` menjadi
`/mnt/c/Users/Nama/Downloads/E017.mp4` di Bash. Simpan output WAV,
database dan checkpoint pada filesystem Linux distro untuk operasi berkas
lokal. Gunakan tanda kutip untuk path berisi spasi. Akses direktori kerja
dari Explorer melalui `explorer.exe .` jika perlu menyalin paket hasil.

```bash
qwen-diar ingest-audio "/mnt/c/Users/Nama/Downloads/E017.mp4" --audio-root data/wav16k
qwen-diar audit-split data/proposed.jsonl --audio-root data/wav16k
```

Bangun manifest dari receipt, lengkapi inventaris dan lakukan penguncian H02
sesuai [format inventaris](HUMAN_DATA_INVENTORY.md#h02--audit-dan-penguncian-split).
Setelah revisi snapshot GPU, variabel `QWEN_REV`, `SCICOM_REV`, dan `NEMO`
ditetapkan mengikuti panduan Linux, jalankan:

```bash
qwen-diar teacher-draft data/locked/manifest.jsonl E017 data/drafts/E017 --audio-root data/wav16k \
  --qwen data/models/qwen --qwen-revision "$QWEN_REV" \
  --scicom data/models/scicom --scicom-revision "$SCICOM_REV" --nemo "$NEMO"
qwen-diar annotations data/editor.sqlite import E017 data/drafts/E017/manifest.jsonl data/drafts/E017/transcript.jsonl --audio-root data/wav16k --words data/drafts/E017/words.jsonl --uem data/drafts/E017/uem.jsonl
python -m qwen3_asr_diarization.annotation_web data/editor.sqlite E017 --audio-root data/wav16k --static annotation-web/dist
```

Buka `http://localhost:8765` di browser Windows. Jika halaman gagal dimuat,
cek log Uvicorn, hasil `curl http://127.0.0.1:8765/api/episode` di WSL, dan
port host yang mungkin sudah dipakai. Jika port berbenturan, gunakan opsi
`--port 8767` dan buka port itu. Jika `nvidia-smi` hanya gagal di WSL, cek
versi distro dan driver host, lalu coba `wsl --shutdown` dari PowerShell
sebelum membuka distro lagi. Periksa disk memakai `df -h .` di distro dan
cadangan drive Windows tempat virtual disk berada.

Susun label train dari draf yang diaudit, jalankan satu langkah training,
lalu lanjutkan varian dan evaluasi dev sesuai [panduan Linux](SETUP_LINUX.md#4-korpus-anotasi-dan-training-gpu).

```bash
qwen-diar train-head data/locked/manifest.jsonl data/train-labels.jsonl runs/block24-gpu.pt \
  --audio-root data/wav16k --variant block24 --qwen data/models/qwen --qwen-revision "$QWEN_REV" \
  --nemo "$NEMO" --device cuda:0 --dtype bfloat16 --teacher-labels --updates 1
qwen-diar run-matrix data/locked/manifest.jsonl runs/gpu-matrix --config runs/frozen.json \
  --audio-root data/wav16k --qwen data/models/qwen --qwen-revision "$QWEN_REV" \
  --scicom data/models/scicom --scicom-revision "$SCICOM_REV" --nemo "$NEMO" \
  --device cuda:0 --dtype bfloat16 --warmup EPISODE_NON_TEST --repeats 3
qwen-diar score --pair data/gold/E017 runs/gpu-matrix/repeat-1/weighted/E017
qwen-diar infer-episode data/new-episode.jsonl E_NEW runs/new-prediction --audio-root data/wav16k \
  --checkpoint runs/selected.pt --qwen data/models/qwen --qwen-revision "$QWEN_REV" \
  --scicom data/models/scicom --scicom-revision "$SCICOM_REV" --nemo "$NEMO" \
  --device cuda:0 --dtype bfloat16
```

Siapkan manifest WAV baru seperti dijelaskan pada [langkah inferensi Linux](SETUP_LINUX.md#5-evaluasi-benchmark-dan-inferensi-wav-baru).
Jika OOM, tutup proses lain di Windows dan WSL, periksa driver/dtype dan
ikuti pilot sebelum mengubah konfigurasi. Pulihkan training dengan
`--resume` dan opsi yang sama. Simpan bukti dari percobaan di H08. Langkah
native Windows dan WSL2 GPU masih perlu diverifikasi di perangkat target.
