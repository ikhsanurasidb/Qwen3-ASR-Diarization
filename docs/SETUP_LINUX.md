# Menjalankan pipeline di Linux

Jalankan perintah Bash dari root repository. Bagian fixture memakai CPU dan
audio sintetis. Bagian workstation memakai checkpoint yang disiapkan untuk
riset. Workstation pengguna menggunakan RTX 5060. Kapasitas disk dan VRAM yang
dibutuhkan aktual ditetapkan dalam pilot H03/H05.

## 1. Instalasi

Pada Ubuntu, pasang Git, Python 3.11+ dengan venv, FFmpeg/FFprobe, compiler
C++ dan header Python yang cocok. Contoh berikut memakai Python default distro
dengan asumsi versinya 3.11+. MeetEval mungkin perlu dibangun dari sumber.

```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-dev build-essential ffmpeg
python3 --version
git clone https://github.com/ikhsanurasidb/Qwen3-ASR-Diarization.git
cd Qwen3-ASR-Diarization
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,web,head,scoring]'
python -m pip check
qwen-diar doctor
node --version
npm --version
npm --prefix annotation-web ci
npm --prefix annotation-web run build
mkdir -p data runs
```

Gunakan Node 22.12+ atau runtime LTS yang kompatibel dengan lock frontend.
Jika `doctor` gagal, cek `command -v ffmpeg ffprobe`. Jika MeetEval gagal
dikompilasi, cek `g++ --version` dan pastikan paket header sesuai interpreter
venv. Jalankan `python -m pip freeze --exclude-editable > runs/packages-linux.txt`
dan `git rev-parse HEAD > runs/revision.txt` setelah instalasi berhasil.
Gunakan daftar paket dan commit yang sama untuk mereproduksi run pada platform
serupa. Pasang wheel Torch dari indeks yang sesuai sebelum memakai daftar itu
sebagai constraints `-c runs/packages-linux.txt`. Frontend memakai `npm ci`
dengan lock yang dilacak Git. [Pemilih build PyTorch](https://pytorch.org/get-started/locally/) · [Persyaratan Vite](https://vite.dev/guide/)

## 2. Smoke test CPU dari gathering sampai inferensi

Gunakan direktori keluaran baru jika perintah dijalankan ulang.

**Gathering dan anotasi**

```bash
qwen-diar ingest-audio fixtures/fixture_silence_overlap_partial.wav --audio-root data/fixture-ingest
qwen-diar audit-split fixtures/manifest.jsonl --audio-root fixtures
qwen-diar teacher-draft fixtures/manifest.jsonl E_FIXTURE_001 data/fixture-draft --audio-root fixtures --fixture
qwen-diar annotations data/fixture.sqlite import E_FIXTURE_001 data/fixture-draft/manifest.jsonl data/fixture-draft/transcript.jsonl --audio-root fixtures --words data/fixture-draft/words.jsonl --uem data/fixture-draft/uem.jsonl
python -m qwen3_asr_diarization.annotation_web data/fixture.sqlite E_FIXTURE_001 --audio-root fixtures --static annotation-web/dist
```

Buka **http://127.0.0.1:8765**. Pilih teks B, putar overlap, edit, tunggu
**Tersimpan**, lalu muat ulang. **Ekspor revisi** menulis bundle dalam
`data/fixture-exports/revision-N`. Untuk gold sungguhan, selesaikan dua
lintasan tinjauan, koreksi slot teacher dan kata tertunda, lalu finalisasi.

**Training, evaluasi, dan inferensi**

```bash
qwen-diar train-manifest fixtures/manifest.jsonl fixtures/intervals.jsonl > runs/fixture-windows.jsonl
for variant in block14 block24 weighted; do
  qwen-diar train-head fixtures/manifest.jsonl fixtures/intervals.jsonl "runs/$variant.pt" --audio-root fixtures --variant "$variant" --fixture --updates 2
done
qwen-diar train-head fixtures/manifest.jsonl fixtures/intervals.jsonl runs/weighted.pt --audio-root fixtures --variant weighted --fixture --updates 1 --resume
qwen-diar infer-episode fixtures/manifest.jsonl E_FIXTURE_001 runs/fixture-inference --audio-root fixtures --fixture --checkpoint runs/weighted.pt
qwen-diar score --pair data/fixture-draft runs/fixture-inference > runs/fixture-score.json
```

Cari `update: 3` setelah resume, `diar.rttm`, `activity.npz`,
`words_attributed.jsonl` dan `timing.json` di output inferensi, serta
`episodes` / `corpus` dalam JSON skor. Nilai fixture tidak mengukur kualitas
model. Untuk menguji scorer identik, skor bundle yang sama pada kedua sisi.

Untuk smoke test matriks, simpan JSON berikut sebagai `runs/fixture-matrix.json`.

```json
{
  "episode_ids": ["E_FIXTURE_001"],
  "selected": "weighted",
  "modular_threshold": 0.5,
  "variants": {
    "block14": {"checkpoint": "block14.pt", "threshold": 0.5},
    "block24": {"checkpoint": "block24.pt", "threshold": 0.5},
    "weighted": {"checkpoint": "weighted.pt", "threshold": 0.5}
  }
}
```

```bash
qwen-diar run-matrix fixtures/manifest.jsonl runs/fixture-matrix --config runs/fixture-matrix.json --audio-root fixtures --fixture --repeats 2
```

`matrix.json` harus memuat lima kondisi dan sepuluh run untuk satu episode,
dua ulangan. VRAM fixture CPU bernilai null.

## 3. Workstation GPU

Buat venv terpisah dari fixture. Di Linux native, siapkan driver NVIDIA yang
sesuai dengan GPU dan wheel CUDA. Dalam WSL2, pakai driver host sesuai
[panduan Windows](SETUP_WINDOWS.md). Pilih wheel dari
[pemilih resmi PyTorch](https://pytorch.org/get-started/locally/) sesuai OS,
compute capability, dan driver. Jalankan perintah instalasi pip dari pemilih
di dalam venv sebelum extras proyek.

```bash
python3 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --upgrade pip
# Jalankan perintah wheel CUDA dari pemilih resmi di venv ini.
python -m pip install -e '.[teacher,gpu,head,web,scoring]'
python -m pip check
nvidia-smi
qwen-diar doctor --gpu
python -m pip freeze --exclude-editable > runs/packages-gpu.txt
nvidia-smi -q > runs/gpu-info.txt
git rev-parse HEAD > runs/revision.txt
```

`doctor --gpu` harus menunjukkan kernel CUDA berhasil. Jika instalasi extras
mengganti wheel GPU, tinjau `torch.__version__`, `torch.version.cuda` dan
`torch.cuda.get_device_capability()` dari venv. Bekukan kombinasi setelah
H03 memverifikasi Qwen, Scicom, dan NeMo asli dalam environment yang sama.

Siapkan snapshot lokal memakai revisi commit yang telah ditetapkan. Model
yang digunakan adalah [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B),
[Scicom aligner](https://huggingface.co/Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo)
dan [Streaming Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1).
Tetapkan tiga variabel revisi sebelum menjalankan contoh. Tinjau `align.py`
dari snapshot Scicom karena loader lokal akan menjalankannya.

```bash
export QWEN_REV='ISI_COMMIT_QWEN'
export SCICOM_REV='ISI_COMMIT_SCICOM'
export NEMO_REV='ISI_COMMIT_NEMO'
python - <<'PY'
from os import environ
from huggingface_hub import hf_hub_download, snapshot_download
for repo, revision, directory in [
    ("Qwen/Qwen3-ASR-1.7B", "QWEN_REV", "data/models/qwen"),
    ("Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo", "SCICOM_REV", "data/models/scicom"),
]:
    snapshot_download(repo, revision=environ[revision], local_dir=directory)
hf_hub_download("nvidia/diar_streaming_sortformer_4spk-v2.1",
                "diar_streaming_sortformer_4spk-v2.1.nemo",
                revision=environ["NEMO_REV"], local_dir="data/models/nemo")
PY
NEMO=data/models/nemo/diar_streaming_sortformer_4spk-v2.1.nemo
```

Gunakan cache Hub pada disk lokal dengan ruang untuk snapshot dan audio.
Jika perlu pindahkan cache, tetapkan `HF_HOME` sebelum unduhan.
Simpan root audio, SQLite, checkpoint, dan output di `data/` atau `runs/`.
Pada laju PCM ini gunakan sekitar 115 MB per jam untuk satu salinan WAV.

## 4. Korpus, anotasi, dan training GPU

1. Isi [inventaris H01](HUMAN_DATA_INVENTORY.md), periksa izin dan identitas.
   Jalankan `qwen-diar ingest-audio data/raw/EPISODE.ext --audio-root data/wav16k`
   untuk setiap sumber yang disetujui. Salin `audio_path`, durasi, rate, kanal
   dan hash WAV dari receipt ke satu record manifest per episode. Tambahkan
   `episode_id`, `show_id`, `person_ids`, `speaker_map`, dan split usulan.
2. Dengarkan hasil downmix dan kunci split mengikuti langkah H02. Gunakan
   manifest beku di `data/locked/manifest.jsonl`. Simpan hasil review di luar
   repository publik.
3. Jalankan draf teacher per episode. Gunakan `transcript.jsonl` dari hasil
   draf train sebagai label latih setelah audit. Gabungkan baris train ke
   `data/train-labels.jsonl`. Anotasi dev/test dalam SQLite terpisah dan
   ekspor gold menggunakan prosedur pada bagian CPU.

```bash
qwen-diar teacher-draft data/locked/manifest.jsonl E017 data/drafts/E017 --audio-root data/wav16k \
  --qwen data/models/qwen --qwen-revision "$QWEN_REV" \
  --scicom data/models/scicom --scicom-revision "$SCICOM_REV" --nemo "$NEMO"
qwen-diar train-head data/locked/manifest.jsonl data/train-labels.jsonl runs/block24-gpu.pt \
  --audio-root data/wav16k --variant block24 --qwen data/models/qwen --qwen-revision "$QWEN_REV" \
  --nemo "$NEMO" --device cuda:0 --dtype bfloat16 --teacher-labels --updates 1 --accumulation 1 | tee runs/train-pilot.json
```

Mulai dengan optimizer step di subset train. Sesudah H05 menetapkan anggaran,
jalankan tiga varian dengan seed dan batas update sama. Salin checkpoint yang
perlu dinilai sebelum melanjutkan. Untuk resume tambahkan `--resume` dengan
manifest, label, seed, varian, dtype dan akumulasi yang sama. Jangan timpa
checkpoint yang sudah dibekukan. Qwen dan head berbagi perangkat saat training.
Jika OOM, tutup proses GPU lain, periksa peak, dan uji ulang di pilot.
Microbatch sudah satu jendela. Perubahan presisi atau blok perlu diuji ulang
dengan protokol konsisten. Cache fitur persisten belum disediakan.

## 5. Evaluasi, benchmark, dan inferensi WAV baru

Jalankan `infer-episode` pada dev dengan checkpoint/threshold kandidat, dan
bandingkan bundle memakai `qwen-diar score --pair REF HYP` untuk seluruh dev.
Pilih berdasarkan DER korpus collar 0. Gunakan struktur konfigurasi fixture
untuk membekukan enam ID test, checkpoint ketiga varian, threshold masing-masing
dan pemenang dev. Jika parameter baseline dev disimpan sebagai YAML NeMo,
berikan `--postprocessing PATH`. Simpan salinan config beserta hash model.

```bash
qwen-diar run-matrix data/locked/manifest.jsonl runs/gpu-matrix --config runs/frozen.json \
  --audio-root data/wav16k --qwen data/models/qwen --qwen-revision "$QWEN_REV" \
  --scicom data/models/scicom --scicom-revision "$SCICOM_REV" --nemo "$NEMO" \
  --device cuda:0 --dtype bfloat16 --warmup EPISODE_NON_TEST --repeats 3
qwen-diar score --pair data/gold/E017 runs/gpu-matrix/repeat-1/weighted/E017
```

Tambahkan satu `--pair` per episode untuk skor korpus pada kondisi yang sama.
`matrix.json` mencatat cakupan, urutan ulangan, RTF dan peak VRAM. Cek hasil
`timing.json`, `memory.json`, `run_metadata.json`, dan `state_trace.json`
saat menyerahkan bukti ke H06. Jika run gagal, periksa kondisi belum selesai
di laporan lalu gunakan direktori output baru saat mengulang.

Untuk WAV baru, jalankan ingest dan buat manifest satu episode terpisah dari
split penelitian. Gunakan slot lokal SPK0–SPK3 dan metadata WAV dari receipt.
Pilih `--checkpoint` dari run head yang sesuai dengan revisi Qwen dan dtype.
Hilangkan opsi checkpoint untuk jalur modular.

```bash
qwen-diar infer-episode data/new-episode.jsonl E_NEW runs/new-prediction \
  --audio-root data/wav16k --checkpoint runs/selected.pt --threshold 0.5 \
  --qwen data/models/qwen --qwen-revision "$QWEN_REV" \
  --scicom data/models/scicom --scicom-revision "$SCICOM_REV" --nemo "$NEMO" \
  --device cuda:0 --dtype bfloat16
```

Verifikasi yang tersedia saat ini adalah smoke test CPU di Linux. Pilot
checkpoint GPU dan pengulangan dari mesin bersih dilacak di H03–H08.
