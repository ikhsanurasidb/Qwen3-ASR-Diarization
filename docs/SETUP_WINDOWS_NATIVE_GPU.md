# Pilot GPU native Windows untuk RTX 5060

Jalur ini menggunakan Windows x64 dan PowerShell native. PyTorch menyediakan
wheel CUDA Windows. Kombinasi Python NeMo, Qwen, Scicom, dan MeetEval di bawah
adalah kandidat pilot proyek dan masih perlu dibuktikan di RTX 5060 Anda.
Jalankan pilot sebelum memakai environment ini untuk eksperimen skripsi.
[NVIDIA Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)

RTX 5060 desktop memiliki 8 GB VRAM menurut spesifikasi NVIDIA. Gunakan angka
aktual yang dilaporkan `doctor` dan ukur peak pada pilot serta audio dengan
durasi yang mewakili korpus. [Spesifikasi RTX 5060](https://www.nvidia.com/en-sg/geforce/graphics-cards/50-series/rtx-5060-family/)

## 1. Siapkan environment

Pasang driver NVIDIA Windows untuk RTX 5060, Python **3.12 x64**, Git,
FFmpeg/FFprobe, Node.js 22.12+ dengan npm, dan browser desktop. Untuk MeetEval,
siapkan Visual Studio Build Tools dengan **Desktop development with C++**,
MSVC x64/x86 dan Windows SDK jika pip perlu kompilasi dari sumber.
[Driver NVIDIA](https://www.nvidia.com/Download/index.aspx) ·
[Microsoft C++ Build Tools](https://learn.microsoft.com/en-us/cpp/overview/acquire-msvc?view=msvc-170)

Gunakan root checkout pada volume NTFS. Mulai dari venv baru agar instalasi
CPU sebelumnya tidak tercampur. Jalankan dari repo di PowerShell:

```powershell
nvidia-smi
py -3.12 -m venv .venv-native-gpu
$py = ".\.venv-native-gpu\Scripts\python.exe"
$qwen = ".\.venv-native-gpu\Scripts\qwen-diar.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -c requirements/windows-cuda128.txt -e ".[teacher,gpu,head,web,scoring]"
& $py -m pip check
& $qwen doctor --gpu --gpu-device cuda:0 --gpu-dtype bfloat16
npm --prefix annotation-web ci
npm --prefix annotation-web run build
```

Wheel yang dipilih membawa runtime CUDA 12.8. Pasang toolchain CUDA terpisah
hanya bila paket yang Anda kompilasi memerlukannya. Constraints mencegah pip
menukar wheel CUDA dengan build CPU saat memasang extras. Jika instalasi gagal,
catat nama paket dan pesan resolver/kompiler pertama sebelum mengganti versi.
Paket MeetEval 0.4.3 di PyPI terbit sebelum perubahan opsi build MSVC. File
constraints mengambil revisi upstream dengan perbaikan itu sehingga instalasi
memerlukan akses ke GitHub. Jika Anda sebelumnya gagal di tahap MeetEval,
ambil perubahan terbaru dengan `git pull`, buka **Developer PowerShell for VS**
dengan toolchain x64, lalu ulangi perintah `pip install -c` di venv yang sama.
Bukti kernel yang berhasil dimulai dengan `PyTorch CUDA build: 12.8` dan
diakhiri dengan `CUDA operation: passed`.
[Wheel resmi PyTorch 2.10](https://pytorch.org/get-started/previous-versions/) ·
[Perbaikan MSVC di MeetEval](https://github.com/fgnt/meeteval/commit/3c68127cf65dc4a071e03187fdcf723406395301)

## 2. Siapkan checkpoint lokal

Pilih dan simpan tiga commit SHA dari tab **Files and versions** pada
[Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B),
[Scicom](https://huggingface.co/Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo),
dan [Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1).
Ganti placeholder sebelum menjalankan blok berikut. Periksa kode
`data/models/scicom/align.py` dari revisi tersebut karena loader menjalankannya.

```powershell
$env:QWEN_REV = "ISI_COMMIT_QWEN"
$env:SCICOM_REV = "ISI_COMMIT_SCICOM"
$env:NEMO_REV = "ISI_COMMIT_NEMO"
@'
from os import environ
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download("Qwen/Qwen3-ASR-1.7B", revision=environ["QWEN_REV"], local_dir="data/models/qwen")
snapshot_download("Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo",
                  revision=environ["SCICOM_REV"], local_dir="data/models/scicom")
hf_hub_download("nvidia/diar_streaming_sortformer_4spk-v2.1",
                "diar_streaming_sortformer_4spk-v2.1.nemo",
                revision=environ["NEMO_REV"], local_dir="data/models/nemo")
'@ | & $py -
$nemo = "data/models/nemo/diar_streaming_sortformer_4spk-v2.1.nemo"
$model = @("--qwen", "data/models/qwen", "--qwen-revision", $env:QWEN_REV,
    "--scicom", "data/models/scicom", "--scicom-revision", $env:SCICOM_REV,
    "--nemo", $nemo, "--device", "cuda:0", "--dtype", "bfloat16")
```

## 3. Jalankan pilot penuh

Pilih cuplikan ujaran Indonesia satu pembicara sepanjang 2–15 detik yang Anda
boleh gunakan, misalnya rekaman suara sendiri. Sertakan teks yang diucapkan.
Pilot menjalankan setiap tahap di proses terpisah agar VRAM dilepas antar
tahap. Model dibaca dari snapshot lokal dalam mode offline.

```powershell
& $py scripts/gpu_pilot.py runs/rtx5060-native-pilot --speech "data/pilot.wav" --text "Isi kalimat yang benar benar diucapkan pada rekaman." @model
```

`report.json` mencatat tahap yang lulus atau gagal dan menyimpan log per tahap.
Pipeline harus melewati probe CUDA, teacher dengan kata berwaktu, impor dan
ekspor referensi, training satu update, resume, inferensi shared dan modular,
serta scoring keduanya. Peak VRAM dan durasi ada di log training serta
`shared/memory.json`, `modular/memory.json` dan `timing.json` masing-masing.
Nilai skor pilot hanya memeriksa bahwa pipeline tersambung.

Jika `doctor` lulus tetapi `teacher` gagal ketika memuat `.nemo`, kirim
`report.json` dan log tahap itu agar masalah NeMo native bisa diisolasi.
Jika `train` atau `shared` gagal dengan OOM, tutup proses yang memakai GPU dan
ulang dengan direktori pilot baru. Mulai dengan BF16 dan satu jendela latih
seperti pada pilot. Jika cuplikan singkat lulus, lanjutkan uji blok penuh
serta episode representatif sebelum memilih konfigurasi. Simpan
`packages.log` saat konfigurasi sudah berhasil.

## 4. Jalankan penelitian dari PowerShell

Gunakan [alur H01 dan H02](HUMAN_DATA_INVENTORY.md) untuk gathering, normalisasi,
dan penguncian split. Jalankan perintah anotasi dan editor seperti pada
[panduan Windows CPU](SETUP_WINDOWS.md#2-fixture-cpu-dan-editor) dengan
executable venv GPU. Untuk command training, gunakan flag model yang
relevan dengan training, tanpa opsi Scicom. Setelah memilih checkpoint dan
threshold di dev, siapkan `frozen.json` sesuai [protokol eksperimen](EXPERIMENT_PROTOCOL.md).

```powershell
& $qwen teacher-draft data/locked/manifest.jsonl E017 data/drafts/E017 --audio-root data/wav16k @model
& $qwen train-head data/locked/manifest.jsonl data/train-labels.jsonl runs/block24.pt --audio-root data/wav16k --variant block24 --teacher-labels --qwen data/models/qwen --qwen-revision $env:QWEN_REV --nemo $nemo --device cuda:0 --dtype bfloat16 --updates 1
& $qwen infer-episode data/locked/manifest.jsonl E_DEV runs/dev-prediction --audio-root data/wav16k --checkpoint runs/block24.pt @model
& $qwen score --pair data/gold/E_DEV runs/dev-prediction
& $qwen run-matrix data/locked/manifest.jsonl runs/test-matrix --config runs/frozen.json --audio-root data/wav16k --warmup E_NON_TEST --repeats 3 @model
```

Untuk inferensi pada audio baru, ingest audio dan buat manifest satu episode
di luar manifest penelitian, lalu jalankan `infer-episode` dengan checkpoint
yang dipilih di dev. Jalur modular dijalankan dengan menghilangkan opsi
`--checkpoint`. Gunakan kebijakan perangkat, presisi, dan postprocessing
baseline yang sama sepanjang evaluasi.
