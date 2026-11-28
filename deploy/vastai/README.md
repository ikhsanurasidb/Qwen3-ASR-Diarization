# Deploy ke vast.ai (RTX 5090) dengan Cloudflare Tunnel

Hasil akhirnya satu dashboard di **https://diar.haisan.my.id** untuk seluruh alur:
ingest YouTube (`/`), draf teacher Sortformer (`/teacher`), training (`/training`), dan
inferensi (`/inference`). Tidak ada port vast.ai yang dibuka ke internet.

```
Browser ──HTTPS──▶ Cloudflare (Access, opsional) ──tunnel──▶ cloudflared
   └──▶ Caddy 127.0.0.1:18080 (login) ──▶ dashboard 127.0.0.1:8766 ──▶ GPU job
```

- **cloudflared** membuat koneksi keluar ke Cloudflare, jadi IP dan port instance tidak perlu
  dibuka dan HTTPS diurus Cloudflare.
- **Caddy** memberi login (basic auth) dan mengganti header Host ke `127.0.0.1`, karena
  dashboard hanya menerima Host lokal. Kode aplikasi tidak perlu diubah.
- **supervisord** menjalankan ketiganya dan menghidupkan ulang yang mati.

## 1. Sekali saja: Cloudflare

Domain `haisan.my.id` harus memakai nameserver Cloudflare (status *Active* di dashboard).

1. **Zero Trust → Networks → Tunnels → Create a tunnel → Cloudflared**, beri nama misalnya
   `qwen-diar`. Di langkah instalasi, salin token panjang setelah `--token` (jangan jalankan
   perintahnya; skrip yang menjalankan).
2. Tab **Public Hostname → Add**: subdomain `diar`, domain `haisan.my.id`, service
   **HTTP** `localhost:18080`. DNS dibuat otomatis.
3. **Disarankan:** **Zero Trust → Access → Applications → Add → Self-hosted**, domain
   `diar.haisan.my.id`, policy *Allow* untuk email Anda (login One-time PIN). Dengan ini
   orang lain bahkan tidak sampai ke halaman login Caddy. Gratis sampai 50 pengguna.

## 2. Sekali saja: repo

Push commit terbaru ke GitHub, karena instance meng-clone dari sana:

```bash
git push origin main
```

Jika repo privat, ganti URL clone di langkah 3 menjadi
`https://<TOKEN>@github.com/ikhsanurasidb/Qwen3-ASR-Diarization.git` (fine-grained token,
read-only, hanya repo ini).

## 3. Sewa RTX 5090 di vast.ai

Buat **template** (Templates → New) supaya sewa berikutnya tinggal klik:

| Kolom | Isi |
|---|---|
| Image | `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` |
| Launch mode | **SSH** (interactive shell) |
| Disk | **200 GB** (venv ~20 GB, model ~8 GB, WAV ~115 MB/jam, cache fitur ~26 GB, checkpoint) |
| Environment | `-e CF_TUNNEL_TOKEN=<token langkah 1> -e WEB_PASSWORD=<min. 12 karakter> -e WEB_USER=admin` |
| On-start script | lihat di bawah |

On-start script (salin persis):

```bash
apt-get update -qq && apt-get install -y -qq git curl ca-certificates >/dev/null
mkdir -p /workspace
[ -d /workspace/Qwen3-ASR-Diarization/.git ] || git clone https://github.com/ikhsanurasidb/Qwen3-ASR-Diarization.git /workspace/Qwen3-ASR-Diarization
bash /workspace/Qwen3-ASR-Diarization/deploy/vastai/onstart.sh
```

Saat memilih offer: filter **RTX 5090**, **Max CUDA ≥ 12.8**, reliability tinggi, dan
download speed besar (unduhan model dan YouTube). Template ini bisa dibuat privat agar
token dan password tidak terlihat orang lain. Buat password misalnya dengan
`openssl rand -base64 24`.

Boot pertama menjalankan `setup.sh` (sekitar 20–40 menit): paket sistem, Caddy,
cloudflared, Deno (untuk yt-dlp), Node 22, PyTorch 2.10 cu128, NeMo, Qwen-ASR, build editor
anotasi, dan unduhan model pada revisi yang dipatok. Pantau lewat SSH:

```bash
tail -f /workspace/logs/onstart.log
```

Selesai jika muncul `dashboard is up`. Buka **https://diar.haisan.my.id** dan login. Boot
berikutnya (setelah *stop → start*) langsung menyalakan layanan dalam hitungan detik.

> Tanpa template env: SSH ke instance, salin `deploy/vastai/qwen-diar.env.example` ke
> `/workspace/qwen-diar.env`, isi, `chmod 600`, lalu `bash deploy/vastai/onstart.sh`.

## 4. Cookies YouTube (hampir pasti dibutuhkan)

YouTube sering memblokir IP datacenter seperti vast.ai ("Sign in to confirm you're not a
bot"). Ekspor cookies dari browser yang login YouTube (format Netscape `cookies.txt`, mis.
ekstensi *Get cookies.txt LOCALLY*) memakai akun khusus riset, lalu kirim dari laptop:

```bash
scp -P <PORT_SSH> cookies.txt root@<IP>:/workspace/Qwen3-ASR-Diarization/data/private/youtube-cookies.txt
```

Dashboard memakai salinan file ini untuk yt-dlp dan tidak pernah menimpanya.

## 5. Alur kerja di dashboard

Inventaris korpus (`inventory/inventory.csv`, 100 episode dengan split train/dev/test) otomatis
dipasang sebagai `data/inventory.csv` saat start pertama; lihat `inventory/README.md`.

1. **Ingest (`/`)**: tempel URL YouTube yang izinnya sudah dikonfirmasi; WAV 16 kHz masuk
   ke `data/wav16k` dan inventaris.
2. **Teacher (`/teacher`)**: antrekan draf teacher untuk episode train (Sortformer saja
   atau lengkap dengan ASR + aligner Scicom). Hasilnya bisa dibuka di editor anotasi.
3. **Training (`/training`)**: mode *Teacher train-only* memakai semua draf teacher;
   progres, loss, VRAM dan log tampil langsung; tombol *Hentikan* menyimpan checkpoint
   sesudah update aktif.
4. **Inference (`/inference`)**: jalankan checkpoint pada satu episode dan lihat hasilnya
   di viewer.

Satu GPU job berjalan pada satu waktu; halaman aman di-refresh atau ditutup.

## 6. Operasi harian (via SSH)

```bash
cd /workspace/Qwen3-ASR-Diarization
bash deploy/vastai/status.sh     # layanan, GPU, disk
bash deploy/vastai/start.sh      # start / restart semua
bash deploy/vastai/stop.sh       # stop (job GPU berhenti setelah step aktif)
tail -f /workspace/logs/app.log  # log dashboard (juga tunnel.log, caddy.log)
```

**Update kode:** `git pull && bash deploy/vastai/setup.sh && bash deploy/vastai/start.sh`.
Setup aman diulang; komponen yang sudah ada dilewati.

**Backup:** semua hasil ada di `data/` dan `runs/` di dalam repo. Tarik ke laptop secara
berkala:

```bash
rsync -avP -e "ssh -p <PORT_SSH>" root@<IP>:/workspace/Qwen3-ASR-Diarization/runs ./vast-backup/
rsync -avP -e "ssh -p <PORT_SSH>" --exclude models root@<IP>:/workspace/Qwen3-ASR-Diarization/data ./vast-backup/
```

**Biaya:** *Stop* instance menghentikan biaya GPU, tetapi disk tetap ditagih dan data
tetap ada (GPU yang sama bisa saja disewa orang lain saat Anda stop). *Destroy* menghapus
semuanya, jadi backup dulu.

## 7. Troubleshooting

| Gejala | Cek |
|---|---|
| Error 1033 / 502 di browser | `tail /workspace/logs/tunnel.log`; token salah atau hostname tunnel tidak menunjuk `http://localhost:18080` |
| Login terus ditolak | user/password di `/workspace/qwen-diar.env`, lalu `bash deploy/vastai/start.sh` |
| `driver supports CUDA 12.x` saat setup | sewa host dengan Max CUDA ≥ 12.8 |
| `dashboard did not answer` | `tail -50 /workspace/logs/app.log` |
| Ingest gagal "not a bot" | cookies di `data/private/youtube-cookies.txt` (langkah 4) |
| Model belum tersedia di halaman | `python deploy/vastai/download_models.py --data-root data` dengan venv aktif (`source .venv-gpu/bin/activate`) |
| OOM saat training | dashboard memakai window 180 s; uji `qwen-diar train-head ... --window-seconds 120 --stride-seconds 60` lewat SSH, dan pastikan tidak ada job GPU lain |

Revisi model yang diunduh tercatat di `data/models/REVISIONS.json`; daftar paket, commit dan
info GPU di `runs/*-vastai.txt` untuk bab metodologi.
