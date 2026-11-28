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

Label menu mengikuti dokumentasi Cloudflare per akhir 2026 (Tunnels kini di **Networking**,
tab *Public Hostname* menjadi **Routes**, Access di **Access controls**). Kerjakan urut:
Access dibuat **sebelum** route tunnel, sesuai saran Cloudflare, agar subdomain tidak
sempat terbuka tanpa proteksi.

**1.1 Domain aktif.** Di dashboard, `haisan.my.id` harus berstatus *Active*. Jika belum,
tambahkan domain, lalu ganti nameserver di registrar `.my.id` ke dua nameserver yang
diberikan Cloudflare dan tunggu sampai aktif. Hapus record DNS lama bernama `diar` bila ada.

**1.2 Organisasi Zero Trust (sekali per akun).** Buka **Zero Trust**, pilih *team name*
(ID internal, mis. `haisan`), pilih paket **Free**. Cloudflare tetap meminta data pembayaran
untuk paket Free, tetapi tidak menagih.

**1.3 Login dengan kode email.** **Zero Trust → Integrations → Identity providers →
Add new identity provider → One-time PIN**. (Untuk organisasi baru One-time PIN tidak lagi
ditambahkan otomatis.)

**1.4 Kunci subdomain dengan Access.** **Zero Trust → Access controls → Applications →
Create new application → Self-hosted and private**:
- Nama aplikasi bebas, mis. `qwen-diar`.
- **Add public hostname**: subdomain `diar`, **Domain** `haisan.my.id`.
- **Access policies → create a new policy**: action *Allow*, aturan *Include → Emails*,
  isi email Anda (tambahkan email pembimbing bila perlu).
- Identity provider: pilih **One-time PIN** (boleh aktifkan *Apply instant authentication*).
- **Session Duration**: mis. 24 jam → **Create**.

**1.5 Buat tunnel dan ambil token.** **Networking → Tunnels → Create a tunnel**
(pilih *Cloudflared* bila ditanya), nama `qwen-diar` → **Create Tunnel**. Di halaman
instalasi pilih Debian/Linux 64-bit, salin perintahnya, dan ambil **token**, yaitu string
panjang (diawali `eyJ`) di akhir perintah. **Jangan jalankan perintahnya** di laptop; skrip
di instance yang menjalankan `cloudflared`. Status tunnel tetap *Inactive* sampai instance
vast.ai hidup, jadi lanjutkan saja.

**1.6 Arahkan subdomain ke dashboard.** **Networking → Tunnels → qwen-diar → tab Routes →
Add route → Published application**: subdomain `diar`, **Domain** `haisan.my.id`, path
kosong, **Service URL** `http://localhost:18080` → **Add route**. Record DNS dibuat otomatis.

**1.7 Simpan token** sebagai `CF_TUNNEL_TOKEN` di template vast.ai (langkah 3). Setelah
instance jalan, tunnel berstatus **Healthy** di **Networking → Tunnels**. Membuka
`https://diar.haisan.my.id` akan meminta kode email (Access), lalu login Caddy, lalu dashboard.

Token setara password untuk subdomain ini. Jika bocor, hapus tunnel, buat baru (1.5–1.6), dan
perbarui `CF_TUNNEL_TOKEN` di `/workspace/qwen-diar.env`.

## 2. Sekali saja: repo dan token GitHub

Push commit terbaru ke GitHub, karena instance meng-clone dari sana:

```bash
git push origin main
```

Repo ini privat, jadi instance butuh **fine-grained token** yang hanya bisa membaca repo ini.
GitHub: **Settings → Developer settings → Personal access tokens → Fine-grained tokens →
Generate new token**.

| Kolom | Isi |
|---|---|
| Token name | `vastai-qwen-diar-readonly` |
| Resource owner | `ikhsanurasidb` |
| Expiration | mis. 90 hari |
| Repository access | **Only select repositories** → `Qwen3-ASR-Diarization` |
| Repository permissions | **Contents: Read-only** (Metadata: Read-only ikut otomatis) |

Izin lain dan *Account permissions* biarkan **No access**. Salin token (`github_pat_...`);
token hanya ditampilkan sekali. Jika bocor, **Revoke** di halaman yang sama dan buat baru.

## 3. Sewa RTX 5090 di vast.ai

Buat **template** (Templates → New), visibilitas **Private** karena berisi token:

| Kolom | Isi |
|---|---|
| Image | `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` |
| Launch mode | **SSH** (interactive shell, centang *Use direct SSH connection*) |
| Disk | **minimal 150 GB**, 200 GB jika ingin longgar (rincian di bawah) |
| Environment | `-e GH_TOKEN=<token langkah 2> -e CF_TUNNEL_TOKEN=<token langkah 1.5> -e WEB_PASSWORD=<min. 12 karakter> -e WEB_USER=admin` |
| On-start script | lihat di bawah |

On-start script (salin persis). Token diambil dari variabel `GH_TOKEN`, jadi tidak tertulis
di skrip; jika repo suatu saat publik, cukup kosongkan `GH_TOKEN`:

```bash
apt-get update -qq && apt-get install -y -qq git curl ca-certificates >/dev/null
mkdir -p /workspace
[ -d /workspace/Qwen3-ASR-Diarization/.git ] || git clone "https://${GH_TOKEN:+x-access-token:${GH_TOKEN}@}github.com/ikhsanurasidb/Qwen3-ASR-Diarization.git" /workspace/Qwen3-ASR-Diarization
bash /workspace/Qwen3-ASR-Diarization/deploy/vastai/onstart.sh
```

URL clone beserta token tersimpan di `.git/config` instance, sehingga `git pull` berikutnya
langsung jalan. Saat token kedaluwarsa, buat token baru lalu di instance:

```bash
git -C /workspace/Qwen3-ASR-Diarization remote set-url origin \
  "https://x-access-token:TOKEN_BARU@github.com/ikhsanurasidb/Qwen3-ASR-Diarization.git"
```

Rincian disk: image CUDA ~10 GB, venv ~15 GB, cache pip ~5–8 GB (hapus dengan
`pip cache purge`), model ~8,5 GB, audio YouTube asli ~7 GB, WAV 16 kHz ~12 GB, draf/checkpoint
~2–5 GB, dan cache fitur 6 layer untuk train+dev ~52 GB: total ~110 GB. Ukuran disk vast.ai
tidak bisa diubah setelah instance dibuat. Probe 24 layer hanya untuk subset kecil
(`--episodes`); untuk seluruh korpus butuh ~210 GB.

Saat memilih offer: filter **RTX 5090**, **Max CUDA ≥ 12.8**, reliability tinggi, dan
download speed besar (unduhan model dan YouTube). Buat password misalnya dengan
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

## 4. Cookies YouTube (wajib untuk ingest)

Halaman ingest menolak membuat antrean sebelum file cookies ada. YouTube juga sering
memblokir IP datacenter seperti vast.ai ("Sign in to confirm you're not a bot"). Ekspor cookies dari browser yang login YouTube (format Netscape `cookies.txt`, mis.
ekstensi *Get cookies.txt LOCALLY*) memakai akun khusus riset, lalu kirim dari laptop:

```bash
scp -P <PORT_SSH> cookies.txt root@<IP>:/workspace/Qwen3-ASR-Diarization/data/private/youtube-cookies.txt
```

Dashboard memakai salinan file ini untuk yt-dlp dan tidak pernah menimpanya.

## 5. Alur kerja di dashboard

Inventaris korpus (`inventory/inventory.csv`, 100 episode dengan split train/dev/test) otomatis
dipasang sebagai `data/inventory.csv` saat start pertama; lihat `inventory/README.md`.

Semua halaman ada di satu dashboard dengan menu di atas: Ingest, Teacher Draft, Inference,
Training. Editor anotasi dan viewer inferensi juga dibuka dari dashboard yang sama.

1. **Ingest (`/`)**: halaman membaca `data/inventory.csv` dan menampilkan status inventaris,
   cookies, yt-dlp dan FFmpeg. Tekan **Antrekan semua yang siap**; 100 episode diunduh satu
   per satu, dikonversi ke WAV 16 kHz di `data/wav16k`, dan dicatat di `data/receipts`.
   Antrean bertahan jika server restart, episode yang selesai dilewati.
2. **Teacher (`/teacher`)**: antrekan draf teacher untuk episode train (Sortformer saja
   atau lengkap dengan ASR + aligner Scicom). Hasilnya bisa dibuka di editor anotasi.
   - **Antrekan N yang belum diantrekan** menambahkan semua episode train yang belum punya
     draf, belum menunggu, dan tidak sedang berjalan. Episode yang gagal juga ikut
     dicoba ulang. Episode yang baru selesai di-ingest juga masuk ke sini.
   - **Tambah ke antrean** menambahkan satu episode yang dipilih.
   - Keduanya bisa dipakai saat GPU sedang training atau inference. Antrean diproses
     sesudah job yang berjalan selesai.
3. **Training (`/training`)**: mode *Teacher train-only* memakai semua draf teacher;
   progres, loss, VRAM dan log tampil langsung; tombol *Hentikan* menyimpan checkpoint
   sesudah update aktif. Panel **Resource** menampilkan pemakaian GPU, VRAM, daya dan
   suhu GPU, CPU, RAM, dan sisa disk, dengan grafik 10 menit terakhir (sampel tiap 2
   detik). CPU dan RAM dibaca dari batas cgroup container, bukan angka seluruh host.
4. **Inference (`/inference`)**: pilih *Sumber audio*:
   - *Episode inventaris*: semua split bisa dipilih, dengan test dan dev di atas. Untuk
     evaluasi pakai **test/dev**. Episode train diberi peringatan bias karena head
     sudah melihatnya saat training.
   - *Link YouTube*: tempel link video. Kalau link-nya ada di inventaris dan sudah
     di-ingest, WAV yang ada dipakai ulang. Kalau tidak, audio diunduh dulu (status
     *Mengunduh*, perlu file cookies yang sama), lalu inference berjalan. Episode
     `YT-<id>` ini tidak pernah masuk inventaris, teacher, atau training.

   Hasilnya bisa dilihat di viewer.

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
| Error 1033 di browser | tunnel tidak tersambung: `tail /workspace/logs/tunnel.log`, cek token |
| Error 502 di browser | route tunnel tidak menunjuk `http://localhost:18080`, atau Caddy mati (`status.sh`) |
| Login terus ditolak | user/password di `/workspace/qwen-diar.env`, lalu `bash deploy/vastai/start.sh` |
| `driver supports CUDA 12.x` saat setup | sewa host dengan Max CUDA ≥ 12.8 |
| `dashboard did not answer` | `tail -50 /workspace/logs/app.log` |
| Ingest gagal "not a bot" | cookies di `data/private/youtube-cookies.txt` (langkah 4) |
| Model belum tersedia di halaman | `python deploy/vastai/download_models.py --data-root data` dengan venv aktif (`source .venv-gpu/bin/activate`) |
| OOM saat training | dashboard memakai window 180 s; uji `qwen-diar train-head ... --window-seconds 120 --stride-seconds 60` lewat SSH, dan pastikan tidak ada job GPU lain |

Revisi model yang diunduh tercatat di `data/models/REVISIONS.json`; daftar paket, commit dan
info GPU di `runs/*-vastai.txt` untuk bab metodologi.
