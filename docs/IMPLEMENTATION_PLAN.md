# Rencana implementasi Qwen3-ASR-1.7B untuk podcast Indonesia

**Hasil akhir** berupa pipeline yang menerima WAV episode utuh dan menghasilkan transkrip berlabel pembicara, RTTM, serta bukti kualitas dan biaya komputasi. Penelitian membandingkan tiga representasi encoder (RQ1), mengukur manfaat speaker cache saat pembicara kembali setelah jeda panjang (RQ2), dan membandingkan sistem bersama dengan baseline modular (RQ3).

Dasar metodologi adalah [Outline Skripsi, terutama Bab III–IV](Outline_Skripsi_Qwen3_ASR_1_7B.pdf). Nomor halaman di bawah merujuk ke [Panduan Pengerjaan Proyek](Panduan_Pengerjaan_Proyek_Qwen3_ASR_1_7B%20%282%29.pdf). Status tiket implementasi dicatat di bagian status terkini.

## Status pengerjaan

- **Selesai:** A01 fondasi paket dan CLI, A02 kontrak data, fixture dan validator, A03 protokol penelitian serta tabel hasil kosong.
- **Diimplementasikan:** A04 CI CPU Linux/Windows dan A05 ingest serta audit split. Pemeriksaan lokal Linux sudah berjalan. Job Windows menunggu eksekusi di GitHub Actions.
- **A06 selesai:** generator manifest latih dan grid evaluasi diverifikasi dengan fixture CPU.
- **A07 selesai:** penyimpanan revisi, deteksi konflik dan ekspor anotasi diverifikasi dengan fixture CPU.
- **A08 selesai:** editor draf lokal diverifikasi di Chromium dengan fixture overlap dan WAV sintetis 90 menit. Integrasi autosave dan scorer dilacak di A13.
- **A09 selesai:** DER/WER/cpWER diverifikasi pada fixture dengan hasil yang diketahui.
- **A10 siap pilot:** adapter Qwen, Scicom dan Sortformer tersedia. Shape dan alur shared encoder diperiksa dengan backend tiruan; checkpoint GPU menunggu H03.
- **A12 siap pilot:** draft teacher CPU lolos impor/ekspor editor dan scorer. Eksekusi checkpoint nyata menunggu workstation.
- **A13 selesai:** alur overlap, autosave, konflik dua klien, muat ulang dan ekspor ke scorer diverifikasi di Chromium.
- **A14 siap pilot:** grid sampel dan trace state speaker cache/FIFO lolos fixture CPU. Bobot NeMo asli menunggu H03.
- **A15 siap pilot:** tiga varian berlatih pada fixture CPU dan checkpoint weighted berhasil dilanjutkan. Validasi GPU menunggu H05.
- **A16 siap pilot:** shared, FIFO-only, modular dan dua atribusi menghasilkan paket yang dapat dinilai pada matriks sintetis CPU. Benchmark penelitian menunggu H06.
- **A17 selesai:** panduan Linux tersedia dari fixture CPU sampai operasi workstation GPU.
- **A18 selesai:** panduan PowerShell CPU, pilot GPU native RTX 5060, dan alternatif WSL2 tersedia. Verifikasi perangkat Windows menunggu H08.
- **A11 selesai:** kedua metode atribusi dan fallback diverifikasi dengan contoh panduan dan fixture CPU.
- **Menunggu input peneliti:** H01 inventaris dan izin sumber podcast. Form pengumpulan ada di [HUMAN_DATA_INVENTORY.md](HUMAN_DATA_INVENTORY.md). Kandidat dan status izin harus diberikan atau diverifikasi manusia sebelum audio nyata diproses.
- **H02 menunggu H01:** skrip penguncian dan format bukti audit tersedia. Partisi korpus dikunci setelah keputusan peneliti.

## Lingkungan dan cara mengambil tiket

| Lingkungan | Pekerjaan | Bukti selesai |
|---|---|---|
| VPS Linux tanpa GPU | Implementasi CLI, ingest, editor, scorer dan logika model memakai audio sintetis pendek, tensor kecil dan backend tiruan. | Alur fixture berjalan dengan profil dependensi ringan, tanpa unduhan bobot. |
| Windows native dan Linux CPU | Instalasi paket dasar, FFmpeg, editor, scoring, pemeriksaan tipe dan fixture dalam CI. | Checkout bersih pada kedua OS menghasilkan keluaran fixture yang sama, termasuk saat path berisi spasi. |
| Workstation Linux, Windows native (pilot), atau Windows dengan WSL2 | Teacher, shared encoder, NeMo, alignment, training, inferensi dan benchmark. | Operator menyimpan revisi komponen, log kernel GPU nyata, artefak tiap episode dan pengukuran perangkat. |

Target workstation pengguna adalah RTX 5060. Tetapkan kombinasi driver, wheel PyTorch/CUDA, dtype, kapasitas disk dan batch efektif berdasarkan pilot. Windows memiliki [jalur pilot GPU native](SETUP_WINDOWS_NATIVE_GPU.md) serta jalur WSL2 alternatif. Dukungan model di Windows native menunggu bukti pilot.

**A = Agent. H = Human in the Loop.** Kolom *Perlu* berisi pendahulu langsung. Ambil tiket segera setelah pendahulunya selesai. H01 dapat dimulai sejak hari pertama karena izin dan audit identitas memerlukan waktu. Setelah split dikunci, anotasi gold dapat berjalan bersamaan dengan pilot teknis.

## Gelombang 1 — Bisa dimulai langsung

| Tiket | Perlu | Pekerjaan | Kriteria selesai |
|---|---|---|---|
| A01 · Fondasi proyek | — | Siapkan Git, paket Python, CLI dan profil dependensi CPU, editor/scoring, teacher dan GPU (hlm. 2–3). | Instalasi CPU bersih dapat membuka bantuan CLI serta memeriksa FFmpeg/FFprobe. Pemeriksaan GPU tersedia sebagai perintah terpisah. |
| A02 · Kontrak data | — | Tetapkan ID episode, inventory, WAV, manifest JSONL, RTTM, UEM, giliran, kata dan metadata run. Definisikan unit serta interval absolut setengah terbuka. | Validator menerima fixture overlap dengan bagian diam dan blok akhir parsial. ID yatim, unit keliru dan interval di luar episode ditolak dengan alasan spesifik. |
| A03 · Protokol penelitian | — | Turunkan RQ1–RQ3 menjadi matriks eksperimen dan tabel kosong Bab IV (hlm. 17–22). | Tiap perbandingan menyebut variabel yang berubah, kontrol, unit analisis, penyebut, aturan seleksi serta artefak. Bedakan crash dari prediksi kosong yang sah. |
| H01 · Inventaris dan izin | — | Peneliti memilih episode berizin berdurasi 30–90 menit dengan 2–4 pembicara unik. | Inventaris memuat sumber, kanal, host/tamu lintas kanal, bahasa, durasi, suara tambahan, izin dan alasan eksklusi. |

## Gelombang 2 — Komponen dengan sedikit dependensi

| Tiket | Perlu | Pekerjaan | Kriteria selesai |
|---|---|---|---|
| A04 · CI Windows dan Linux | A01 | Otomatiskan format/lint, tipe, batas impor GPU dan smoke CLI. | Job CPU kedua OS memasang profil minimal dan menangani path berspasi. Pelanggaran batas impor menunjukkan tindakan perbaikan. |
| A05 · Ingest dan split | A02 | Konversi ke WAV PCM16 mono 16 kHz, rekam hash dan jumlah sampel, deteksi duplikat. Bentuk komponen graf episode–person_id (hlm. 4). | Host lintas kanal tetap satu partisi. Impor ulang aman. Laporan menunjukkan durasi dan irisan identitas setiap pasangan split. |
| A06 · Manifest dan grid | A02 | Bentuk jendela train 60 detik dengan stride 30 detik, target empat slot dan grid 80 ms (hlm. 6, 14). | Uji onset seri, overlap dua slot, padding dan frame akhir parsial. Urutan slot stabil per jendela. Iterator evaluasi mencakup setiap inti episode tepat sekali. |
| A07 · Penyimpanan anotasi | A02 | Buat impor pseudo-label, autosave berversi, deteksi konflik dan ekspor RTTM/UEM/transkrip. | Edit bertahan setelah buka ulang. Ekspor memakai satu revisi yang konsisten. Perubahan teks mempertahankan asal timestamp. |
| A08 · Antarmuka anotasi | A02 | Bangun pemutar, waveform/peaks episode panjang, zoom, seek, loop, trek per pembicara serta edit giliran/kata (hlm. 7–10). | Pada fixture overlap, anotator dapat menyimak irisan dan mengubah teks B tanpa menggeser batas atau teks A. |
| A09 · Scorer | A02 | Implementasikan DER dengan UEM, overlap aktif, collar 0 dan 0,25 detik. Hitung WER dan cpWER per episode serta korpus (hlm. 20). | DER identik 0%, hipotesis kosong 100% pada fixture bersuara collar 0. cpWER 0 untuk ID tertukar konsisten dan 1/3 untuk satu dari tiga kata hilang. Agregat memakai jumlah pembilang dan penyebut. |
| A10 · Antarmuka model | A02 | Definisikan adapter Qwen Transformers, aligner Scicom dan NeMo Streaming Sortformer v2.1 utuh. | Backend tiruan menelusuri satu forward encoder per blok untuk kedua cabang bersama. Alignment maksimal 30 detik per blok dan offset kembali ke waktu episode. Simpan teks asli dan revisi model. |
| A11 · Atribusi kata | A02 | Implementasikan duration-majority dan rata-rata probabilitas berbobot durasi irisan (hlm. 18). | Fixture di panduan menghasilkan SPK0 dan SPK1 sesuai metode. Seri dan kegagalan alignment punya fallback tercatat. Setiap kata asli tetap urut dan memiliki tepat satu slot. |
| A12 · Teacher offline | A02 | Bangun perintah untuk pseudo-RTTM dan draf transkrip/alignment (hlm. 5). | Fixture menghasilkan paket sesuai kontrak editor. Metadata membedakan revisi teacher, label otomatis dan koreksi manusia. |
| H02 · Kunci partisi | H01, A05 | Peneliti mendengar downmix, mengaudit identitas, lalu mengunci train, gold dev dan enam episode gold test sebelum pemodelan korpus. | Simpan hash daftar, jam aktual dan keputusan eksklusi. Irisan episode serta orang antarsplit kosong. Seluruh potongan mewarisi split induk. |

## Gelombang 3 — Integrasi dan panduan operator

| Tiket | Perlu | Pekerjaan | Kriteria selesai |
|---|---|---|---|
| A13 · Editor sampai scorer | A07, A08, A09 | Integrasikan alur impor → koreksi overlap → autosave → buka ulang → ekspor → skor (hlm. 11–12). | Rekaman alur dan keluaran scorer membuktikan batas, pembicara serta teks sama dengan edit yang disimpan. |
| A14 · Shared encoder dan state | A06, A10 | Petakan fitur Qwen 1024 ke grid 80 ms dan adapter 192 dimensi. Integrasikan Transformer Sortformer 18 lapis, classifier empat slot, FIFO dan speaker cache (hlm. 13–15). | Trace sintetis A–B–C–A menunjukkan reset antar-episode, state lintas inti, dan opsi FIFO saja. Padding tidak masuk riwayat. Right context baru masuk saat menjadi inti. |
| A15 · Trainer tiga varian | A14 | Implementasikan block24, block14 dan weighted sum softmax blok 8/12/16/20/24. Bekukan Qwen dalam mode eval. Tambahkan checkpoint dan resume. | Fixture membuktikan parameter yang berubah. BCE memakai logits mentah, mask inti valid dan penyebut empat kali jumlah frame valid. Jika fitur disimpan di disk, kunci hash audio, segmentasi, dtype dan revisi. |
| A16 · Runner dan benchmark | A03, A09, A11, A14 | Orkestrasi episode utuh dari WAV ke RTTM, probabilitas empat slot, kata, timing, memori dan metadata. | Dry run mencatat konfigurasi setiap kondisi, memeriksa panjang akhir terhadap WAV serta mendeteksi episode hilang. Pengukur mencakup decode sampai transkrip berlabel. |
| A17 · Panduan lengkap Linux | A01, A05, A12, A13, A15, A16 | Tulis langkah Bash dari checkout kosong untuk gathering, anotasi, training, evaluasi serta inferensi WAV baru. | Cantumkan prasyarat, venv dan lock, FFmpeg, akses model, driver/wheel, lokasi data/cache, perintah dan contoh input/output tiap tahap, checkpoint/resume, diagnosis OOM serta cara mengambil log. Sediakan jalur fixture CPU dan langkah workstation GPU. |
| A18 · Panduan lengkap Windows | A01, A05, A12, A13, A15, A16 | Tulis lima alur yang sama untuk Windows. Bedakan langkah PowerShell native, setup WSL2 dan perintah dalam distro. | Operator dapat memeriksa driver host dan CUDA guest, memetakan path data, membuka editor dari browser host dan memulihkan masalah izin/ruang. Sertakan contoh keluaran untuk jalur native CPU dan GPU WSL2. |

## Gelombang 4 — Anotasi manusia dan eksekusi GPU

| Tiket | Perlu | Pekerjaan dan keputusan manusia | Kriteria selesai |
|---|---|---|---|
| H03 · Pilot workstation | H02, A10, A14 | Operator menjalankan kernel GPU, Qwen, NeMo dan Scicom pada cuplikan yang sama. Periksa satu forward, bentuk tensor, drift waktu, klip A–B–C–A dan blok akhir. | Catat perangkat, revisi, dtype, VRAM, konfigurasi blok yang muat dan keputusan lanjut/perbaiki. Pisahkan kesalahan state mekanis dari prediksi head yang belum dilatih. |
| H04 · Pseudo-label dan gold | H02, A12, A13 | Jalankan teacher di workstation. Audit sampel train, lalu koreksi dev dan enam episode test secara utuh, termasuk overlap, giliran pendek dan kemunculan kembali. | RTTM, UEM dan teks per giliran terversi dengan log koreksi. Gold test terpisah dari seleksi model. |
| H05 · Training dan seleksi | A03, A15, H03, H04 | Periksa satu optimizer step dan overfit subset kecil. Latih tiga varian dengan seed, anggaran update dan kebijakan validasi sebanding. Pilih checkpoint/threshold berdasarkan DER korpus dev pada collar 0 s. | Simpan log gradien, Qwen beku, peak VRAM train dan skor tiap kandidat. Bekukan ketiga checkpoint, pemenang dev, baseline, normalisasi, aturan seri serta atribusi sebelum membuka test. |
| H06 · Matriks test dan benchmark | H05, A16 | Nilai ketiga varian untuk RQ1. Untuk RQ2 ubah hanya penggunaan speaker cache pada pemenang dev. Untuk RQ3 bandingkan dengan baseline modular pada ASR, decoding, aligner dan atribusi sebanding. Bandingkan juga dua aturan atribusi pada timestamp identik. | Seluruh enam episode memiliki keluaran valid. Jalankan ulang dari WAV tanpa cache offline, warm-up di luar test, urutan bergantian, GPU tersinkronisasi. Laporkan RTF korpus dari total waktu/durasi dan maksimum peak VRAM dengan metode ukur sama. |
| H07 · Analisis dan Bab IV–V | H06 | Peneliti menilai hasil H1–H3 per episode dan korpus. Audit salah atribusi serta kata hilang ketika overlap. | Tabel memuat miss, false alarm, confusion, WER/cpWER dan waktu tiap tahap. Untuk jeda melebihi FIFO, laporkan salah-slot per giliran kembali terdeteksi dan missed per seluruh giliran kembali. Tautkan angka ke run dan bahas batas generalisasi enam episode. |
| H08 · Verifikasi panduan | A17, A18, H05 | Operator lain mengikuti kedua panduan dari instalasi bersih di Linux dan Windows native pada RTX 5060. Gunakan WSL2 bila ingin memverifikasi jalur alternatif. Dapat berlangsung paralel dengan H06. | Simpan versi, perangkat, perintah, log dan artefak ingest → anotasi → training kecil → evaluasi → inferensi WAV baru. Perbaiki langkah yang gagal dan ulangi pada OS terkait sebelum menyatakan dukungan terverifikasi. |

## Aturan kontribusi dan review

1. **Satu commit untuk satu maksud.** Gunakan `type(scope): tujuan` untuk feat, fix, chore, refactor, docs dan test. Cantumkan ID tiket di body atau footer. Sertakan fixture regresi bersama perbaikannya. Pisahkan format massal, refactor dan perubahan perilaku bila masing-masing dapat ditinjau dan dikembalikan sendiri. Satu tiket boleh memiliki beberapa commit kecil.
2. **Mulai dengan kontrak yang dapat diperiksa.** Pada perubahan perilaku, sebut halaman spesifikasi, contoh input/output dan kriteria selesai. Versikan perubahan metodologi dan catat hasil terdahulu yang terdampak.
3. **Cegah kesalahan berulang di sumbernya.** Simpan reproduksi minimum, perbaiki API atau struktur yang memungkinkan kesalahan, cari kejadian lain dan tambahkan pemeriksaan yang gagal sebelum perbaikan. Contohnya, validator split menolak host lintas partisi, batas impor menjaga CLI CPU dari CUDA dan uji cakupan mendeteksi frame ganda. Gunakan catatan tertulis untuk keputusan yang masih memerlukan pertimbangan manusia.
4. **Jaga portabilitas.** Gunakan API path lintas OS, konfigurasi eksplisit dan pemuatan backend opsional saat diperlukan. CI menjalankan lint, tipe, validasi skema dan fixture CPU di Windows dan Linux. Uji sifat yang harus selalu benar, termasuk reset state, pelestarian urutan kata dan cakupan waktu.
5. **Review berdasarkan artefak.** Setiap PR menyebut tiket, perubahan perilaku, perintah, lingkungan, hasil aktual dan batas verifikasi. Lampirkan rekaman untuk editor, jawaban fixture untuk scorer, trace untuk state atau log perangkat untuk GPU. Tandai pekerjaan yang masih menunggu workstation dengan tiket H terkait.
6. **Handoff VPS ke workstation.** Kirim revisi kode, lock dependensi, konfigurasi, seed, manifest beserta hash dan perintah eksekusi. Operator mengembalikan run ID, konfigurasi efektif, log, metadata mesin dan lokasi artefak. Simpan audio dan bobot di penyimpanan data. Bedakan hasil fixture, CI per OS dan pengukuran GPU nyata di laporan.
