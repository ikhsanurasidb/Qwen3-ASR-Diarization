# Protokol eksperimen dan format tabel hasil

Dokumen ini membekukan desain analisis awal dari Outline Bab III–IV dan Panduan hlm. 17–22. Nilai hyperparameter yang ditandai **usulan awal** harus dipilih pada train/dev dan dicatat sebelum test dibuka.

## RQ1 — Representasi encoder

Bandingkan fitur Qwen blok 24, blok 14, dan weighted sum blok 8, 12, 16, 20, 24. Untuk setiap kandidat, latih adapter 1024→192, Transformer diarization dan classifier empat slot dengan seed, anggaran update, data, state dan kebijakan validasi sebanding. Weighted sum memakai lima logit scalar yang di-softmax. Bekukan Qwen dan pertahankan mode eval.

Seleksi checkpoint/threshold hanya memakai DER korpus gold dev dengan collar 0 s. Grid threshold 0.40/0.50/0.60 adalah usulan awal. Tetapkan aturan seri sebelum run, misalnya checkpoint lebih awal lalu threshold yang paling dekat ke 0.50. Bekukan ketiga checkpoint untuk RQ1 test. Jangan memilih ulang berdasarkan test.

## RQ2 — Speaker cache untuk pembicara yang kembali

Pakai bobot pemenang dev yang sama dan bandingkan FIFO+speaker cache dengan FIFO saja. Satu-satunya perubahan adalah pemakaian speaker cache. Pertahankan kapasitas FIFO, right context, batas blok, threshold dan semua bobot. Reset state di awal episode dan teruskan state sampai akhir episode.

Untuk analisis peristiwa, cari giliran referensi saat jarak dari akhir giliran sebelumnya oleh pembicara yang sama melebihi `fifo_frames × 0.08 s`. Gunakan satu pemetaan slot/referensi per episode dari DER collar 0 s. Pilih slot dengan durasi aktif terbesar selama giliran. Laporkan benar, salah-slot dan missed. Laporkan salah-slot per giliran kembali yang terdeteksi dan missed per seluruh giliran kembali. Tandai ambiguitas overlap dan seri.

## RQ3 — Sistem usulan dan baseline modular

Bandingkan sistem usulan terpilih dengan Qwen3-ASR-1.7B + NeMo Streaming Sortformer v2.1 utuh. Samakan audio, ASR/decoding, alignment Scicom, atribusi rata-rata probabilitas, dtype, perangkat dan kebijakan pemuatan bobot. Ukur RTF episode dari total waktu/durasi dan peak VRAM per episode. Benchmark utama dimulai dari WAV lokal dan mencakup decode, ekstraksi fitur, ASR, diarization, alignment, atribusi serta keluaran. Warm-up di luar test. Sinkronkan CUDA sebelum dan sesudah timer, reset peak allocator, jalankan pipeline bergantian. Bila memakai NVML, simpan interval polling dan baseline idle.

## Split, anotasi dan skoring

Tetapkan split menurut komponen graf episode–person_id agar satu orang tidak muncul pada lebih dari satu partisi. Pilih enam episode gold test sebelum pemodelan dan jangan gunakan untuk threshold atau checkpoint. Laporkan jumlah episode, jam, identitas dan alasan eksklusi pada setiap partisi.

Gold mencakup transkrip per giliran, identitas pembicara dan batas waktu. Simpan atribusi sumber label (`teacher`, `human`, `aligner`, `imported`) terpisah dari waktu yang telah diverifikasi manusia. Tetapkan normalisasi teks untuk kapitalisasi, tanda baca, angka dan filler pada dev. Keluarkan tag `[OVERLAP]` dari input scorer.

Hitung DER dengan UEM episode, `skip_overlap=False`, collar utama 0 s dan collar pendamping 0.25 s. Lakukan pemetaan hipotesis/referensi per episode. DER korpus adalah jumlah miss+false alarm+confusion dibagi jumlah speaker-seconds referensi. Hitung WER/cpWER korpus dengan menjumlahkan kesalahan lalu membaginya dengan total kata referensi. cpWER mengoptimalkan permutasi pembicara sekali per episode. Simpan pembilang, penyebut dan scorer version agar angka dapat dihitung ulang.

## Tabel Bab IV — template

Lengkapi per episode lalu agregasi dengan rumus korpus di atas. Jangan isi angka perkiraan.

| RQ | Kondisi | Episode | DER collar 0 | DER collar .25 | WER | cpWER | RTF | Peak VRAM GiB | Run ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| RQ1 | block24 | | | | | | | | |
| RQ1 | block14 | | | | | | | | |
| RQ1 | weighted | | | | | | | | |
| RQ2 | FIFO + speaker cache | | | | | | | | |
| RQ2 | FIFO only | | | | | | | | |
| RQ3 | proposed system | | | | | | | | |
| RQ3 | modular baseline | | | | | | | | |

| Analisis RQ2 | Total giliran kembali | Terdeteksi | Benar | Salah-slot | Missed | Salah-slot / terdeteksi | Missed / total |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIFO + speaker cache | | | | | | | |
| FIFO only | | | | | | | |

## Reproducibility record

Setiap baris hasil merujuk ke run ID dan menyimpan git revision, episode/audio hash, split manifest hash, seed, model revision, konfigurasi efektif, versi dependency/scorer, mesin, GPU/driver, dtype, backend attention, durasi audio, waktu per tahap, warm-up dan metode pengukuran VRAM. Pisahkan hasil fixture CPU dari pengukuran GPU.

## Scorer dari ekspor episode (A09)

Pasang profil `.[scoring]`. MeetEval dapat dibangun dari sumber bila wheel
untuk platform/Python tidak tersedia. Di Linux siapkan compiler C++ dan
header Python sesuai versi venv. Windows bisa menjalankan scorer dalam WSL2
bila toolchain native belum tersedia.

```sh
qwen-diar score --pair data/reference-E017 data/hypothesis-E017 --pair data/reference-E018 data/hypothesis-E018
```

Setiap direktori berisi manifest satu episode, `diar.rttm`, dan
`transcript.seglst.json`. Referensi juga memuat `uem.jsonl`. SegLST boleh
berisi satu segmen per kata jika timestamp kata tersedia atau satu segmen per
giliran. Pengurutan memakai onset, akhir, lalu urutan sumber saat seri.
DER menggunakan UEM referensi. WER/cpWER memakai teks lengkap yang diberikan.
Gunakan cakupan kata yang sama pada kedua ekspor jika UEM dipersempit.
Normalisasi `id-nfkc-casefold-v1` menghapus tag overlap, menormalkan Unicode,
huruf dan pemisah tanda baca, serta mempertahankan angka dan filler sebagai
token yang ditulis. Nilai `rate` berupa rasio, dan `null` jika penyebut nol.
Berkas hipotesis kosong yang valid adalah RTTM kosong dan SegLST `[]`.
Berkas hilang atau rusak menggagalkan run.

## Adapter model (A10)

`model_adapters.py` menerima blok PCM mono 16 kHz sampai 30 detik.
Qwen Transformers merekam token asli, teks sebelum normalisasi scoring,
jumlah posisi mel valid, serta aktivasi terpilih sebelum proyeksi dari
satu kali forward encoder saat generate. Adapter mengharapkan keluaran
packed `T × 1024` dan proyeksi `T × 2048`. Pemetaan waktu fitur dan pilot
paritas pada checkpoint asli dilakukan di A14/H03.

Scicom menerima urutan kata asli dan mengembalikan waktu episode. Kata
yang tidak bisa disejajarkan dipertahankan dengan alasan kegagalan.
NeMo memproses WAV episode utuh dalam mode streaming dengan batch satu
dan memotong probabilitas ke jumlah frame valid. Loader opsional menerima
checkpoint lokal. Gunakan snapshot Scicom yang kode `align.py`-nya telah
ditinjau karena loader menjalankan kode tersebut. Catat revisi snapshot
Qwen dan Scicom, serta SHA-256 checkpoint NeMo.

Rujukan upstream: [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR),
[Scicom Forced Aligner](https://huggingface.co/Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo),
dan [Streaming Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1).

## Grid fitur dan state shared head (A14)

Peta waktu menghitung pusat posisi dari hop 160 sampel dan tiga konvolusi
(kernel 3, stride 2, padding 1), dengan potongan internal 100 frame mel.
Tepi tiap potongan dipotong menurut audio valid. Indeks target selalu absolut
pada grid 1.280 sampel. Bobot irisan adalah jumlah sampel valid, termasuk saat
dua blok menyumbang ke satu frame target.

Head menerima fitur 1024, memproyeksikan ke 192, lalu menjalankan transformer
dan classifier empat slot di atas cache, FIFO, inti dan right context.
Hanya inti dipancarkan dan menjadi kandidat riwayat. State riwayat diputus
dari gradien. Jalur produksi memuat transformer 18 lapis serta classifier
dan operasi cache dari checkpoint NeMo target. Jalur fixture memakai head
kecil dan cache sintetis untuk memeriksa aliran state. H03 harus memeriksa
paritas token Qwen, bentuk tensor asli, serta perilaku updater NeMo.

## Training dan checkpoint (A15)

`train-head` menerima manifest, interval khusus train, dan jalur checkpoint.
`--updates` adalah jumlah langkah optimizer tambahan dengan `--resume`.
Akumulasi menggabungkan pembilang BCE dan jumlah slot valid dari semua
jendela sebelum menormalkan gradien. Qwen dimuat terpisah dalam mode eval
dan tidak terdaftar pada optimizer. Jalur ini mengekstrak fitur di tempat.
Checkpoint mencatat varian, hash manifest/label/NeMo, revisi dan dtype Qwen,
konfigurasi state, optimizer dan RNG. Head fixture menggunakan bobot sintetis
dan dilabeli sebagai fixture. Pemilihan berdasarkan dev serta pengukuran
training GPU dilaksanakan di H05.

## Inferensi dan matriks (A16)

`infer-episode` menerima manifest, ID episode, root WAV, direktori hasil,
dan opsi model. Berikan `--checkpoint` untuk shared head. Gunakan
`--fifo-only` untuk ablation cache dengan bobot dan parameter yang sama.
Opsi tanpa checkpoint menjalankan baseline NeMo modular.

`run-matrix` membaca konfigurasi beku berisi `episode_ids`, `selected`,
`modular_threshold` dan `variants` untuk ketiga varian. Setiap varian
memuat path checkpoint (relatif ke file konfigurasi atau absolut) dan
threshold. Konfigurasi menghasilkan lima kondisi unik yang memetakan
RQ1, RQ2, dan RQ3. Runner menyimpan SegLST kedua metode atribusi dari kata
dan waktu yang sama. Jika perlu menilai duration-majority, gunakan salinan
bundle dengan SegLST alternatif sebagai `transcript.seglst.json`.

Benchmark memuat model di dalam setiap episode untuk kedua jalur. Timer
mencakup validasi input, decode, model, alignment, atribusi dan penulisan
keluaran. CUDA disinkronkan pada batas pengukuran dan peak allocator dicatat.
Beri `--warmup` episode non-test di luar matriks untuk run model nyata.
Ulangan bernomor genap membalik urutan kondisi. RTF ringkasan dihitung dari
total waktu / total durasi. Run gagal mencatat kondisi belum selesai di
`matrix.json`. Gunakan direktori keluaran baru untuk menjalankan ulang.

Fixture CPU membuktikan pengemasan dan aliran eksperimen. Angka fixture
tidak digunakan untuk klaim model, performa GPU, atau kualitas riset.

Untuk pilot H03 sebelum training, ganti `--checkpoint` dengan
`--untrained-head block24` pada `infer-episode`. Bandingkan trace dengan
run kedua memakai `--fifo-only`. Keluaran ini menguji mekanik jalur dan
tidak digunakan sebagai hasil model yang telah dilatih.
