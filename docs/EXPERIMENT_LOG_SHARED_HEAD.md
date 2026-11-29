# Log Eksperimen: Shared Diarization Head (Qwen3-ASR → Streaming Sortformer)

Dokumen ini mencatat semua percobaan melatih *shared head* dari awal sampai terbaru,
termasuk yang gagal, supaya perbaikan berikutnya tidak mengulang jalan yang sama.

**Arsitektur yang dicoba.** Fitur encoder Qwen3-ASR-1.7B (beku, grid 80 ms) →
adapter → back-end Streaming Sortformer v2.1 (transformer NeMo 18 layer + classifier
4 slot + speaker cache AOSC). Tujuannya satu encoder (Qwen) dipakai bersama untuk ASR
dan diarization, tanpa encoder NEST milik Sortformer.

**Data.** 84 episode train podcast Indonesia, label = *pseudo-label* teacher (draf
Sortformer asli), bukan label manusia. Evaluasi utama: EP132 (91,6 menit) dibandingkan
dengan RTTM pipeline **Modular** (Qwen ASR + Sortformer asli). Angka DER di bawah
adalah DER terhadap Modular (frame 10 ms, tanpa collar, `scripts/compare_rttm.py`),
bukan skor resmi terhadap gold.

**Metrik yang dipakai.**

| Metrik | Arti |
|---|---|
| `prob std` per slot | Variasi probabilitas speaker antar-frame; ~0 = output datar (collapse). Sortformer asli ≈ 0,35–0,45. |
| `offset_share` | Porsi energi tiap frame yang berupa vektor rata-rata konstan; ~1,0 = semua frame hampir sama. Sortformer asli ≈ 0,34–0,58. |
| Pair AUC | Apakah cosine similarity pasangan segmen speaker sama > speaker beda. 0,5 = acak. "1 s" = rata-rata segmen 1 detik, "frame" = per frame 80 ms. |
| Speaker AUC (compare_rttm) | Diskriminasi SPK0 vs SPK1 dari `activity.npz`, bebas threshold. |
| Baseline satu-speaker | DER bila semua frame bicara dilabeli satu speaker. Model yang tidak lebih baik dari ini **tidak memisahkan speaker sama sekali**. Untuk EP132: 28,5% (VAD sempurna), ~34% (VAD model). |

---

## E0. Training ternyata menjalankan decoder ASR penuh

- **Masalah.** Training sangat lambat; ekstraksi fitur memakai `transcribe()`.
- **Dugaan akar masalah.** Fitur diambil lewat jalur transkripsi, sehingga decoder ASR
  ikut generate teks untuk tiap window walau hanya hidden state encoder yang dipakai.
- **Solusi.** Ekstraksi encoder-only (`encoder.encode`, commit `c01a941`), plus cek
  paritas `scripts/check_encode_parity.py`.
- **Hasil / bukti.** Paritas `PASS`: `max_abs_diff 0.0` di layer 8/12/... untuk tiap blok
  30 s. Fitur identik, decoder tidak lagi jalan.
- **Verdict.** ✅ Lebih baik (kecepatan); tidak mengubah kualitas.
- **Aksi berikutnya.** Lanjut training korpus.

## E1. Resep v2: head collapse menjadi satu speaker

- **Masalah.** Training 2 epoch dan smoke 300 update di EP113 → inference hanya
  mendeteksi **satu speaker**, padahal episode 2 speaker ("lebih parah").
- **Dugaan akar masalah.** Awalnya diduga bias classifier / threshold. Cek
  `sigmoid(slots.bias)` = [0,47, 0,48, 0,46, 0,42] → bias normal, jadi bukan itu. Dugaan
  kedua: variasi antar-frame mati di dalam head.
- **Percobaan.** `scripts/diagnose_head.py` (hook per tahap: input, adapter, tiap layer
  transformer, classifier) dibandingkan dengan Sortformer asli pada audio yang sama.
- **Hasil / bukti (EP113, checkpoint v2).**

  | tahap | temporal_std | offset_share |
  |---|---|---|
  | head input (Qwen mentah) | 0,788 | **0,743** |
  | adapter | 0,503 | 0,885 |
  | transformer.out | **0,0004** | **1,000** |
  | SPK0 / SPK1 prob std | **0,0001 / 0,0002** | — (aktif 100% / 0%) |
  | Sortformer asli SPK0 / SPK1 std | 0,452 / 0,421 | — |

  Loss turun 0,655 → 0,397, tapi model menang dengan mengeluarkan konstanta.
- **Akar masalah (terkonfirmasi).** Fitur Qwen mentah didominasi offset konstan (~74%
  energi); LayerNorm di transformer mempertahankan offset dan menghapus yang berubah
  antar-frame. Training lalu "mengunci" output datar.
- **Verdict.** ❌ Buruk (collapse total).
- **Aksi berikutnya.** Resep v3: standarisasi input + warmup head beku.

## E2. Probe speaker per layer Qwen

- **Masalah.** Apakah informasi speaker memang ada di fitur Qwen?
- **Percobaan.** `scripts/probe_speaker_layers.py`: classifier linear *per episode*
  (supervised, di dalam satu episode) dari tiap layer, 6 episode × 12 menit.
- **Hasil / bukti.**

  | fitur | akurasi frame | akurasi 1 s |
  |---|---|---|
  | layer 8 | 0,898 | **0,986** |
  | layer 12 | 0,917 | 0,965 |
  | layer 24 | 0,880 | 0,940 |
  | log-mel (baseline) | 0,836 | 0,969 |

- **Kesimpulan.** Layer 8 terbaik → varian `block08`. **Catatan penting (baru
  terlihat belakangan):** probe ini supervised per episode, jadi hanya membuktikan
  informasi speaker *bisa dipisahkan secara linear dengan label*, bukan bahwa speaker
  adalah geometri dominan fitur (yang dibutuhkan speaker cache tanpa label).
  Log-mel saja sudah 0,969 di 1 s, jadi probe ini terlalu mudah.
- **Verdict.** ⚠️ Menyesatkan sebagai bukti kelayakan.
- **Aksi berikutnya.** Pakai layer 8, jalankan v3.

## E3. Resep v3: standarisasi, head beku di awal, jadwal LR, alarm collapse

- **Masalah.** Collapse v2.
- **Solusi.** Standarisasi per layer per channel (`NORM_FLOOR` 0,05 × median std),
  100 update pertama hanya adapter (head beku), warmup 50 + cosine ke 0,1, clipping 1,0,
  diagnostik per update, `CollapseMonitor` (stop jika output datar). Commit `2714e2a`.
- **Hasil / bukti.**
  - Smoke EP113: hidup. Offset head input 0,743 → **0,006**; SPK0 std 0,224 (aktif 78%
    vs label 76%), SPK1 std 0,200 (17% vs 21%). transformer.out offset masih 0,934.
  - Korpus 5 epoch (`training-TEACHER-CORPUS-82bcb2c269d7`), EP132 vs Modular:
    **DER 46,2%** = miss 19,6 + FA 3,4 + confusion 23,2. Speaker AUC ~0,68 di 30 menit
    pertama, lalu turun ke **acak (0,26–0,57) setelah ~40 menit**. Slot kedua hanya
    9,7 menit (referensi 22,8 menit).
  - Diagnose EP132 (3 menit pertama): SPK1 aktif **0,5%** (Sortformer asli 20%).
- **Verdict.** ⚠️ Lebih baik dari v2 (tidak collapse), tapi masih buruk: DER 46% dan
  speaker kedua hampir hilang, makin parah di audio panjang.
- **Aksi berikutnya.** Cek apakah adapter bisa memetakan Qwen ke input asli Sortformer.

## E4. Probe pemetaan Qwen → NEST `encoder_proj`

- **Masalah.** Transformer Sortformer dilatih di atas embedding NEST. Bisakah fitur Qwen
  dipetakan ke sana, dan apakah identitas speaker dominan di geometri Qwen?
- **Percobaan.** `scripts/probe_nest_mapping.py`: ridge regression Qwen → NEST (R²), dan
  pair AUC tanpa supervisi pada show yang tidak dipakai fit.
- **Hasil / bukti.**

  | representasi | R² test | pair AUC 1 s |
  |---|---|---|
  | layer 8 | 0,135 | 0,614 |
  | layer 16 | **0,330** (terbaik) | 0,533 |
  | semua layer | 0,289 | 0,554 |
  | adapter v3 terlatih | — | **0,629** |
  | NEST encoder_proj | — | **0,795** |

- **Akar masalah (terkonfirmasi).** Identitas speaker **bukan geometri dominan** fitur
  Qwen (AUC ~0,6 vs NEST ~0,8), dan peta linear tidak bisa mereproduksi NEST (R² ≤ 0,33).
  Speaker cache Sortformer mengandalkan kemiripan embedding speaker yang sama, jadi
  head tidak punya pegangan.
- **Verdict.** ❌ Bukti bahwa input Qwen kurang cocok untuk back-end Sortformer.
- **Aksi berikutnya.** Coba adapter yang dilatih kontrastif supaya speaker dominan.

## E5. Probe adapter kontrastif (SupCon)

- **Masalah.** Bisakah adapter kecil yang dilatih kontrastif (frame speaker sama
  mendekat, beda menjauh) membuat speaker dominan?
- **Percobaan.** `scripts/probe_contrastive_adapter.py`, 57 episode fit, test pada show
  yang tidak pernah dilihat. Jenis: linear, dwconv (linear + konvolusi depthwise 9
  frame), conv besar.
- **Hasil / bukti (test show tak terlihat).**

  | representasi | pair AUC 1 s | pair AUC **frame** |
  |---|---|---|
  | layer 8 mentah (standar) | 0,612 | 0,534 |
  | linear adapter | 0,774 | 0,572 |
  | **dwconv adapter** | **0,786** | **0,646** |
  | conv adapter (2,5 M param) | 0,481 | 0,468 (overfit) |
  | NEST encoder_proj | 0,858 | **0,811** |

- **Kesimpulan.** Di level 1 detik adapter hampir menyamai NEST; **di level frame masih
  jauh** (0,646 vs 0,811). Sortformer memutuskan per frame 80 ms. Gap per frame ini
  ternyata yang paling menentukan (lihat E7–E8).
- **Verdict.** ⚠️ Perbaikan nyata di 1 s, belum cukup di per-frame.
- **Aksi berikutnya.** Integrasikan sebagai tahap 0 training (resep v4).

## E6. Resep v4: tahap 0 kontrastif + loss kontrastif tambahan + adapter dwconv

- **Masalah.** Geometri speaker adapter v3 lemah (AUC 0,629).
- **Solusi.** LayerNorm sebelum adapter; adapter dwconv (streaming exact lewat
  `StreamState.adapter_tail`); 3000 update tahap 0 (hanya adapter, SupCon, LR 1e-3);
  lalu diarization dengan loss kontrastif tambahan bobot 0,2. Total 5075 update
  (`training-TEACHER-CORPUS-2e791cc45285`). Sempat crash `NaN` di report JSON →
  diperbaiki dengan `json_safe` (`f554ca3`).
- **Hasil / bukti.**
  - Pair AUC adapter terlatih (probe NEST mapping): 0,629 → **0,735** (NEST 0,795).
  - EP132 vs Modular: **DER 34,0%** = miss 8,6 + FA 2,9 + confusion **22,6**. Speaker AUC
    0,681; long-form lebih stabil (AUC ~0,65 di kebanyakan window sampai akhir).
  - **Tapi baseline satu-speaker dengan VAD model ini = 34,6%.** Pemisahan speaker hanya
    menyumbang 0,6 poin. Slot kedua 3,8 menit (referensi 22,8).
  - Sweep threshold / argmax offline dari `activity.npz`: semua variasi **lebih buruk**
    (38–95%). Prob SPK1 datar ~0,37, tidak naik saat speaker kedua bicara → bukan
    masalah threshold.
  - Diagnose EP113 (episode **train**): SPK0/SPK1 std 0,123 / 0,119 (asli 0,45 / 0,42);
    SPK1 aktif 14% vs teacher 56%; transformer.17 offset **0,955**. Head bahkan tidak
    bisa fit label train-nya sendiri.
  - Loss diarization 0,457 → 0,383, masih turun pelan saat LR sudah di lantai.
  - Pair AUC adapter di window training 0,93–0,95 sepanjang training.
- **Dugaan akar masalah.** Dua kandidat: (1) head kurang dilatih (LR head 5e-5,
  ~2075 update diarization) atau (2) informasi speaker per frame memang kurang.
  Indikasi (1): adapter memisahkan speaker di window training (0,94) tapi head datar.
- **Verdict.** ⚠️ DER turun 46 → 34%, tapi hampir seluruhnya karena VAD membaik; secara
  diarization setara "semua orang satu speaker".
- **Aksi berikutnya.** Uji (1): latih head lebih keras dari checkpoint v4.

## E7. v5: lanjut dari v4 dengan LR head 4× (diarization saja)

- **Masalah.** Uji hipotesis "head kurang dilatih".
- **Solusi.** Fitur baru `--init-from` (bobot + statistik dari checkpoint lain, optimizer
  dan jadwal baru) dan `--head-lr` (commit `99a771b`). Run
  `training-TEACHER-CORPUS-7562dd89e091`: 3000 update, tanpa tahap kontrastif, head
  tidak dibekukan, LR head **2e-4**, bobot kontrastif 0,5.
- **Hasil / bukti.**
  - Loss 0,394 → **0,362** (turun pelan, tidak ada lompatan yang menandakan head mulai
    memakai identitas speaker).
  - Diagnose EP113 (train): SPK0 std 0,381 (membaik), transformer.17 offset 0,849
    (sedikit lega), tapi **SPK1 aktif 11,2% vs teacher 56%**.
  - Diagnose EP132: SPK1 aktif **0,9%**.
  - EP132 vs Modular: **DER 32,6%** = miss 6,3 + FA 3,2 + confusion **23,1**.
    Baseline satu-speaker 33,9%. Speaker AUC **0,459 (acak)**; slot kedua 1,8 menit.

- **Kesimpulan.** Hipotesis (1) gugur. Melatih head lebih keras hanya memperbaiki deteksi
  bicara (miss 8,6 → 6,3); diskriminasi speaker malah memburuk. Penyebabnya (2):
  informasi speaker per frame di fitur Qwen terlalu lemah untuk back-end Sortformer.
- **Verdict.** ❌ Buruk untuk diarization (VAD sedikit lebih baik).
- **Aksi berikutnya.** Lihat bagian akhir.

---

## Rangkuman perbandingan (EP132, 91,6 menit, vs Modular)

| run | DER | miss | FA | confusion | speaker AUC | slot ke-2 (ref 22,8 mnt) | baseline satu-speaker |
|---|---|---|---|---|---|---|---|
| v2 | collapse (satu speaker, output konstan) | | | | | | |
| v3 | 46,2% | 19,6 | 3,4 | 23,2 | 0,626 | 9,7 mnt | — |
| v4 | 34,0% | 8,6 | 2,9 | 22,6 | 0,681 | 3,8 mnt | 34,6% |
| v5 | 32,6% | 6,3 | 3,2 | 23,1 | 0,459 | 1,8 mnt | 33,9% |

**Confusion tidak pernah bergerak dari ~23%**, yaitu kira-kira seluruh porsi speaker
kedua. Semua perbaikan DER datang dari miss (deteksi bicara), bukan dari memisahkan
speaker.

## Rangkuman pelajaran

1. **Yang berhasil diperbaiki (masalah teknis):** jalur encoder-only, collapse karena
   offset konstan (standarisasi + head beku di awal), crash NaN, monitor collapse,
   tooling diagnosis (`diagnose_head`, `compare_rttm`, probe NEST, probe kontrastif).
2. **Yang tidak berhasil (masalah fundamental):** fitur Qwen3-ASR layer 8 tidak membawa
   identitas speaker per frame yang cukup kuat. Pair AUC per frame: Qwen mentah 0,53,
   adapter kontrastif terbaik 0,65, NEST 0,81. Back-end Sortformer (keputusan per 80 ms
   + speaker cache berbasis kemiripan embedding) butuh sinyal itu.
3. **Kesalahan evaluasi yang perlu dihindari:**
   - Probe supervised per episode (E2) terlalu mudah (log-mel saja 0,97) dan memberi
     rasa aman palsu. Ukur geometri **tanpa supervisi** dan **per frame** sejak awal.
   - Selalu bandingkan DER dengan **baseline satu-speaker**. DER 34% terlihat seperti
     kemajuan besar dari 46%, padahal setara tidak memisahkan speaker sama sekali.
   - Pair AUC di window training (0,94) jauh lebih optimis daripada show tak terlihat
     (0,735); jangan pakai angka training sebagai bukti.
   - Loss BCE ~0,38 hampir sama dengan "tahu kapan ada yang bicara, tidak tahu siapa";
     loss yang turun pelan di sekitar angka itu bukan tanda belajar speaker.
4. **Keterbatasan data:** label adalah pseudo-label Sortformer dan evaluasi terhadap
   Modular (juga Sortformer), sehingga semua angka condong menguntungkan NEST.

## The final what's next?

Urutan yang disarankan, dengan kriteria keputusan yang jelas:

1. **Probe speaker branch (paling murah, menentukan arah).** Jaringan kecil (~3–5 M
   param) di atas log-mel, grid 80 ms, dilatih (a) meniru NEST `encoder_proj` dan/atau
   (b) SupCon pada label teacher. Ukur pair AUC **per frame** di show tak terlihat,
   sendiri dan digabung dengan adapter Qwen.
   - ≥ ~0,78 per frame → sambungkan sebagai input kedua head (shared encoder tetap
     dipakai, tambahan biaya kecil). Retrain dari v4/v5 dengan `--init-from`.
   - Tetap ~0,65–0,70 → branch kecil tidak cukup; lanjut ke opsi 2 atau 3.
2. **Hybrid dengan NEST.** Masukkan `encoder_proj` NEST ke transformer (bersama atau
   menggantikan adapter Qwen). Hampir pasti bekerja karena itu jalur asli Sortformer,
   tapi menghilangkan sebagian besar penghematan shared encoder.
3. **Pakai pipeline Modular (Qwen ASR + Sortformer asli) sebagai jalur produksi**
   bila kualitas lebih penting daripada penghematan encoder. Shared head menjadi hasil
   negatif yang terdokumentasi (layak dimasukkan ke skripsi sebagai temuan).

Hal yang **tidak** perlu dicoba lagi: menambah epoch, menaikkan LR head, atau tuning
threshold dengan input Qwen saja (sudah diuji di E6–E7, confusion tidak bergerak).

Hal lain yang tertunda, prioritas rendah sampai poin 1 diputuskan: window training lebih
panjang dari 180 s untuk long-form, uji FIFO saja tanpa speaker cache, label gold untuk
evaluasi yang tidak bias ke NEST.
