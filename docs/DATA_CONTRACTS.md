# Kontrak data awal

Semua berkas teks memakai UTF-8. Waktu disimpan sebagai detik float relatif ke awal WAV episode. Interval selalu setengah terbuka `[start_s, end_s)`. JSONL berarti satu objek JSON per baris. Jangan menimpa anotasi manusia saat menghasilkan ulang prediksi otomatis.

## Inventory sumber

Inventory akuisisi adalah CSV, dengan header dan kolom izin di `HUMAN_DATA_INVENTORY.md`. `permission_status` harus dikonfirmasi manusia sebelum audio diproses. Simpan asal, hash SHA-256, status inklusi dan alasan eksklusi. Nama `person_id` bersifat pseudonim dan tetap lintas episode.

## Manifest episode — JSONL

Satu record per episode. `person_ids` berisi identitas global yang ditetapkan manusia. `speaker_map` memetakan slot lokal episode seperti `SPK0` ke person ID global. Split valid adalah `train`, `dev` atau `test`; satu person ID hanya boleh muncul dalam satu split. `audio_path` relatif ke root data, aman dari traversal, dan kontrak target adalah WAV mono 16 kHz. Validator memeriksa hash 64 digit heksadesimal, sample rate, channels, path dan keunikan episode.

```json
{"episode_id":"E017","show_id":"K03","person_ids":["P012","P053"],"speaker_map":{"SPK0":"P012","SPK1":"P053"},"split":"train","duration_s":2420.8,"audio_path":"wav16k/E017.wav","sample_rate_hz":16000,"channels":1,"audio_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
```

## Anotasi giliran / aktivitas — JSONL

`kind` adalah `speech`, `overlap` atau `silence`. Rentang pembicara berbeda boleh beririsan. Speech/overlap memerlukan local `speaker_id`; silence tidak. `text` opsional untuk interval aktivitas. `provenance` menyatakan sumber record, bukan tingkat kepastian.

```json
{"episode_id":"E017","start_s":10.88,"end_s":11.44,"kind":"speech","speaker_id":"SPK0","text":"iya, betul","provenance":"human"}
```

Konversi ke RTTM dilakukan dari interval speech/overlap dengan episode dan slot speaker yang diketahui. UEM disimpan terpisah agar region penilaian eksplisit dan bagian diam tidak hilang.

## UEM — JSONL

Setiap baris berisi `episode_id`, `start_s`, `end_s`. Untuk protokol utama gunakan seluruh episode `[0, duration_s)`, termasuk diam. UEM tidak memiliki speaker ID.

## Kata hasil transkripsi/alignment — JSONL

Satu kata asli per record. Simpan teks sebelum normalisasi, ID stabil, slot pembicara tunggal setelah atribusi, status alignment dan provenance. Jika alignment gagal, `start_s` dan `end_s` boleh null bersama `alignment_status="failed"`, namun kata tidak boleh dibuang. `overlap` metadata opsional.

```json
{"episode_id":"E017","word_id":"E017-W000001","text":"iya","start_s":10.88,"end_s":11.16,"speaker_slot":"SPK0","alignment_status":"aligned","provenance":"human","overlap":false}
```

## Metadata run — JSON

Setiap run memakai direktori output sendiri. Metadata mencakup schema version, run ID, status, timestamp ISO 8601 dengan zona waktu, revisi Git, konfigurasi efektif, environment, hash input dan lokasi artefak. Run gagal wajib menyimpan `failure_reason`. Status complete wajib menyertakan setidaknya satu artefak. Simpan versi model/scorer, perangkat, GPU/driver, dtype, timing, pemuatan model dan sumber ukur VRAM di environment/config atau artefak terstruktur terkait.

Fixture runnable tersedia pada `fixtures/`. Validasi bundle:

```sh
qwen-diar validate-bundle fixtures/manifest.jsonl fixtures/intervals.jsonl fixtures/uem.jsonl fixtures/words.jsonl fixtures/run_metadata.json
```

## Ingest dan audit split

Untuk setiap sumber lokal yang sudah diverifikasi di inventaris H01, jalankan
perintah berikut. Gunakan root audio di filesystem lokal yang mendukung hard
link, misalnya NTFS atau ext4.

```sh
qwen-diar ingest-audio "fixtures/fixture_silence_overlap_partial.wav" --audio-root "data/wav16k"
qwen-diar audit-split fixtures/manifest.jsonl --audio-root fixtures
```

Ingest mencetak JSON berisi SHA-256 sumber dan WAV hasil, jumlah sampel, durasi,
sample rate, jumlah kanal dan path relatif ke root audio. Simpan receipt untuk
melacak sumber. Impor ulang menggunakan WAV yang sama jika hash hasil konversi
sama. Untuk manifest, salin metadata WAV dari receipt dan tambahkan identitas,
pemetaan pembicara dan split usulan dari inventaris. Simpan sumber dan hasil
konversi di luar berkas yang dilacak Git.

Jalankan `qwen-diar audit-split MANIFEST --audio-root ROOT` untuk memeriksa WAV,
durasi, komponen terhubung lintas kanal, irisan orang di antara partisi dan
hash audio yang dipakai lebih dari sekali. Exit code 1 dengan laporan JSON
menandakan kebocoran identitas atau audio duplikat. Pindahkan seluruh komponen
ke satu partisi dan tinjau duplikat sebelum mengulang audit. Penetapan enam
episode test dan penguncian manifest tetap dilakukan di H02.

## Grid dan manifest latih

```sh
qwen-diar train-manifest fixtures/manifest.jsonl fixtures/intervals.jsonl > training.jsonl
```

Gunakan manifest dengan split yang sudah diperiksa. Keluaran menunjuk WAV utuh
melalui `audio_path`. Setiap record memuat `offset_sample`, `valid_samples`,
empat `speaker_slots`, serta `targets` dan `mask` untuk 750 frame (60 detik).
Jendela baru mulai tiap 30 detik selama onset masih berada di dalam WAV.
Waktu label dibulatkan ke sampel 16 kHz terdekat. Slot diurutkan menurut onset
aktif dalam jendela, onset pertama dalam episode, lalu ID. Gabungkan interval
pembicara yang sama sebelum menghitung aktivitas. Slot aktif jika bicara
mencakup sedikitnya setengah frame valid. Padding memiliki mask nol.

Gunakan `episode_frames(sample_count)` untuk evaluasi berurutan dengan grid
80 ms. Frame terakhir berhenti tepat di sampel akhir. State latih direset per
jendela, sedangkan evaluasi meneruskan state dalam satu episode.

## Atribusi kata

Panggil `attribute_words` dengan kata asli satu episode, jumlah sampel WAV,
urutan slot, dan satu baris probabilitas per frame valid dari grid 80 ms.
Metode `duration-majority` menjumlahkan durasi irisan di atas atau tepat pada
threshold. `mean-probability` merata-ratakan probabilitas dengan bobot durasi
irisan. Kedua metode memakai input yang sama.

Jika skor seri, pilih probabilitas tertinggi di frame yang memuat sampel
tengah kata, lalu ID slot terkecil. Jika timestamp rusak, caller dapat mencoba
ulang alignment dan memberikan rentang giliran atau blok dalam sampel lewat
`fallback_spans`, dengan `word_id` sebagai kunci. Jika rentang valid tetap
tidak ada, gunakan ID slot terkecil dan catat status `failed`. Hasil
mempertahankan ID, urutan, dan teks asli kata serta mencatat metode, overlap,
fallback dan pemakaian aturan seri. Bekukan aturan ini setelah tinjauan dev.

## Penyimpanan dan ekspor anotasi

A07 menyimpan satu snapshot per revisi dalam SQLite. Batas waktu internal
menggunakan sampel integer pada WAV PCM16 mono 16 kHz. Jalankan contoh
berikut dari root repo dengan nama database dan direktori ekspor baru.

```sh
qwen-diar annotations editor.sqlite import E_FIXTURE_001 fixtures/manifest.jsonl fixtures/intervals.jsonl --audio-root fixtures --words fixtures/words.jsonl --uem fixtures/uem.jsonl
qwen-diar annotations editor.sqlite show E_FIXTURE_001 > draft.json
qwen-diar annotations editor.sqlite save E_FIXTURE_001 draft.json --base-revision 1 --operation-id edit-001 --author annotator-01
qwen-diar annotations editor.sqlite export E_FIXTURE_001 export-rev2 --revision 2
```

Impor memeriksa WAV dan hash. Input giliran bisa berupa JSONL atau RTTM
teacher. Simpan draf teks ASR di JSONL giliran atau berikan JSONL kata melalui
`--words`. Kata berwaktu tanpa induk eksplisit ditetapkan hanya jika satu
giliran memiliki irisan terbesar. Kata seri, tanpa irisan, atau tanpa waktu
tetap tersedia untuk ditinjau. Impor ulang sumber yang sama mengembalikan
revisi terkini. Sumber yang berbeda untuk episode yang sama ditolak agar
koreksi tidak tertimpa.

Edit `turns` dan `words` dalam draf sebelum menyimpan. Pertahankan ID yang
sudah ada dan kirim urutan kata melalui `ordinal`. Kirim ulang payload dengan
ID operasi yang sama bila respons penyimpanan hilang. Jika versi dasar sudah
tertinggal, CLI keluar dengan kode 2. Ambil revisi terbaru melalui `show` dan
gabungkan perubahan secara eksplisit. Ini adalah API penyimpanan yang
nantinya dipanggil editor setelah jeda mengetik atau selesai menyeret batas.

Perubahan teks dan perubahan timestamp memiliki provenance sendiri. Kata yang
teksnya berubah tanpa penyesuaian timestamp atau berada di luar giliran induk
ditandai untuk ditinjau. Gunakan `--finalize` saat kedua daftar
`reviewed_ranges.diarization` dan `reviewed_ranges.transcript` sudah menutupi
seluruh episode dan semua kata sudah ditetapkan ke giliran tanpa review
tertunda. Simpan ulang sebagai revisi baru untuk mengoreksi snapshot lama.

Ekspor satu revisi eksplisit ke direktori baru. Paket memuat RTTM, UEM teks
dan JSONL, transkrip JSONL, SegLST, kata JSONL dan manifest dengan revisi
anotasi serta hash WAV. Status finalisasi ada di manifest. Jalur audio tetap
relatif pada root audio asli.

## Draf teacher offline

Jalankan smoke test CPU dengan fixture bawaan:

```sh
qwen-diar teacher-draft fixtures/manifest.jsonl E_FIXTURE_001 data/teacher-fixture --audio-root fixtures --fixture
qwen-diar annotations data/teacher-fixture.sqlite import E_FIXTURE_001 data/teacher-fixture/manifest.jsonl data/teacher-fixture/transcript.jsonl --audio-root fixtures --words data/teacher-fixture/words.jsonl --uem data/teacher-fixture/uem.jsonl
```

Untuk data riset, gunakan manifest terkunci dari H02 dan jalankan pada
workstation dengan profil `.[teacher,gpu]`. Siapkan snapshot lokal yang
ditinjau dan revisi yang cocok untuk Qwen serta Scicom. Berikan checkpoint
NeMo Streaming Sortformer v2.1 sebagai berkas `.nemo`.

```sh
qwen-diar teacher-draft data/locked/manifest.jsonl E017 data/drafts/E017 --audio-root data/wav16k --qwen models/qwen-snapshot --qwen-revision QWEN_REVISION --scicom models/scicom-snapshot --scicom-revision SCICOM_REVISION --nemo models/sortformer-v2.1.nemo --device cuda:0 --dtype bfloat16
```

Perintah menjalankan NeMo sekali per WAV dan ASR/alignment per blok maksimal
30 detik. Tahap model dimuat berurutan. Paket berisi RTTM, UEM, transkrip,
kata, probabilitas, keluaran ASR asli per blok, dan metadata versi teacher.
Kata dengan alignment gagal tetap ada. Slot teacher tambahan disimpan pada
`draft_speaker_slots` tanpa menambah identitas global. Koreksi slot itu di
editor sebelum finalisasi gold. Draf CPU hanya menerima WAV sintetis bawaan.
