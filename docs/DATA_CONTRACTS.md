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
