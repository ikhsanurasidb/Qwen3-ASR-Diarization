# Form inventaris episode dan izin penggunaan — H01

Isi satu baris untuk setiap calon episode sebelum memproses atau membagikan audionya. Simpan dokumen izin/tautan sumber di lokasi dengan akses terbatas dan referensikan ID izin di inventory. Jangan menaruh audio pada repository kode.

## Kriteria seleksi awal

- Durasi episode 30–90 menit.
- 2–4 pembicara unik sepanjang episode.
- Podcast berbahasa Indonesia dan kualitas rekaman dapat dinilai.
- Penggunaan audio untuk pengumpulan data, anotasi dan eksperimen model telah diperiksa serta mendapat izin yang sesuai.
- Catat cuplikan iklan, musik, telepon, suara latar dan kemungkinan overlap.
- Gunakan `person_id` global untuk host/tamu yang muncul di episode atau kanal berbeda. Jangan memakai nama asli sebagai ID dalam artefak riset umum.

## Inventory CSV template

Salin header berikut ke CSV. `permission_status` wajib `confirmed` sebelum audio masuk ke pipeline. Episode yang ditolak tetap dicatat beserta alasannya.

```csv
episode_id,show_id,source_url,source_title,publication_date,permission_status,permission_reference,permission_scope,download_date,local_audio_path,sha256,duration_s,language,host_person_ids,guest_person_ids,other_person_ids,unique_speaker_count,channel_count,recording_conditions,overlap_notes,advertisement_or_inserted_speech,include_status,exclusion_reason,reviewer,review_date,notes
```

## Audit identitas

| person_id | Alias/internal description | Episode IDs | Roles/channels | Identity confidence | Evidence checked by | Notes |
|---|---|---|---|---|---|---|
| | | | | | | |

Periksa kemunculan ulang host/tamu dengan mendengarkan konteks yang cukup, bukan hanya mencocokkan nama pada deskripsi. Bila identitas belum pasti, tandai untuk adjudikasi dan jangan mengunci split terkait sampai ditinjau.

## Keputusan manusia yang masih perlu diisi

- Episode mana yang benar-benar tersedia dan izin penggunaan apa yang berlaku untuk masing-masing sumber?
- Siapa reviewer yang mengonfirmasi host/tamu lintas kanal dan kasus identitas yang tidak pasti?
- Apakah ada batas retensi, atribusi sumber atau pembatasan publikasi data yang harus dicatat?

Setelah baris inventaris terisi dan diverifikasi, lanjutkan A05 untuk inspeksi/konversi dan H02 untuk penguncian partisi. Enam episode test gold ditetapkan sebelum pelatihan atau seleksi model.

## H02 · Audit dan penguncian split

1. Periksa izin, dengarkan downmix, dan cocokkan `person_id` lintas kanal.
   Catat episode yang disertakan atau dikeluarkan. Gunakan `included` atau
   `excluded` pada `include_status`. Catat ID rujukan izin dan alasan
   eksklusi di CSV.
2. Buat manifest sesuai kontrak A02 dari receipt A05 dan daftar identitas.
   Tetapkan satu partisi untuk setiap komponen episode–pembicara. Pilih
   enam episode test dan kelompok dev terpisah sebelum pemodelan. Sebutan
   gold di sini merujuk episode yang ditetapkan untuk dianotasi pada H04.
3. Jalankan `qwen-diar audit-split data/proposed.jsonl --audio-root data/wav16k`.
   Tinjau laporan durasi, komponen lintas kanal dan hasil deduplikasi.
   Simpan keputusan audit dan alasan pemilihan dev/test di catatan privat.
4. Setelah pemeriksaan manusia selesai, jalankan perintah berikut.

```sh
python scripts/lock_split.py data/proposed.jsonl data/locked --inventory data/inventory.csv --audio-root data/wav16k --reviewer REVIEWER_ID --review-notes data/h02-review.md
```

Paket lock memuat manifest yang sudah diaudit, hash manifest, inventaris dan
catatan audit, serta durasi dan jumlah episode tiap split. Simpan inventaris
dan catatan asli bersama bukti izin di penyimpanan dengan akses terbatas.
Gunakan manifest paket tersebut untuk generasi draf dan jendela latih.
