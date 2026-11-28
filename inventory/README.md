# Inventaris korpus (H01)

- `inventory.csv`: inventaris yang dibaca dashboard ingest, teacher dan `scripts/lock_split.py`.
  Satu baris per episode, dengan `proposed_split` train/dev/test, `show_id` dan `person_ids`
  pseudonim.
- `persons.csv`: pemetaan `person_id` → nama, jumlah episode dan split.
- `sources/`: daftar kurasi asli (episode + split) sebagai sumber.

Bangun ulang setelah mengubah sumber:

```bash
python3 scripts/build_inventory.py inventory/sources/episodes.csv inventory/sources/splits.csv
```

Skrip menolak episode ganda, URL tidak valid, lebih dari 4 pembicara, dan orang yang muncul di
lebih dari satu split, lalu memvalidasi hasil dengan parser ingestor yang sama.

Ringkasan: train 84 episode (81,73 jam), dev 10 (13,15 jam), test 6 (7,17 jam), 128 orang,
tidak ada orang lintas split. Setiap split berasal dari program berbeda.

Saat instance vast.ai start, `inventory.csv` disalin ke `data/inventory.csv` jika belum ada.
Salinan di `data/` tidak pernah ditimpa otomatis karena bisa memuat suntingan reviewer.
