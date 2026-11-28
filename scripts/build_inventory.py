"""Build the H01 inventory (inventory/inventory.csv) from the curated episode lists.

Inputs: an episode list (episode_id,title,url,duration_s,speakers with "|" between names)
and a split list (episode_id,program,split). Output columns follow the H01 template plus
the fields the ingestor, teacher and split lock read: proposed_split, show_id, person_ids.

Real names are replaced by stable pseudonymous person IDs (P001, ...) in the order people
first appear; inventory/persons.csv keeps the mapping. A person who appears in more than
half of a program's episodes is recorded as that program's host.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_asr_diarization.youtube_ingest import inspect_inventory

COLUMNS = [
    "episode_id",
    "show_id",
    "source_url",
    "source_title",
    "publication_date",
    "permission_status",
    "permission_reference",
    "permission_scope",
    "download_date",
    "local_audio_path",
    "sha256",
    "duration_s",
    "language",
    "host_person_ids",
    "guest_person_ids",
    "other_person_ids",
    "unique_speaker_count",
    "channel_count",
    "recording_conditions",
    "overlap_notes",
    "advertisement_or_inserted_speech",
    "include_status",
    "exclusion_reason",
    "reviewer",
    "review_date",
    "notes",
    "proposed_split",
    "person_ids",
]
SPLITS = {"train", "dev", "test"}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(handle)]


def show_id(program: str) -> str:
    slug = re.sub(r"[^A-Z0-9]+", "_", program.upper()).strip("_")
    if not slug:
        raise SystemExit(f"program name gives an empty show_id: {program!r}")
    return f"SHOW_{slug}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("splits", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("inventory"))
    parser.add_argument("--permission-reference", default="research-use-youtube-public")
    parser.add_argument(
        "--permission-scope",
        default="research: data gathering, annotation and model experiments",
    )
    args = parser.parse_args()

    episodes = read(args.episodes)
    splits = {row["episode_id"]: row for row in read(args.splits)}
    if len(splits) != len(read(args.splits)) or len({r["episode_id"] for r in episodes}) != len(
        episodes
    ):
        raise SystemExit("duplicate episode_id in an input file")
    if set(splits) != {row["episode_id"] for row in episodes}:
        raise SystemExit("the two input files list different episodes")
    episodes.sort(key=lambda row: row["episode_id"])

    people: dict[str, str] = {}
    speakers: dict[str, list[str]] = {}
    for row in episodes:
        names = [name.strip() for name in row["speakers"].split("|") if name.strip()]
        if len(set(names)) != len(names) or not 1 <= len(names) <= 4:
            raise SystemExit(f"{row['episode_id']}: expected 1-4 distinct speakers")
        for name in names:
            people.setdefault(name, f"P{len(people) + 1:03d}")
        speakers[row["episode_id"]] = names

    program_size = Counter(splits[e]["program"] for e in speakers)
    appearances: Counter[tuple[str, str]] = Counter(
        (splits[e]["program"], name) for e, names in speakers.items() for name in names
    )

    person_splits: dict[str, set[str]] = defaultdict(set)
    rows = []
    for row in episodes:
        episode = row["episode_id"]
        program, split = splits[episode]["program"], splits[episode]["split"]
        if split not in SPLITS:
            raise SystemExit(f"{episode}: split must be train, dev or test, got {split!r}")
        duration = float(row["duration_s"])
        if not math.isfinite(duration) or duration <= 0:
            raise SystemExit(f"{episode}: invalid duration")
        names = speakers[episode]
        hosts = [n for n in names if appearances[program, n] * 2 > program_size[program]]
        guests = [n for n in names if n not in hosts]
        for name in names:
            person_splits[people[name]].add(split)
        notes = []
        if not 30 * 60 <= duration <= 90 * 60:
            notes.append(f"duration {duration / 60:.1f} min outside the 30-90 min criterion")
        rows.append(
            {
                **dict.fromkeys(COLUMNS, ""),
                "episode_id": episode,
                "show_id": show_id(program),
                "source_url": row["url"],
                "source_title": row["title"],
                "permission_status": "confirmed",
                "permission_reference": args.permission_reference,
                "permission_scope": args.permission_scope,
                "duration_s": f"{duration:.2f}",
                "language": "id",
                "host_person_ids": "|".join(people[n] for n in hosts),
                "guest_person_ids": "|".join(people[n] for n in guests),
                "unique_speaker_count": str(len(names)),
                "include_status": "included",
                "notes": "; ".join(notes),
                "proposed_split": split,
                "person_ids": "|".join(people[n] for n in names),
            }
        )

    leaked = {p: s for p, s in person_splits.items() if len(s) > 1}
    if leaked:
        raise SystemExit(f"people appear in more than one split: {leaked}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    inventory = args.out_dir / "inventory.csv"
    with inventory.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.out_dir / "persons.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("person_id", "name", "episodes", "splits"))
        counts = Counter(name for names in speakers.values() for name in names)
        for name, person in people.items():
            writer.writerow((person, name, counts[name], "|".join(sorted(person_splits[person]))))

    # Validate with the same parser the ingest dashboard uses.
    parsed, errors = inspect_inventory(inventory)
    if errors or not all(item["eligible"] for item in parsed):
        raise SystemExit("ingestor rejected the inventory: " + "; ".join(errors))
    totals: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for item in parsed:
        totals[item["split"]][0] += 1
        totals[item["split"]][1] += item["duration_s"] / 3600
    for split in ("train", "dev", "test"):
        count, hours = totals[split]
        print(f"{split:5s} {int(count):3d} episodes {hours:6.2f} h")
    print(f"{len(people)} people, no person in more than one split -> {inventory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
