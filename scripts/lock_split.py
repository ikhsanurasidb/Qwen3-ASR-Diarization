"""Lock a human-reviewed corpus split and record its inputs."""

import argparse
import csv
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from qwen3_asr_diarization.contracts import ContractError, load_manifest, sha256_file
from qwen3_asr_diarization.ingest import audit_split

REQUIRED_COLUMNS = {
    "episode_id",
    "permission_status",
    "permission_reference",
    "include_status",
    "exclusion_reason",
}


def approved_ids(inventory: Path) -> set[str]:
    with inventory.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not REQUIRED_COLUMNS.issubset(rows.fieldnames or ()):
            raise ContractError("inventory must use the H01 CSV columns")
        seen = set()
        included = set()
        for row in rows:
            episode_id = (row["episode_id"] or "").strip()
            if not episode_id or episode_id in seen:
                raise ContractError("inventory episode IDs must be present and unique")
            seen.add(episode_id)
            status = (row["include_status"] or "").strip().lower()
            if status in {"included", "include"}:
                if (row["permission_status"] or "").strip().lower() != "confirmed" or not (
                    row["permission_reference"] or ""
                ).strip():
                    raise ContractError(
                        f"{episode_id}: included episode needs confirmed permission"
                    )
                included.add(episode_id)
            elif status in {"excluded", "exclude"}:
                if not (row["exclusion_reason"] or "").strip():
                    raise ContractError(f"{episode_id}: record the exclusion reason")
            else:
                raise ContractError(f"{episode_id}: mark inventory row included or excluded")
        return included


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--review-notes", type=Path, required=True)
    args = parser.parse_args()

    try:
        if not args.reviewer.strip() or not args.review_notes.read_text(encoding="utf-8").strip():
            raise ContractError("provide the reviewer and recorded audit decisions")
        if args.destination.exists():
            raise ContractError("choose a new output directory to preserve prior locks")
        args.destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".split-lock-", dir=args.destination.parent) as temporary:
            staging = Path(temporary)
            inventory = staging / "inventory.csv"
            inventory.write_bytes(args.inventory.read_bytes())
            included = approved_ids(inventory)
            bundle = staging / "lock"
            bundle.mkdir()
            manifest = bundle / "manifest.jsonl"
            manifest.write_bytes(args.manifest.read_bytes())
            episodes = load_manifest(manifest, args.audio_root, check_split=False)
            if included != {episode.episode_id for episode in episodes}:
                raise ContractError("manifest IDs must match the included inventory IDs")
            for episode in episodes:
                if not 1800 <= episode.duration_s <= 5400 or not 2 <= len(episode.person_ids) <= 4:
                    raise ContractError(f"{episode.episode_id}: episode is outside H01 criteria")
                if set(episode.speaker_map.values()) != set(episode.person_ids):
                    raise ContractError(
                        f"{episode.episode_id}: speaker map omits audited identities"
                    )
                if episode.draft_speaker_slots:
                    raise ContractError(f"{episode.episode_id}: use the pre-model manifest")
            report, valid = audit_split(episodes)
            if not valid:
                raise ContractError(
                    "resolve identity intersections or duplicates with qwen-diar audit-split"
                )
            counts = Counter(episode.split for episode in episodes)
            if counts["test"] != 6 or not counts["train"] or not counts["dev"]:
                raise ContractError("require train, gold dev, and exactly six gold test episodes")
            record = {
                "schema_version": 1,
                "locked_at": datetime.now(UTC).isoformat(),
                "reviewer": args.reviewer,
                "manifest_sha256": sha256_file(manifest),
                "inventory_sha256": sha256_file(inventory),
                "review_notes_sha256": sha256_file(args.review_notes),
                "audit": report,
            }
            (bundle / "split-lock.json").write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            bundle.rename(args.destination)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"lock-split: {exc}\n")
    print(args.destination)


if __name__ == "__main__":
    main()
