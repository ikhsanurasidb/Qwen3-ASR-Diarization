"""CLI adapter for the local annotation store."""

import argparse
import json
import sqlite3
import sys
import wave
from pathlib import Path

from qwen3_asr_diarization.annotations import AnnotationStore, RevisionConflict, export_revision
from qwen3_asr_diarization.contracts import (
    ContractError,
    EpisodeRecord,
    IntervalRecord,
    load_intervals,
    load_manifest,
    load_uem,
    load_words,
    parse_interval_record,
    validate_episode_audio,
)


def _load_import_turns(
    path: Path, episode: EpisodeRecord, episodes: list[EpisodeRecord]
) -> list[IntervalRecord]:
    if path.suffix.lower() != ".rttm":
        return load_intervals(path, episodes, allow_empty=True)
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if len(fields) != 10 or fields[0] != "SPEAKER":
                raise ContractError(f"RTTM line {line_number}: expected a SPEAKER row")
            if fields[1] != episode.episode_id:
                continue
            try:
                start = float(fields[3])
                end = round(start + float(fields[4]), 10)
            except ValueError as exc:
                raise ContractError(f"RTTM line {line_number}: invalid time") from exc
            records.append(
                parse_interval_record(
                    {
                        "episode_id": episode.episode_id,
                        "kind": "speech",
                        "speaker_id": fields[7],
                        "start_s": start,
                        "end_s": end,
                        "provenance": "teacher",
                    },
                    line_number,
                    episode.duration_s,
                )
            )
    return records


def add_annotation_commands(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("annotations", help="Manage local annotation revisions.")
    parser.add_argument("database", type=Path)
    actions = parser.add_subparsers(dest="annotation_action", required=True)

    imports = actions.add_parser("import", help="Import one episode's annotation draft.")
    imports.add_argument("episode_id")
    imports.add_argument("manifest", type=Path)
    imports.add_argument("intervals", type=Path, help="Interval JSONL or teacher RTTM.")
    imports.add_argument("--audio-root", type=Path, required=True)
    imports.add_argument("--words", type=Path)
    imports.add_argument("--uem", type=Path)

    show = actions.add_parser("show", help="Read a revision as JSON.")
    show.add_argument("episode_id")
    show.add_argument("--revision", type=int)

    save = actions.add_parser("save", help="Save a JSON document produced by show.")
    save.add_argument("episode_id")
    save.add_argument("document", type=Path)
    save.add_argument("--base-revision", type=int, required=True)
    save.add_argument("--operation-id", required=True)
    save.add_argument("--author", required=True)
    save.add_argument("--finalize", action="store_true")

    export = actions.add_parser("export", help="Export a specific revision into a new directory.")
    export.add_argument("episode_id")
    export.add_argument("destination", type=Path)
    export.add_argument("--revision", type=int, required=True)


def run_annotation_command(args: argparse.Namespace) -> int:
    try:
        store = AnnotationStore(args.database)
        action = args.annotation_action
        if action == "import":
            episodes = load_manifest(args.manifest)
            episode = next((item for item in episodes if item.episode_id == args.episode_id), None)
            if episode is None:
                raise ContractError(f"unknown episode: {args.episode_id}")
            frames, width = validate_episode_audio(episode, args.audio_root)
            if width != 2 or frames != round(episode.duration_s * episode.sample_rate_hz):
                raise ContractError("annotation import requires PCM16 WAV and exact sample count")
            result = store.import_draft(
                episode,
                _load_import_turns(args.intervals, episode, episodes),
                load_words(args.words, episodes, allow_empty=True) if args.words else (),
                load_uem(args.uem, episodes) if args.uem else (),
            )
        elif action == "save":
            document = json.loads(args.document.read_text(encoding="utf-8"))
            if not isinstance(document, dict) or not {"turns", "words"} <= document.keys():
                raise ContractError("save document must contain turns and words")
            metadata = document.get("episode", {})
            if (
                not isinstance(metadata, dict)
                or metadata.get("episode_id", args.episode_id) != args.episode_id
            ):
                raise ContractError("save document belongs to another episode")
            if document.get("revision", args.base_revision) != args.base_revision:
                raise ContractError("document revision must match --base-revision")
            result = store.autosave(
                args.episode_id,
                base_revision=args.base_revision,
                operation_id=args.operation_id,
                author=args.author,
                turns=document["turns"],
                words=document["words"],
                reviewed_ranges=document.get("reviewed_ranges"),
                finalize=args.finalize,
            )
        else:
            result = store.read(args.episode_id, args.revision)
            if action == "export":
                export_revision(result, args.destination)
                print(args.destination)
                return 0
    except RevisionConflict as exc:
        print(f"annotations: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, sqlite3.Error, wave.Error) as exc:
        print(f"annotations: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
