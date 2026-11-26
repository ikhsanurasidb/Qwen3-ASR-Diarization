"""Loopback media server for the single-episode annotation editor."""

import argparse
import json
import sys
import wave
from array import array
from collections import defaultdict
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI

from qwen3_asr_diarization.annotations import (
    AnnotationStore,
    Record,
    RevisionConflict,
    export_revision,
)
from qwen3_asr_diarization.contracts import (
    ContractError,
    EpisodeRecord,
    load_manifest,
    parse_episode_record,
    validate_episode_audio,
)
from qwen3_asr_diarization.scoring import read_rttm, score_corpus

PEAK_BLOCK = 320


@lru_cache(maxsize=2)
def build_peaks(path: Path, digest: str, modified_ns: int, size: int) -> list[float]:
    """Read 20 ms min/max buckets in bounded chunks, retaining only the envelope."""
    peaks: list[float] = []
    with wave.open(str(path), "rb") as audio:
        while raw := audio.readframes(PEAK_BLOCK * 256):
            samples = array("h", raw)
            if sys.byteorder == "big":
                samples.byteswap()
            for start in range(0, len(samples), PEAK_BLOCK):
                block = samples[start : start + PEAK_BLOCK]
                peaks.extend((min(block) / 32768, max(block) / 32768))
    return peaks


def _media_app(
    episode: EpisodeRecord, sample_count: int, audio_root: Path
) -> "tuple[FastAPI, Callable[[], None]]":
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse

    root = audio_root.resolve()
    frames, width = validate_episode_audio(episode, root)
    if width != 2 or frames != sample_count:
        raise ContractError("editor requires PCM16 audio matching the imported sample count")
    path = (root / episode.audio_path).resolve()
    initial_stat = path.stat()
    fingerprint = (initial_stat.st_mtime_ns, initial_stat.st_size)

    def check_media() -> None:
        try:
            stat = path.stat()
        except OSError as exc:
            raise HTTPException(404, "WAV is unavailable") from exc
        if (stat.st_mtime_ns, stat.st_size) != fingerprint:
            raise HTTPException(409, "WAV changed; restart with the matching imported audio")

    app = FastAPI(title="Local annotation editor")

    @app.get("/api/audio", response_class=FileResponse)
    def audio() -> FileResponse:
        check_media()
        return FileResponse(path, media_type="audio/wav")

    @app.get("/api/peaks")
    def peaks() -> dict[str, object]:
        check_media()
        return {
            "duration": frames / episode.sample_rate_hz,
            "peaks": build_peaks(path, episode.audio_sha256, *fingerprint),
        }

    return app, check_media


def _mount_static(app: "FastAPI", static: Path | None) -> None:
    from fastapi.staticfiles import StaticFiles

    if static is not None:
        app.mount("/", StaticFiles(directory=static, html=True))


def create_app(
    database: Path,
    audio_root: Path,
    episode_id: str,
    static: Path | None = None,
    *,
    export_root: Path | None = None,
    reference: Path | None = None,
    author: str = "annotator-local",
) -> "FastAPI":
    from fastapi import HTTPException

    store = AnnotationStore(database)
    initial = store.read(episode_id)
    episode = parse_episode_record(initial["episode"], 1)
    app, check_media = _media_app(episode, initial["episode"]["sample_count"], audio_root)
    output = export_root or database.parent / f"{database.stem}-exports"

    def browser_state(state: Record) -> Record:
        # The editor needs local speaker slots but not global corpus identity.
        return {
            **state,
            "episode": {
                key: state["episode"][key]
                for key in ("episode_id", "sample_rate_hz", "sample_count")
            },
            "speakers": list(episode.speaker_slots),
            "draft_key": f"{database.resolve().as_posix()}:{episode.audio_sha256}:{episode_id}",
            "scoring_available": reference is not None,
            "read_only": False,
        }

    @app.get("/api/episode")
    def snapshot() -> Record:
        return browser_state(store.read(episode_id))

    @app.patch("/api/episode")
    def save(request: Record) -> Record:
        revision = request.get("base_revision")
        operation = request.get("operation_id")
        finalize = request.get("finalize", False)
        if (
            type(revision) is not int
            or not isinstance(operation, str)
            or type(finalize) is not bool
            or not isinstance(request.get("turns"), list)
            or not isinstance(request.get("words"), list)
        ):
            raise HTTPException(422, "invalid save request")
        check_media()
        try:
            state = store.autosave(
                episode_id,
                base_revision=revision,
                operation_id=operation,
                author=author,
                turns=request["turns"],
                words=request["words"],
                reviewed_ranges=request.get("reviewed_ranges"),
                finalize=finalize,
            )
        except RevisionConflict as exc:
            raise HTTPException(409, {"current_revision": exc.current_revision}) from exc
        except (ContractError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return browser_state(state)

    @app.post("/api/export/{revision}")
    def export(revision: int) -> Record:
        check_media()
        try:
            state = store.read(episode_id, revision)
            output.mkdir(parents=True, exist_ok=True)
            destination = output / f"revision-{revision}"
            if not destination.exists():
                export_revision(state, destination)
            result: Record = {"path": str(destination), "revision": revision}
            if reference:
                result["scores"] = score_corpus([(reference, destination)])["corpus"]
            return result
        except (OSError, ValueError, ImportError) as exc:
            raise HTTPException(422, str(exc)) from exc

    _mount_static(app, static)
    return app


def create_inference_viewer(
    bundle: Path, audio_root: Path, episode_id: str, static: Path
) -> "FastAPI":
    episodes = load_manifest(bundle / "manifest.jsonl")
    if len(episodes) != 1 or episodes[0].episode_id != episode_id:
        raise ContractError("prediction manifest must match the requested episode")
    episode = episodes[0]
    rate = episode.sample_rate_hz
    count = round(episode.duration_s * rate)
    app, _ = _media_app(episode, count, audio_root)
    # RTTM writes seconds at eight decimal places, including the clipped last frame.
    segments = read_rttm(bundle / "diar.rttm", episode_id, round(episode.duration_s, 8) + 1e-8)
    turns: list[Record] = []
    by_speaker: dict[str, list[Record]] = defaultdict(list)
    for index, segment in enumerate(segments):
        turn: Record = {
            "turn_id": f"inference-{index}",
            "speaker_id": segment.speaker,
            "kind": "speech",
            "start_sample": round(segment.start * rate),
            "end_sample": min(count, round(segment.end * rate)),
            "text": "",
            "text_source": "inference",
            "timing_source": "diarization",
        }
        turns.append(turn)
        by_speaker[segment.speaker].append(turn)

    words: list[Record] = []
    text_by_turn: dict[str, list[str]] = defaultdict(list)
    with (bundle / "words_attributed.jsonl").open(encoding="utf-8") as stream:
        for ordinal, line in enumerate(stream):
            item = json.loads(line)
            if item["episode_id"] != episode_id:
                raise ContractError("prediction word belongs to another episode")
            speaker = item.get("speaker_slot")
            start_s, end_s = item.get("start_s"), item.get("end_s")
            start = round(start_s * rate) if start_s is not None else None
            end = round(end_s * rate) if end_s is not None else None
            turn_id = None
            if start is not None and end is not None and 0 <= start < end <= count:
                best_overlap = 0
                for turn in by_speaker.get(speaker, []):
                    overlap = min(end, turn["end_sample"]) - max(start, turn["start_sample"])
                    if overlap > best_overlap:
                        best_overlap = overlap
                        turn_id = turn["turn_id"]
            if turn_id is not None:
                text_by_turn[turn_id].append(item["text"])
            words.append(
                {
                    "word_id": item["word_id"],
                    "turn_id": turn_id,
                    "ordinal": ordinal,
                    "text": item["text"],
                    "start_sample": start,
                    "end_sample": end,
                    "speaker_slot": speaker,
                    "needs_review": item["alignment_status"] != "aligned",
                }
            )
    for turn in turns:
        turn["text"] = " ".join(text_by_turn[turn["turn_id"]])

    @app.get("/api/episode")
    def snapshot() -> Record:
        return {
            "episode": {"episode_id": episode_id, "sample_rate_hz": rate, "sample_count": count},
            "turns": turns,
            "words": words,
            "speakers": sorted(by_speaker),
            "revision": 0,
            "finalized": False,
            "draft_key": "",
            "scoring_available": False,
            "read_only": True,
        }

    _mount_static(app, static)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("episode_id")
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--static", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export-root", type=Path)
    parser.add_argument(
        "--reference", type=Path, help="Optional reference bundle for scoring exports."
    )
    parser.add_argument("--author", default="annotator-local")
    args = parser.parse_args()
    try:
        import uvicorn
    except ImportError:
        parser.exit(1, 'Install the web profile with python -m pip install -e ".[web]"\n')
    try:
        if not args.database.is_file():
            raise ContractError("import the episode with qwen-diar annotations first")
        app = create_app(
            args.database,
            args.audio_root,
            args.episode_id,
            args.static,
            export_root=args.export_root,
            reference=args.reference,
            author=args.author,
        )
    except (ContractError, OSError) as exc:
        parser.exit(1, f"annotation web: {exc}\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
