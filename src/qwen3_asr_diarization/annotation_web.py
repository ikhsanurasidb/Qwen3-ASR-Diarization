"""Loopback media server for the single-episode annotation editor."""

import argparse
import sys
import wave
from array import array
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI

from qwen3_asr_diarization.annotations import AnnotationStore, Record
from qwen3_asr_diarization.contracts import (
    ContractError,
    parse_episode_record,
    validate_episode_audio,
)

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


def create_app(
    database: Path, audio_root: Path, episode_id: str, static: Path | None = None
) -> "FastAPI":
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    store = AnnotationStore(database)
    root = audio_root.resolve()
    initial = store.read(episode_id)
    episode = parse_episode_record(initial["episode"], 1)
    frames, width = validate_episode_audio(episode, root)
    if width != 2 or frames != initial["episode"]["sample_count"]:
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

    @app.get("/api/episode")
    def snapshot() -> Record:
        state = store.read(episode_id)
        # The editor needs local speaker slots but not global corpus identity.
        return {
            **state,
            "episode": {
                key: state["episode"][key]
                for key in ("episode_id", "sample_rate_hz", "sample_count")
            },
            "speakers": list(state["episode"]["speaker_map"]),
        }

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

    if static is not None:
        app.mount("/", StaticFiles(directory=static, html=True))
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("episode_id")
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--static", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        import uvicorn
    except ImportError:
        parser.exit(1, 'Install the web profile with python -m pip install -e ".[web]"\n')
    try:
        if not args.database.is_file():
            raise ContractError("import the episode with qwen-diar annotations first")
        app = create_app(args.database, args.audio_root, args.episode_id, args.static)
    except (ContractError, OSError) as exc:
        parser.exit(1, f"annotation web: {exc}\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
