"""Keep what diagnostic scripts print: a .txt copy next to their JSON report."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import TextIO


class Tee:
    """Write to the terminal and a file at the same time."""

    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def report_path(out: Path | None, runs: Path, name: str) -> Path:
    """The JSON report path: --out, or runs/diagnostics/<name>-<time>.json."""
    if out is None:
        out = runs / "diagnostics" / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def tee_stdout(report: Path) -> Path:
    """From now on, also copy stdout to <report>.txt; returns that path."""
    text = report.with_suffix(".txt")
    sys.stdout = Tee(sys.stdout, text.open("w", encoding="utf-8"))
    return text
