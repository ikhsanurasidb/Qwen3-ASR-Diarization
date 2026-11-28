"""Sample GPU, CPU, memory and disk usage for the dashboard's resource monitor.

Inside a container (vast.ai), /proc shows the whole host, so CPU and memory are read
from the container's cgroup when it is available and fall back to /proc otherwise.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

CGROUP = Path("/sys/fs/cgroup")
GPU_FIELDS = (
    "index",
    "name",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "power.draw",
    "power.limit",
)


def _number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None  # "[N/A]" or "[Not Supported]"


def gpu_sample() -> list[dict[str, Any]]:
    binary = shutil.which("nvidia-smi")
    if not binary:
        return []
    try:
        output = subprocess.check_output(
            [binary, f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in output.strip().splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != len(GPU_FIELDS):
            continue
        index, name, util, used, total, temp, power, limit = values
        gpus.append(
            {
                "index": int(index),
                "name": name,
                "util_pct": _number(util),
                "mem_used_mib": _number(used),
                "mem_total_mib": _number(total),
                "temp_c": _number(temp),
                "power_w": _number(power),
                "power_limit_w": _number(limit),
            }
        )
    return gpus


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _meminfo() -> dict[str, int]:
    values = {}
    for line in (_read(Path("/proc/meminfo")) or "").splitlines():
        key, _, rest = line.partition(":")
        if rest.strip().endswith("kB"):
            values[key] = int(rest.split()[0]) * 1024
    return values


def memory_sample(cgroup: Path = CGROUP) -> dict[str, Any]:
    info = _meminfo()
    host_total = info.get("MemTotal")
    current, limit = _read(cgroup / "memory.current"), _read(cgroup / "memory.max")
    if current is None:  # cgroup v1
        current = _read(cgroup / "memory" / "memory.usage_in_bytes")
        limit = _read(cgroup / "memory" / "memory.limit_in_bytes")
    if current is not None and current.isdigit():
        used = int(current)
        stat = _read(cgroup / "memory.stat") or _read(cgroup / "memory" / "memory.stat") or ""
        for line in stat.splitlines():
            key, _, value = line.partition(" ")
            # Page cache that can be dropped is not real pressure.
            if key in {"inactive_file", "total_inactive_file"} and value.isdigit():
                used = max(0, used - int(value))
                break
        total = int(limit) if limit and limit.isdigit() else host_total
        if host_total and (total is None or total > host_total):
            total = host_total
        return {"used_bytes": used, "total_bytes": total, "source": "cgroup"}
    if host_total and "MemAvailable" in info:
        return {
            "used_bytes": host_total - info["MemAvailable"],
            "total_bytes": host_total,
            "source": "host",
        }
    return {"used_bytes": None, "total_bytes": None, "source": None}


def cpu_limit(cgroup: Path = CGROUP) -> float:
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    limit = float(count or 1)
    quota = (_read(cgroup / "cpu.max") or "").split()
    if len(quota) == 2 and quota[0].isdigit() and quota[1].isdigit() and int(quota[1]):
        limit = min(limit, int(quota[0]) / int(quota[1]))
    return limit


def cpu_seconds(cgroup: Path = CGROUP) -> tuple[float, str] | None:
    """Busy CPU-seconds consumed so far, from the cgroup or from /proc/stat."""
    for line in (_read(cgroup / "cpu.stat") or "").splitlines():
        key, _, value = line.partition(" ")
        if key == "usage_usec" and value.isdigit():
            return int(value) / 1e6, "cgroup"
    stat = (_read(Path("/proc/stat")) or "").splitlines()
    if stat and stat[0].startswith("cpu "):
        fields = [int(value) for value in stat[0].split()[1:]]
        idle = fields[3] + (fields[4] if len(fields) > 4 else 0)
        return (sum(fields[:8]) - idle) / os.sysconf("SC_CLK_TCK"), "host"
    return None


class ResourceMonitor:
    """Background sampler with a short in-memory history, shared by all viewers."""

    def __init__(self, disk: Path, interval: float = 2.0, history: int = 300):
        self.disk = disk
        self.interval = interval
        self.history: deque[dict[str, Any]] = deque(maxlen=history)
        self.lock = Lock()
        self.stop = Event()
        self.thread: Thread | None = None
        self.previous: tuple[float, float] | None = None
        self.cpus = cpu_limit()
        self.host_cpus = os.cpu_count() or 1

    def sample(self) -> dict[str, Any]:
        now = time.monotonic()
        cpu_pct = None
        busy = cpu_seconds()
        if busy is not None:
            seconds, source = busy
            cpus = self.cpus if source == "cgroup" else self.host_cpus
            if self.previous is not None and now > self.previous[0]:
                share = (seconds - self.previous[1]) / (now - self.previous[0]) / cpus
                cpu_pct = round(min(100.0, max(0.0, 100 * share)), 1)
            self.previous = (now, seconds)
        disk: dict[str, int | None]
        try:
            usage = shutil.disk_usage(self.disk)
            disk = {"used_bytes": usage.used, "total_bytes": usage.total}
        except OSError:
            disk = {"used_bytes": None, "total_bytes": None}
        return {
            "time": time.time(),
            "gpus": gpu_sample(),
            "cpu_pct": cpu_pct,
            "cpu_count": round(self.cpus, 2),
            "load_1m": os.getloadavg()[0] if hasattr(os, "getloadavg") else None,
            "memory": memory_sample(),
            "disk": disk,
        }

    def run(self) -> None:
        while not self.stop.is_set():
            item = self.sample()
            with self.lock:
                self.history.append(item)
            self.stop.wait(self.interval)

    def start(self) -> None:
        self.stop.clear()
        self.thread = Thread(target=self.run, name="resource-monitor", daemon=True)
        self.thread.start()

    def shutdown(self) -> None:
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=10)

    def snapshot(self, since: float = 0) -> dict[str, Any]:
        with self.lock:
            items = list(self.history)
        return {
            "interval_s": self.interval,
            "latest": items[-1] if items else None,
            "history": [item for item in items if item["time"] > since],
        }
