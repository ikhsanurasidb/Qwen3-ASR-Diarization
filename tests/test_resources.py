"""Resource sampling reads container limits and returns only new history."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from qwen3_asr_diarization import resources
from qwen3_asr_diarization.resources import ResourceMonitor, cpu_limit, gpu_sample, memory_sample


class ResourceTests(unittest.TestCase):
    def test_cgroup_memory_excludes_page_cache_and_caps_at_host(self) -> None:
        with TemporaryDirectory() as directory:
            cgroup = Path(directory)
            (cgroup / "memory.current").write_text("8000\n")
            (cgroup / "memory.max").write_text("max\n")
            (cgroup / "memory.stat").write_text("anon 5000\ninactive_file 3000\n")
            with patch.object(resources, "_meminfo", return_value={"MemTotal": 64000}):
                self.assertEqual(
                    memory_sample(cgroup),
                    {"used_bytes": 5000, "total_bytes": 64000, "source": "cgroup"},
                )
            (cgroup / "memory.max").write_text("32000\n")
            with patch.object(resources, "_meminfo", return_value={"MemTotal": 64000}):
                self.assertEqual(memory_sample(cgroup)["total_bytes"], 32000)

    def test_cpu_quota_limits_the_cpu_count(self) -> None:
        with TemporaryDirectory() as directory:
            cgroup = Path(directory)
            (cgroup / "cpu.max").write_text("400000 100000\n")
            with patch.object(resources.os, "sched_getaffinity", return_value=set(range(32))):
                self.assertEqual(cpu_limit(cgroup), 4.0)
            (cgroup / "cpu.max").write_text("max 100000\n")
            with patch.object(resources.os, "sched_getaffinity", return_value=set(range(32))):
                self.assertEqual(cpu_limit(cgroup), 32.0)

    def test_gpu_sample_parses_nvidia_smi_and_unsupported_fields(self) -> None:
        output = "0, NVIDIA GeForce RTX 5090, 97, 20480, 32607, 71, 512.30, [N/A]\n"
        with (
            patch.object(resources.shutil, "which", return_value="/usr/bin/nvidia-smi"),
            patch.object(resources.subprocess, "check_output", return_value=output),
        ):
            (gpu,) = gpu_sample()
        self.assertEqual(gpu["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual((gpu["util_pct"], gpu["mem_used_mib"]), (97.0, 20480.0))
        self.assertEqual((gpu["power_w"], gpu["power_limit_w"]), (512.3, None))
        with patch.object(resources.shutil, "which", return_value=None):
            self.assertEqual(gpu_sample(), [])

    def test_snapshot_returns_samples_after_since(self) -> None:
        with TemporaryDirectory() as directory:
            monitor = ResourceMonitor(Path(directory), history=3)
            for stamp in (1.0, 2.0, 3.0, 4.0):
                monitor.history.append({"time": stamp})
            snapshot = monitor.snapshot(since=2.0)
            self.assertEqual([item["time"] for item in snapshot["history"]], [3.0, 4.0])
            self.assertEqual(snapshot["latest"], {"time": 4.0})
            self.assertEqual(len(monitor.snapshot()["history"]), 3)


if __name__ == "__main__":
    unittest.main()
