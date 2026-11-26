"""Run the installed CLI on a fixture with spaces in its path."""

import shutil
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    cli = shutil.which("qwen-diar")
    if cli is None:
        raise SystemExit("Install the project first with python -m pip install -e .")
    subprocess.run([cli, "--help"], check=True)
    subprocess.run([cli, "doctor"], check=True)
    fixture_source = Path(__file__).resolve().parents[1] / "fixtures"
    with tempfile.TemporaryDirectory(prefix="qwen smoke ") as temporary:
        fixtures = Path(temporary) / "audio fixtures"
        shutil.copytree(fixture_source, fixtures)
        subprocess.run(
            [
                cli,
                "validate-manifest",
                str(fixtures / "manifest.jsonl"),
                "--audio-root",
                str(fixtures),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
