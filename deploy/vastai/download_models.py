"""Download the model snapshots the web interface expects, at pinned revisions.

Layout (see TeacherSmoke): data/models/{qwen,scicom,qwen-aligner,nemo/<file>.nemo}.
Revisions come from the package so they always match what the runs record.
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from qwen3_asr_diarization.model_runtime import QWEN_ALIGNER_REVISION, prepare_slow_tokenizer
from qwen3_asr_diarization.teacher_smoke import QWEN_REVISION, SCICOM_REVISION

NEMO_REPO = "nvidia/diar_streaming_sortformer_4spk-v2.1"
NEMO_FILE = "diar_streaming_sortformer_4spk-v2.1.nemo"
NEMO_REVISION = "cd03eee90fbec18297ac31b8c21546e596b7f71c"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--skip-qwen-aligner",
        action="store_true",
        help="Qwen3-ForcedAligner does not officially support Indonesian; Scicom is the default.",
    )
    args = parser.parse_args()
    models = args.data_root / "models"
    snapshots = [
        ("Qwen/Qwen3-ASR-1.7B", QWEN_REVISION, models / "qwen"),
        (
            "Scicom-intl/Where-Words-Begin-and-End-Whisper-Large-V3-Turbo",
            SCICOM_REVISION,
            models / "scicom",
        ),
    ]
    if not args.skip_qwen_aligner:
        snapshots.append(
            ("Qwen/Qwen3-ForcedAligner-0.6B", QWEN_ALIGNER_REVISION, models / "qwen-aligner")
        )
    pinned = {}
    for repo, revision, directory in snapshots:
        print(f"{repo}@{revision} -> {directory}", flush=True)
        snapshot_download(
            repo, revision=revision, local_dir=directory, ignore_patterns=["figures/*"]
        )
        pinned[repo] = revision
    # Scicom ships only a fast tokenizer.json; its align.py needs the slow-tokenizer files.
    print("scicom tokenizer:", prepare_slow_tokenizer(models / "scicom") or "ready", flush=True)
    print(f"{NEMO_REPO}@{NEMO_REVISION} -> {models / 'nemo'}", flush=True)
    hf_hub_download(NEMO_REPO, NEMO_FILE, revision=NEMO_REVISION, local_dir=models / "nemo")
    pinned[NEMO_REPO] = NEMO_REVISION
    (models / "REVISIONS.json").write_text(json.dumps(pinned, indent=2) + "\n", encoding="utf-8")
    print("models ready", flush=True)


if __name__ == "__main__":
    main()
