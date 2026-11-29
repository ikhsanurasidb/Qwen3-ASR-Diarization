"""Compare a hypothesis diarization with a reference (frame-level diagnostic, CPU).

    python scripts/compare_rttm.py REF.rttm HYP.rttm [--hyp-activity activity.npz]

Prints DER = miss + false alarm + confusion (10 ms frames, no collar, best speaker
mapping), speech/overlap shares, segment statistics, the same per 5-minute window and,
with --hyp-activity, the threshold-free speaker discrimination AUC and mean confidence
per window. Output is also saved as .txt and .json (default runs/diagnostics/).

This is for comparing experiments; official scores come from `qwen-diar score`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_asr_diarization.report_files import report_path, tee_stdout
from qwen3_asr_diarization.rttm_compare import compare, render


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("hypothesis", type=Path)
    parser.add_argument("--hyp-activity", type=Path, help="activity.npz of the hypothesis")
    parser.add_argument("--activity-frame-s", type=float, default=0.08)
    parser.add_argument("--window-min", type=float, default=5.0)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, help="JSON report path (.txt is written next to it)")
    args = parser.parse_args()

    out = report_path(args.out, args.runs, f"compare-{args.hypothesis.stem}")
    text = tee_stdout(out)
    probabilities = None
    if args.hyp_activity:
        with numpy.load(args.hyp_activity, allow_pickle=False) as data:
            probabilities = data["probabilities"]
    report = compare(
        args.reference,
        args.hypothesis,
        probabilities=probabilities,
        probability_frame_s=args.activity_frame_s,
        window_s=args.window_min * 60,
    )
    print(render(report))
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nreport: {out}\ntables: {text}")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
