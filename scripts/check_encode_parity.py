"""GPU check: encoder-only features must match the features captured during generate().

Run on the workstation before building the cache:
    python scripts/check_encode_parity.py --qwen PATH --qwen-revision REV --wav EPISODE.wav
"""

import argparse
import json
from pathlib import Path

from qwen3_asr_diarization.model_adapters import FEATURE_LAYERS, wav_blocks
from qwen3_asr_diarization.model_runtime import load_qwen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--qwen-revision", required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=2, help="How many 30 s blocks to compare.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--tolerance", type=float, default=2e-2, help="Relative to layer RMS.")
    args = parser.parse_args()

    import torch

    asr = load_qwen(args.qwen, args.qwen_revision, args.device, args.dtype)
    ok = True
    for index, block in enumerate(wav_blocks(args.wav)):
        if index >= args.blocks:
            break
        reference = asr.transcribe(block, FEATURE_LAYERS)
        encoded = asr.encode(block, FEATURE_LAYERS)
        same_layout = (reference.valid_positions, reference.valid_mel_frames) == (
            encoded.valid_positions,
            encoded.valid_mel_frames,
        )
        layers = {}
        for layer in FEATURE_LAYERS:
            a = reference.features[layer].float()
            b = encoded.features[layer].float()
            rms = float(a.square().mean().sqrt())
            diff = float((a - b).abs().max())
            layers[layer] = {"max_abs_diff": diff, "rms": rms, "relative": diff / max(rms, 1e-6)}
            ok &= same_layout and diff / max(rms, 1e-6) <= args.tolerance
        print(
            json.dumps(
                {
                    "block": index,
                    "offset_s": block.offset_sample / 16000,
                    "positions": [reference.valid_positions, encoded.valid_positions],
                    "mel": [reference.valid_mel_frames, encoded.valid_mel_frames],
                    "layers": layers,
                }
            )
        )
        torch.cuda.empty_cache()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
