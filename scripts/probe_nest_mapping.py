"""Can Qwen features be mapped onto Sortformer's own transformer input? (GPU, ~15 min)

The Sortformer transformer works well on NEST `encoder_proj` embeddings (192-d, 80 ms),
where frames of one speaker sit close together. This probe asks whether standardised
Qwen layers can be mapped onto those embeddings, and whether speaker identity is the
dominant geometry of each representation:

1. ridge regression Qwen -> NEST embedding, fitted on train episodes and scored on
   held-out episodes (R^2 and cosine);
2. pair AUC: for 1 s single-speaker segments (teacher labels), is cosine similarity
   higher for same-speaker pairs than for different-speaker pairs? 0.5 = chance. This is
   what the speaker cache relies on. Reported for NEST, raw Qwen, the ridge predictions
   and, with --checkpoint, the trained adapter's output.

    .venv-gpu/bin/python scripts/probe_nest_mapping.py \\
        --checkpoint runs/training-TEACHER-CORPUS-xxxx/head.pt

Teacher labels come from Sortformer, so pair AUC slightly favours NEST; compare the
Qwen rows with each other and with NEST as an upper reference. Test episodes are train
episodes from shows outside the ridge fit set; a corpus-trained adapter has seen them.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qwen3_asr_diarization.grid import FRAME_SAMPLES, SAMPLE_RATE
from qwen3_asr_diarization.model_adapters import FEATURE_LAYERS
from qwen3_asr_diarization.model_runtime import load_qwen
from qwen3_asr_diarization.report_files import report_path, tee_stdout
from qwen3_asr_diarization.speaker_probe import segment_runs, speaker_frames
from qwen3_asr_diarization.teacher_smoke import QWEN_REVISION, TeacherSmoke
from qwen3_asr_diarization.training import NORM_FLOOR, layer_grids, restore_head

CHUNK_S = 180  # NEST is run offline per chunk to bound memory


def nest_embeddings(model, wav: Path, end: int, device: str) -> torch.Tensor:
    """Sortformer encoder_proj output on the 80 ms grid for [0, end)."""
    chunk = CHUNK_S * SAMPLE_RATE
    parts = []
    with wave.open(str(wav), "rb") as handle:
        for start in range(0, end, chunk):
            stop = min(end, start + chunk)
            handle.setpos(start)
            raw = handle.readframes(stop - start)
            audio = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
            audio = audio[None].to(device)
            length = torch.tensor([audio.shape[1]], device=device)
            with torch.inference_mode():
                signal, signal_length = model.process_signal(
                    audio_signal=audio, audio_signal_length=length
                )
                embeddings, _ = model.frontend_encoder(signal, signal_length)
            expected = (stop - start + FRAME_SAMPLES - 1) // FRAME_SAMPLES
            values = embeddings[0, :expected].float()
            if len(values) < expected:  # pad a short tail by repeating the last frame
                values = torch.cat([values, values[-1:].expand(expected - len(values), -1)])
            parts.append(values)
    return torch.cat(parts)


def stack_context(values: torch.Tensor, context: int) -> torch.Tensor:
    """Concatenate frames t-context..t+context (edges repeated)."""
    if not context:
        return values
    padded = torch.cat([values[:1].expand(context, -1), values, values[-1:].expand(context, -1)])
    return torch.cat([padded[i : i + len(values)] for i in range(2 * context + 1)], dim=1)


def ridge(x: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
    x = x.double()
    gram = x.T @ x
    gram.diagonal().add_(alpha * gram.diagonal().mean())
    return torch.linalg.solve(gram, x.T @ y.double()).float()


def r2(prediction: torch.Tensor, target: torch.Tensor, mean: torch.Tensor) -> float:
    residual = (target - prediction).square().sum()
    total = (target - mean).square().sum()
    return float(1 - residual / total)


def pair_auc(values: torch.Tensor, labelled, *, max_segments: int = 1500, seed: int = 0) -> float:
    """Same-speaker vs different-speaker cosine AUC over ~1 s single-speaker segments."""
    chunks = segment_runs(labelled.index, labelled.label)
    if len(chunks) > max_segments:
        chunks = random.Random(seed).sample(chunks, max_segments)
    index = labelled.index.to(values.device)
    centred = values - values.mean(0)  # remove the episode offset before cosine
    means = torch.stack([centred[index[c.to(values.device)]].mean(0) for c in chunks])
    speakers = torch.stack([labelled.label[c[0]] for c in chunks]).to(values.device)
    unit = torch.nn.functional.normalize(means, dim=1)
    similarity = unit @ unit.T
    upper = torch.triu(torch.ones_like(similarity, dtype=torch.bool), diagonal=1)
    same = (speakers[:, None] == speakers[None, :]) & upper
    different = (speakers[:, None] != speakers[None, :]) & upper
    positive, negative = similarity[same], similarity[different]
    if not len(positive) or not len(negative):
        return float("nan")
    scores = torch.cat([positive, negative])
    ranks = scores.argsort().argsort().double() + 1
    wins = ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2
    return float(wins / (len(positive) * len(negative)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-episodes", type=int, default=6)
    parser.add_argument("--test-episodes", type=int, default=2)
    parser.add_argument("--minutes", type=float, default=12.0)
    parser.add_argument("--checkpoint", type=Path, help="Also score this head's adapter output.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = report_path(args.out, args.runs, "probe-nest-mapping")
    text = tee_stdout(out)

    teacher = TeacherSmoke(args.data_root.resolve(), args.runs.resolve())
    episodes, intervals, _ = teacher.teacher_label_corpus()
    by_episode = defaultdict(list)
    for item in intervals:
        by_episode[item.episode_id].append(item)
    end_limit = int(args.minutes * 60 * SAMPLE_RATE)
    frames_limit = end_limit // FRAME_SAMPLES

    # Held-out episodes come from shows that are not in the fit set.
    usable = [
        e for e in episodes if speaker_frames(by_episode[e.episode_id], frames_limit) is not None
    ]
    shows: dict[str, list] = defaultdict(list)
    for episode in usable:
        shows[episode.show_id].append(episode)
    order = sorted(shows, key=lambda show: -len(shows[show]))
    test = [shows[show][0] for show in order[-args.test_episodes :]]
    fit = []
    for round_index in range(max(len(v) for v in shows.values()) if shows else 0):
        for show in order[: -args.test_episodes or None]:
            if len(fit) < args.fit_episodes and round_index < len(shows[show]):
                fit.append(shows[show][round_index])
    if len(fit) < 2 or len(test) < 1:
        raise SystemExit("need at least 2 fit and 1 test episode with two labelled speakers")
    print(f"fit : {', '.join(f'{e.episode_id} ({e.show_id})' for e in fit)}")
    print(f"test: {', '.join(f'{e.episode_id} ({e.show_id})' for e in test)}")
    print(f"first {args.minutes:g} min of each\n", flush=True)

    from nemo.collections.asr.models import SortformerEncLabelModel

    nest = SortformerEncLabelModel.restore_from(
        restore_path=str(teacher.nemo), map_location=args.device
    )
    nest.eval()
    qwen = load_qwen(teacher.qwen, QWEN_REVISION, args.device, args.dtype)
    adapter_model = None
    if args.checkpoint:
        adapter_model, _ = restore_head(
            args.checkpoint, device=args.device, nemo=teacher.nemo, fixture=False
        )
        adapter_model.eval()

    data = {}
    for episode in [*fit, *test]:
        started = time.perf_counter()
        wav = teacher.audio / episode.audio_path
        with wave.open(str(wav), "rb") as handle:
            end = min(end_limit, handle.getnframes())
        end -= end % (30 * SAMPLE_RATE)  # whole 30 s blocks keep both grids aligned
        with torch.inference_mode():
            layers = layer_grids(qwen, wav, 0, end, FEATURE_LAYERS, args.device)
            target = nest_embeddings(nest, wav, end, args.device)
        frames = min(len(target), len(layers[FEATURE_LAYERS[0]]))
        data[episode.episode_id] = {
            "layers": {k: v[:frames].float() for k, v in layers.items()},
            "nest": target[:frames],
            "labels": speaker_frames(by_episode[episode.episode_id], frames),
        }
        print(
            f"{episode.episode_id}: {frames} frames in {time.perf_counter() - started:.0f} s",
            flush=True,
        )

    # Standardise each layer with fit-set statistics (as training does).
    stats = {}
    for layer in FEATURE_LAYERS:
        values = torch.cat([data[e.episode_id]["layers"][layer] for e in fit])
        mean, std = values.mean(0), values.std(0)
        stats[layer] = (mean, torch.maximum(std, NORM_FLOOR * std.median()))
    for item in data.values():
        item["norm"] = {k: (v - stats[k][0]) / stats[k][1] for k, v in item["layers"].items()}

    feature_sets = {
        "layer08": ((8,), 0),
        "layer12": ((12,), 0),
        "layer16": ((16,), 0),
        "layer24": ((24,), 0),
        "layer08 ±2 frames": ((8,), 2),
        "all layers": (FEATURE_LAYERS, 0),
    }

    def features(item, layers, context):
        return stack_context(torch.cat([item["norm"][k] for k in layers], dim=1), context)

    target_mean = torch.cat([data[e.episode_id]["nest"] for e in fit]).mean(0)
    results = {}
    validation, training = fit[-1], fit[:-1]
    for name, (layers, context) in feature_sets.items():
        x_fit = torch.cat([features(data[e.episode_id], layers, context) for e in training])
        y_fit = torch.cat([data[e.episode_id]["nest"] for e in training]) - target_mean
        x_val = features(data[validation.episode_id], layers, context)
        y_val = data[validation.episode_id]["nest"]
        best = max(
            (r2(x_val @ ridge(x_fit, y_fit, a) + target_mean, y_val, target_mean), a)
            for a in (1e-3, 1e-2, 1e-1, 1.0, 10.0)
        )
        x_all = torch.cat([features(data[e.episode_id], layers, context) for e in fit])
        y_all = torch.cat([data[e.episode_id]["nest"] for e in fit]) - target_mean
        weights = ridge(x_all, y_all, best[1])
        scores = []
        for episode in test:
            item = data[episode.episode_id]
            prediction = features(item, layers, context) @ weights + target_mean
            cosine = torch.nn.functional.cosine_similarity(prediction, item["nest"], dim=1)
            scores.append(
                {
                    "r2": r2(prediction, item["nest"], target_mean),
                    "cosine": float(cosine.mean()),
                    "pair_auc_predicted": pair_auc(prediction, item["labels"]),
                    "pair_auc_input": pair_auc(features(item, layers, 0), item["labels"]),
                }
            )
        results[name] = {
            "alpha": best[1],
            "validation_r2": best[0],
            **{k: sum(s[k] for s in scores) / len(scores) for k in scores[0]},
        }
        del x_fit, x_all
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    references = {
        "NEST encoder_proj (Sortformer input)": [
            pair_auc(data[e.episode_id]["nest"], data[e.episode_id]["labels"]) for e in test
        ]
    }
    if adapter_model is not None:
        representation = adapter_model.representation
        values = []
        for episode in test:
            item = data[episode.episode_id]
            normed = [
                (item["layers"][layer] - representation.mean[i]) / representation.std[i]
                for i, layer in enumerate(representation.layers)
            ]
            mixed = (
                normed[0]
                if representation.weights is None
                else sum(
                    w * v for w, v in zip(representation.weights.softmax(0), normed, strict=True)
                )
            )
            with torch.inference_mode():
                adapted = adapter_model.head.adapter(mixed)
            values.append(pair_auc(adapted, item["labels"]))
        references[f"trained adapter output ({args.checkpoint.parent.name})"] = values

    print(
        f"\n{'feature set':<24}{'R2 test':>9}{'cosine':>8}{'pairAUC in':>12}"
        f"{'pairAUC pred':>14}{'alpha':>8}"
    )
    for name, values in results.items():
        print(
            f"{name:<24}{values['r2']:>9.3f}{values['cosine']:>8.3f}"
            f"{values['pair_auc_input']:>12.3f}{values['pair_auc_predicted']:>14.3f}"
            f"{values['alpha']:>8g}"
        )
    print("\nreference pair AUC (same vs different speaker, 1 s segments):")
    for name, values in references.items():
        print(f"  {name:<52}{sum(values) / len(values):.3f}")
    print(
        "\nR2 >= 0.6: a linear/short-context adapter can reproduce Sortformer's input; "
        "distilling the adapter onto it is promising.\nR2 < 0.4: needs a larger adapter or "
        "extra speaker features. pair AUC near the NEST value = speaker identity dominates."
    )
    out.write_text(
        json.dumps(
            {
                "fit": [e.episode_id for e in fit],
                "test": [e.episode_id for e in test],
                "minutes": args.minutes,
                "results": results,
                "references": references,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nreport: {out}\ntables: {text}")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
