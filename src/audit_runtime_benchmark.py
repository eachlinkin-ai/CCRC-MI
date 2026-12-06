from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import load_bcic2a_ordered, loso_split_subjects
from audit_second_order_from_checkpoints import _load_model
from frequency_aligned_artifact_validation import DEFAULT_RUNS
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    apply_train_zscore,
    preprocess_epochs,
)


def run(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    profile = PREPROCESSING_PROFILES["mi_sota_car_250"]
    bundle = load_bcic2a_ordered(
        LOCAL_MOABB_ROOT, tmin=profile["tmin"], tmax=profile["tmax"]
    )
    x_all, _ = preprocess_epochs(
        bundle.x,
        bundle.sfreq,
        target_sfreq=profile["sfreq"],
        low_cut=profile["low_cut"],
        high_cut=profile["high_cut"],
        apply_filter=False,
        rereference=profile["rereference"],
    )
    split = loso_split_subjects(args.fold)
    train = np.isin(bundle.subject, split["train_subjects"])
    val = bundle.subject == split["val_subject"]
    test = bundle.subject == split["test_subject"]
    _, _, x_test = apply_train_zscore(x_all[train], x_all[val], x_all[test])
    # Split-band CCRC-MI uses one base, two task targets, two artifact targets,
    # and three selected controls for each artifact target: 11 decoder views.
    views = np.repeat(x_test[:1], 11, axis=0).astype(np.float32, copy=False)

    coordinates = pd.read_csv(args.coordinate_folds)
    model_ids = sorted(coordinates.model_id.unique())
    base = args.checkpoint_run if args.checkpoint_run is not None else DEFAULT_RUNS[args.seed]
    override = args.checkpoint_override
    rows = []
    for model_id in model_ids:
        checkpoint = base / "checkpoints" / model_id / f"fold_{args.fold}.pt"
        if override is not None:
            candidate = override / "checkpoints" / model_id / f"fold_{args.fold}.pt"
            if candidate.exists():
                checkpoint = candidate
        canonical, model, _ = _load_model(
            model_id, checkpoint, views.shape[1], views.shape[2], device
        )
        tensor = torch.from_numpy(views).to(device)
        model.eval()
        with torch.no_grad():
            for _ in range(args.warmup):
                model(tensor)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            samples = []
            for _ in range(args.repetitions):
                start = time.perf_counter()
                model(tensor)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                samples.append(1000.0 * (time.perf_counter() - start))
        rows.append(
            {
                "model_id": canonical,
                "decoder_views_per_trial": len(views),
                "latency_median_ms": float(np.median(samples)),
                "latency_p95_ms": float(np.quantile(samples, 0.95)),
                "peak_allocated_mib": float(
                    torch.cuda.max_memory_allocated(device) / 2**20
                    if device.type == "cuda"
                    else np.nan
                ),
                "parameter_count": int(
                    sum(parameter.numel() for parameter in model.parameters())
                ),
            }
        )
        print(f"[runtime] {canonical}", flush=True)
        del model, tensor
        if device.type == "cuda":
            torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "audit_runtime.csv", index=False)
    summary = {
        "seed": args.seed,
        "fold": args.fold,
        "decoder_views_per_trial": 11,
        "scope": "decoder-only latency for one batch containing all current-trial views",
        "latency_median_across_models_ms": float(frame.latency_median_ms.median()),
        "latency_max_across_models_ms": float(frame.latency_median_ms.max()),
        "peak_memory_max_mib": float(frame.peak_allocated_mib.max()),
        "device": str(device),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return args.output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/audit_runtime_benchmark",
    )
    parser.add_argument(
        "--coordinate-folds",
        type=Path,
        default=ROOT
        / "outputs/frequency_aligned_artifact_validation/frequency_aligned_coordinate_folds.csv",
    )
    parser.add_argument("--checkpoint-run", type=Path)
    parser.add_argument("--checkpoint-override", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    print(run(args))


if __name__ == "__main__":
    main()
