from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]

from audit_dataset import load_bcic2a_ordered, loso_split_subjects
from conditional_geometry_matching_analysis import control_views
from controlled_shortcut_validation import model_probabilities
from counterfactual_ops import remove_artifact_muscle_band
from explanation_audit_baselines import matched_integrated_gradients_coordinates
from shortcut_checkpoint_state_analysis import load_test_views
from train_audit_sota_loso import (
    ARCHITECTURE_MODEL_BUILDERS,
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    preprocess_epochs,
)


COORDINATES = (
    "IG_target_abs",
    "IG_target_norm",
    "IG_A_abs",
    "IG_A_norm_abs",
    "IG_logit_completeness_contrast",
)


def parse_ints(value: str) -> set[int]:
    return {int(item) for item in value.split(",") if item.strip()}


def parse_floats(value: str) -> np.ndarray:
    return np.asarray([float(item) for item in value.split(",") if item.strip()])


def exact_level_mask(values: pd.Series, levels: np.ndarray) -> np.ndarray:
    return np.isclose(values.to_numpy(float)[:, None], levels[None, :]).any(axis=1)


def run_encoding(
    *,
    run_dir: Path,
    encoding: str,
    rows: pd.DataFrame,
    x_all: np.ndarray,
    bundle,
    sfreq: float,
    device: torch.device,
    steps: int,
    batch_size: int,
    eegdenoise_root: Path,
) -> pd.DataFrame:
    builder_by_id = {
        model_id: builder
        for _, (model_id, builder) in ARCHITECTURE_MODEL_BUILDERS.items()
    }
    output = []
    test_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for record in rows.itertuples(index=False):
        checkpoint_path = Path(record.checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        key = (int(record.seed), int(record.fold_id))
        if key not in test_cache:
            split = loso_split_subjects(int(record.fold_id))
            test_mask = bundle.subject == split["test_subject"]
            clean_test = x_all[test_mask]
            y_test = bundle.y[test_mask]
            x_test = load_test_views(
                checkpoint,
                encoding=encoding,
                clean_test=clean_test,
                y_test=y_test,
                sfreq=sfreq,
                eegdenoise_root=eegdenoise_root,
            )
            test_cache[key] = (x_test, y_test)
        x_test, _ = test_cache[key]

        model = builder_by_id[str(record.model_id)](
            n_channels=x_test.shape[1], n_classes=4, n_times=x_test.shape[2]
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        target = remove_artifact_muscle_band(x_test, sfreq)
        controls = control_views(x_test, target)
        selection = np.load(
            run_dir
            / (
                f"geometry_selection_{encoding}_fullremoval_"
                f"seed_{int(record.seed)}_fold_{int(record.fold_id)}.npz"
            )
        )["muscle_selected"]
        matched = np.take_along_axis(
            controls, selection[:, :, None, None], axis=1
        )
        p_base = model_probabilities(
            model, x_test, device, float(record.temperature), batch_size
        )
        values = matched_integrated_gradients_coordinates(
            model,
            x_test,
            target,
            matched,
            p_base.argmax(axis=1),
            device=device,
            steps=steps,
            batch_size=batch_size,
        )
        output.append(
            {
                "encoding": encoding,
                "model_id": record.model_id,
                "seed": int(record.seed),
                "fold_id": int(record.fold_id),
                "shortcut_probability": float(record.shortcut_probability),
                **{f"{name}_reference": float(getattr(record, name)) for name in COORDINATES},
                **{f"{name}_steps_{steps}": values[name] for name in COORDINATES},
                f"IG_seconds_per_trial_steps_{steps}": values["IG_seconds_per_trial"],
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return pd.DataFrame(output)


def summarize(frame: pd.DataFrame, steps: int) -> pd.DataFrame:
    rows = []
    for encoding in sorted(frame.encoding.unique()):
        part = frame[frame.encoding.eq(encoding)]
        for coordinate in COORDINATES:
            reference = part[f"{coordinate}_reference"].to_numpy(float)
            candidate = part[f"{coordinate}_steps_{steps}"].to_numpy(float)
            scale = np.maximum(np.abs(reference), 1e-8)
            rows.append(
                {
                    "encoding": encoding,
                    "coordinate": coordinate,
                    "reference_steps": int(part.IG_steps_reference.iloc[0])
                    if "IG_steps_reference" in part
                    else 16,
                    "comparison_steps": steps,
                    "spearman": float(spearmanr(reference, candidate).statistic),
                    "median_relative_absolute_difference": float(
                        np.median(np.abs(candidate - reference) / scale)
                    ),
                    "n_runs": len(part),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spectral-dir", type=Path, required=True)
    parser.add_argument("--spatial-dir", type=Path, required=True)
    parser.add_argument("--seeds", default="2026")
    parser.add_argument("--folds", default="1,5,9")
    parser.add_argument("--levels", default="0.25,0.50")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--eegdenoise-root",
        type=Path,
        default=ROOT / "external/EEGdenoiseNet",
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seeds = parse_ints(args.seeds)
    folds = parse_ints(args.folds)
    levels = parse_floats(args.levels)
    device = torch.device(args.device)
    profile = PREPROCESSING_PROFILES["mi_sota_car_250"]
    bundle = load_bcic2a_ordered(
        LOCAL_MOABB_ROOT,
        tmin=float(profile["tmin"]),
        tmax=float(profile["tmax"]),
    )
    x_all, sfreq = preprocess_epochs(
        bundle.x,
        bundle.sfreq,
        target_sfreq=float(profile["sfreq"]),
        low_cut=float(profile["low_cut"]),
        high_cut=float(profile["high_cut"]),
        apply_filter=False,
        rereference=str(profile["rereference"]),
    )

    outputs = []
    for encoding, run_dir in (
        ("spectral", args.spectral_dir),
        ("spatial", args.spatial_dir),
    ):
        rows = pd.read_csv(run_dir / "controlled_shortcut_runs.csv")
        rows = rows[
            rows.seed.isin(seeds)
            & rows.fold_id.isin(folds)
            & exact_level_mask(rows.shortcut_probability, levels)
        ].copy()
        outputs.append(
            run_encoding(
                run_dir=run_dir,
                encoding=encoding,
                rows=rows,
                x_all=x_all,
                bundle=bundle,
                sfreq=sfreq,
                device=device,
                steps=args.steps,
                batch_size=args.batch_size,
                eegdenoise_root=args.eegdenoise_root,
            )
        )
    results = pd.concat(outputs, ignore_index=True)
    results["IG_steps_reference"] = 16
    summary = summarize(results, args.steps)
    results.to_csv(args.output_dir / "ig_step_sensitivity_runs.csv", index=False)
    summary.to_csv(args.output_dir / "ig_step_sensitivity_summary.csv", index=False)
    payload = {
        "reference_steps": 16,
        "comparison_steps": args.steps,
        "seeds": sorted(seeds),
        "folds": sorted(folds),
        "levels": levels.tolist(),
        "results": summary.to_dict(orient="records"),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
