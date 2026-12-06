from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]

from audit_dataset import load_bcic2a_ordered, loso_split_subjects
from controlled_shortcut_validation import (
    class_spatial_templates,
    inject_spatial_shortcut,
    inject_spectral_shortcut,
    normalize_with_source_stats,
    probability_distance_response,
)
from conditional_geometry_matching_analysis import control_views
from counterfactual_ops import remove_artifact_muscle_band
from external_artifact_injection_validation import load_wave_bank
from train_audit_sota_loso import (
    ARCHITECTURE_MODEL_BUILDERS,
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    preprocess_epochs,
)
from controlled_shortcut_validation import muscle_spatial_template, model_probabilities


FREQUENCY_BANDS = [
    (30.0, 32.5),
    (32.5, 35.0),
    (35.0, 37.5),
    (37.5, 40.0),
]


def load_test_views(
    checkpoint: dict,
    *,
    encoding: str,
    clean_test: np.ndarray,
    y_test: np.ndarray,
    sfreq: float,
    eegdenoise_root: Path,
) -> np.ndarray:
    wave_index = np.asarray(checkpoint["wave_indices"]["test"])
    snr_db = float(checkpoint["snr_db"])
    if encoding == "spectral":
        banks = [
            load_wave_bank(
                eegdenoise_root / "data",
                "EMG_all_epochs.npy",
                clean_test.shape[-1],
                sfreq,
                band,
            )
            for band in FREQUENCY_BANDS
        ]
        n_waves = min(len(bank) for bank in banks)
        wave_banks = np.stack([bank[:n_waves] for bank in banks])
        injected = inject_spectral_shortcut(
            clean_test,
            wave_banks,
            wave_index,
            y_test,
            muscle_spatial_template(),
            snr_db,
        )
    elif encoding == "spatial":
        waves = load_wave_bank(
            eegdenoise_root / "data",
            "EMG_all_epochs.npy",
            clean_test.shape[-1],
            sfreq,
            (30.0, 40.0),
        )
        injected = inject_spatial_shortcut(
            clean_test,
            waves,
            wave_index,
            y_test,
            class_spatial_templates(),
            snr_db,
        )
    else:
        raise ValueError(f"Unsupported encoding: {encoding}")
    return normalize_with_source_stats(
        injected,
        np.asarray(checkpoint["source_mean"]),
        np.asarray(checkpoint["source_std"]),
    )


def subset_metrics(
    response: np.ndarray,
    control_response: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    if not mask.any():
        return {"n": 0, "AR_M": float("nan"), "A_M": float("nan")}
    return {
        "n": int(mask.sum()),
        "AR_M": float(response[mask].mean()),
        "A_M": float(np.abs(response[mask] - control_response[mask]).mean()),
    }


def run(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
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
    rows = pd.read_csv(args.run_dir / "controlled_shortcut_runs.csv")
    if args.levels.strip():
        levels = np.asarray(
            [float(value) for value in args.levels.split(",")], dtype=float
        )
        rows = rows[
            np.isclose(rows.shortcut_probability.to_numpy()[:, None], levels).any(axis=1)
        ].copy()
    builder_by_id = {
        model_id: (model_key, builder)
        for model_key, (model_id, builder) in ARCHITECTURE_MODEL_BUILDERS.items()
    }
    output_rows = []
    margin_rows = []
    cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for record in rows.itertuples(index=False):
        checkpoint_path = Path(record.checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        fold_id = int(record.fold_id)
        seed = int(record.seed)
        cache_key = (seed, fold_id)
        if cache_key not in cache:
            split = loso_split_subjects(fold_id)
            test_mask = bundle.subject == split["test_subject"]
            clean_test = x_all[test_mask]
            y_test = bundle.y[test_mask]
            x_test = load_test_views(
                checkpoint,
                encoding=args.encoding,
                clean_test=clean_test,
                y_test=y_test,
                sfreq=sfreq,
                eegdenoise_root=args.eegdenoise_root,
            )
            cache[cache_key] = (x_test, y_test, test_mask)
        x_test, y_test, _ = cache[cache_key]

        model_key, builder = builder_by_id[str(record.model_id)]
        model = builder(
            n_channels=x_test.shape[1], n_classes=4, n_times=x_test.shape[2]
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()

        muscle_target = remove_artifact_muscle_band(x_test, sfreq)
        muscle_controls = control_views(x_test, muscle_target)
        selection_path = args.run_dir / (
            f"geometry_selection_{args.encoding}_fullremoval_"
            f"seed_{seed}_fold_{fold_id}.npz"
        )
        selected = np.load(selection_path)["muscle_selected"]
        p_base = model_probabilities(
            model, x_test, device, float(record.temperature), args.batch_size
        )
        p_target = model_probabilities(
            model, muscle_target, device, float(record.temperature), args.batch_size
        )
        response = probability_distance_response(p_base, p_target)
        control_responses = []
        for control_index in range(7):
            p_control = model_probabilities(
                model,
                muscle_controls[:, control_index],
                device,
                float(record.temperature),
                args.batch_size,
            )
            control_responses.append(
                probability_distance_response(p_base, p_control)
            )
        control_responses = np.stack(control_responses, axis=1)
        matched = np.take_along_axis(control_responses, selected, axis=1).mean(axis=1)

        prediction = p_base.argmax(axis=1)
        sorted_probability = np.sort(p_base, axis=1)
        margin = sorted_probability[:, -1] - sorted_probability[:, -2]
        correct = prediction == y_test
        high_confidence = p_base.max(axis=1) > args.confidence_threshold
        masks = {
            "all": np.ones(len(y_test), dtype=bool),
            "correct": correct,
            "high_confidence": high_confidence,
            "correct_high_confidence": correct & high_confidence,
        }
        result = {
            "encoding": args.encoding,
            "model_id": record.model_id,
            "seed": seed,
            "fold_id": fold_id,
            "shortcut_probability": float(record.shortcut_probability),
            "consistent_ba": float(record.consistent_ba),
            "shortcut_ba_gap": float(record.shortcut_ba_gap),
            "temperature": float(record.temperature),
            "model_key": model_key,
        }
        for label, mask in masks.items():
            values = subset_metrics(response, matched, mask)
            result[f"n_{label}"] = values["n"]
            result[f"AR_M_{label}"] = values["AR_M"]
            result[f"A_M_{label}"] = values["A_M"]
        output_rows.append(result)

        quantiles = np.quantile(margin, [0.25, 0.50, 0.75])
        margin_bin = np.digitize(margin, quantiles, right=True)
        for bin_index in range(4):
            mask = margin_bin == bin_index
            values = subset_metrics(response, matched, mask)
            margin_rows.append(
                {
                    "encoding": args.encoding,
                    "model_id": record.model_id,
                    "seed": seed,
                    "fold_id": fold_id,
                    "shortcut_probability": float(record.shortcut_probability),
                    "margin_quartile": bin_index + 1,
                    "n_trials": values["n"],
                    "margin_mean": float(margin[mask].mean()),
                    "AR_M": values["AR_M"],
                    "A_M": values["A_M"],
                }
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(output_rows).to_csv(
        args.output_dir / f"{args.encoding}_prediction_state_coordinates.csv",
        index=False,
    )
    pd.DataFrame(margin_rows).to_csv(
        args.output_dir / f"{args.encoding}_margin_quartiles.csv", index=False
    )
    return args.output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--encoding", choices=["spectral", "spatial"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--eegdenoise-root",
        type=Path,
        default=ROOT / "external/EEGdenoiseNet",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument(
        "--levels",
        default="",
        help="Optional comma-separated exact shortcut probabilities to recompute.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    print(run(args))


if __name__ == "__main__":
    main()
