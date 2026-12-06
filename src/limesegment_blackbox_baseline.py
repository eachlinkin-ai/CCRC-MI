from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import load_bcic2a_ordered, loso_split_subjects
from conditional_geometry_matching_analysis import control_views
from controlled_shortcut_validation import (
    class_spatial_templates,
    inject_spatial_shortcut,
    inject_spectral_shortcut,
    muscle_spatial_template,
    normalize_with_source_stats,
)
from counterfactual_ops import remove_artifact_muscle_band
from external_artifact_injection_validation import load_wave_bank
from risk_features import probs_from_logits
from train_audit_sota_loso import (
    ARCHITECTURE_MODEL_BUILDERS,
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    collect_logits,
    preprocess_epochs,
)


FREQUENCY_BANDS = ((30.0, 32.5), (32.5, 35.0), (35.0, 37.5), (37.5, 40.0))


def probability_queries(
    model: torch.nn.Module,
    views: np.ndarray,
    *,
    temperature: float,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    logits = collect_logits(model, views, device, batch_size=batch_size)
    return probs_from_logits(logits, temperature)


def mask_design(
    n_segments: int, n_masks: int, *, seed: int, kernel_width: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_masks < 2 + 2 * n_segments:
        raise ValueError("n_masks must cover all-on/off and single-segment anchors.")
    rng = np.random.default_rng(seed)
    anchors = [np.ones(n_segments), np.zeros(n_segments)]
    for index in range(n_segments):
        single_off = np.ones(n_segments)
        single_off[index] = 0.0
        single_on = np.zeros(n_segments)
        single_on[index] = 1.0
        anchors.extend([single_off, single_on])
    masks = np.vstack(
        [
            *anchors,
            rng.binomial(1, 0.5, size=(n_masks - len(anchors), n_segments)),
        ]
    ).astype(np.float64)
    distance = np.sqrt(np.mean((1.0 - masks) ** 2, axis=1))
    weights = np.exp(-((distance / max(kernel_width, 1e-8)) ** 2))

    design = np.column_stack([np.ones(len(masks)), masks])
    weighted = design.T * weights[None, :]
    penalty = np.eye(design.shape[1], dtype=np.float64)
    penalty[0, 0] = 0.0
    projection = np.linalg.solve(weighted @ design + penalty, weighted)
    return masks, weights, projection


def segmented_surrogate_response(
    model: torch.nn.Module,
    original: np.ndarray,
    removed_view: np.ndarray,
    *,
    temperature: float,
    device: torch.device,
    batch_size: int,
    n_segments: int,
    masks: np.ndarray,
    projection: np.ndarray,
    trial_batch_size: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    if original.shape != removed_view.shape:
        raise ValueError("original and removed_view must have equal shapes")
    edges = np.linspace(0, original.shape[-1], n_segments + 1, dtype=int)
    temporal_masks = np.zeros((len(masks), original.shape[-1]), dtype=np.float32)
    for index in range(n_segments):
        temporal_masks[:, edges[index] : edges[index + 1]] = masks[:, index, None]

    response_parts: list[np.ndarray] = []
    mass_parts: list[np.ndarray] = []
    start = perf_counter()
    for offset in range(0, len(original), trial_batch_size):
        stop = min(offset + trial_batch_size, len(original))
        base = original[offset:stop]
        target = removed_view[offset:stop]
        component = base - target
        generated = target[:, None] + component[:, None] * temporal_masks[None, :, None, :]
        flat = generated.reshape(-1, generated.shape[-2], generated.shape[-1])
        probabilities = probability_queries(
            model,
            flat.astype(np.float32, copy=False),
            temperature=temperature,
            device=device,
            batch_size=batch_size,
        ).reshape(len(base), len(masks), -1)
        parameters = np.einsum("sm,bmk->bsk", projection, probabilities)
        coefficients = parameters[:, 1:, :]
        full_effect = coefficients.sum(axis=1)
        response_parts.append(0.5 * np.abs(full_effect).sum(axis=1))
        mass_parts.append(0.5 * np.abs(coefficients).sum(axis=(1, 2)))
    return (
        np.concatenate(response_parts),
        np.concatenate(mass_parts),
        perf_counter() - start,
    )


def balanced_trial_sample(
    labels: np.ndarray, n_trials: int, *, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_class = n_trials // len(classes)
    remainder = n_trials % len(classes)
    selected = []
    for class_index, label in enumerate(classes):
        candidates = np.flatnonzero(labels == label)
        count = per_class + int(class_index < remainder)
        selected.extend(rng.choice(candidates, size=min(count, len(candidates)), replace=False))
    return np.sort(np.asarray(selected, dtype=int))


def load_model(
    checkpoint_path: Path, *, n_channels: int, n_times: int, device: torch.device
) -> tuple[dict[str, object], torch.nn.Module]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_key = str(checkpoint["model_key"])
    registry = ARCHITECTURE_MODEL_BUILDERS
    if model_key not in registry:
        raise KeyError(f"Unknown checkpoint model key: {model_key}")
    _, builder = registry[model_key]
    model = builder(n_channels=n_channels, n_classes=4, n_times=n_times)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return checkpoint, model


def encoding_context(
    encoding: str,
    x_all: np.ndarray,
    sfreq: float,
    eegdenoise_root: Path,
):
    if encoding == "spectral":
        banks = [
            load_wave_bank(
                eegdenoise_root / "data",
                "EMG_all_epochs.npy",
                x_all.shape[-1],
                sfreq,
                band,
            )
            for band in FREQUENCY_BANDS
        ]
        n_waves = min(len(bank) for bank in banks)
        wave_banks = np.stack([bank[:n_waves] for bank in banks])
        template = muscle_spatial_template()

        def inject(x, wave_index, identity_index, snr_db):
            return inject_spectral_shortcut(
                x, wave_banks, wave_index, identity_index, template, snr_db
            )

        return inject
    if encoding == "spatial":
        waves = load_wave_bank(
            eegdenoise_root / "data",
            "EMG_all_epochs.npy",
            x_all.shape[-1],
            sfreq,
            (30.0, 40.0),
        )
        templates = class_spatial_templates()

        def inject(x, wave_index, identity_index, snr_db):
            return inject_spatial_shortcut(
                x, waves, wave_index, identity_index, templates, snr_db
            )

        return inject
    raise ValueError(f"Unsupported encoding: {encoding}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spectral-run", type=Path, default=Path("outputs/strong_accept_ig_pilot_spectral")
    )
    parser.add_argument(
        "--spatial-run", type=Path, default=Path("outputs/strong_accept_ig_pilot_spatial_snr0")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/limesegment_blackbox_baseline")
    )
    parser.add_argument("--encodings", default="spectral,spatial")
    parser.add_argument("--models", default="EEGNet,FBCNet,EEGConformer,AGTCNet")
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--levels", default="0.25,0.50")
    parser.add_argument("--sample-trials", type=int, default=96)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--masks", type=int, default=32)
    parser.add_argument("--kernel-width", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--trial-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--eegdenoise-root", type=Path, default=ROOT / "external" / "EEGdenoiseNet"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    encodings = [value.strip() for value in args.encodings.split(",") if value.strip()]
    models = [value.strip() for value in args.models.split(",") if value.strip()]
    seeds = [int(value) for value in args.seeds.split(",") if value]
    folds = [int(value) for value in args.folds.split(",") if value]
    levels = [float(value) for value in args.levels.split(",") if value]
    run_dirs = {"spectral": args.spectral_run, "spatial": args.spatial_run}

    profile = PREPROCESSING_PROFILES["mi_sota_car_250"]
    bundle = load_bcic2a_ordered(
        LOCAL_MOABB_ROOT, tmin=float(profile["tmin"]), tmax=float(profile["tmax"])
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
    masks, weights, projection = mask_design(
        args.segments, args.masks, seed=20260719, kernel_width=args.kernel_width
    )

    partial_path = args.output_dir / "limesegment_baseline_rows.partial.csv"
    if args.resume and partial_path.exists():
        result_rows = pd.read_csv(partial_path).to_dict(orient="records")
    else:
        result_rows = []
    completed = {
        (
            str(row["shortcut_encoding"]),
            str(row["model_id"]),
            int(row["seed"]),
            int(row["fold_id"]),
            float(row["shortcut_probability"]),
        )
        for row in result_rows
    }

    device = torch.device(args.device)
    for encoding in encodings:
        run_dir = run_dirs[encoding]
        source = pd.read_csv(run_dir / "controlled_shortcut_runs.csv")
        source = source[
            source.model_id.isin(models)
            & source.seed.isin(seeds)
            & source.fold_id.isin(folds)
            & source.shortcut_probability.isin(levels)
        ].copy()
        inject = encoding_context(encoding, x_all, sfreq, args.eegdenoise_root)
        for (seed, fold_id), block in source.groupby(["seed", "fold_id"], sort=True):
            split = loso_split_subjects(int(fold_id))
            test_mask = bundle.subject == split["test_subject"]
            clean_test = x_all[test_mask]
            y_test = bundle.y[test_mask]
            sample = balanced_trial_sample(
                y_test, args.sample_trials, seed=int(seed) * 100 + int(fold_id)
            )

            first_path = Path(block.iloc[0].checkpoint)
            first_checkpoint = torch.load(first_path, map_location="cpu", weights_only=False)
            wave_index = np.asarray(first_checkpoint["wave_indices"]["test"], dtype=int)
            consistent = inject(
                clean_test,
                wave_index,
                y_test,
                float(first_checkpoint["snr_db"]),
            )
            x_test = normalize_with_source_stats(
                consistent,
                np.asarray(first_checkpoint["source_mean"]),
                np.asarray(first_checkpoint["source_std"]),
            )
            muscle_target = remove_artifact_muscle_band(x_test, sfreq)
            muscle_controls = control_views(x_test, muscle_target)
            selection_path = run_dir / (
                f"geometry_selection_{encoding}_fullremoval_seed_{int(seed)}_"
                f"fold_{int(fold_id)}.npz"
            )
            selected = np.load(selection_path)["muscle_selected"]
            matched_controls = np.take_along_axis(
                muscle_controls,
                selected[:, :, None, None],
                axis=1,
            )
            x_sample = x_test[sample]
            target_sample = muscle_target[sample]
            control_sample = matched_controls[sample]

            for _, source_row in block.iterrows():
                key = (
                    encoding,
                    str(source_row.model_id),
                    int(seed),
                    int(fold_id),
                    float(source_row.shortcut_probability),
                )
                if key in completed:
                    continue
                checkpoint, model = load_model(
                    Path(source_row.checkpoint),
                    n_channels=x_sample.shape[1],
                    n_times=x_sample.shape[2],
                    device=device,
                )
                target_response, target_mass, elapsed = segmented_surrogate_response(
                    model,
                    x_sample,
                    target_sample,
                    temperature=float(source_row.temperature),
                    device=device,
                    batch_size=args.batch_size,
                    n_segments=args.segments,
                    masks=masks,
                    projection=projection,
                    trial_batch_size=args.trial_batch_size,
                )
                control_response = []
                control_mass = []
                for control_index in range(control_sample.shape[1]):
                    response, mass, control_elapsed = segmented_surrogate_response(
                        model,
                        x_sample,
                        control_sample[:, control_index],
                        temperature=float(source_row.temperature),
                        device=device,
                        batch_size=args.batch_size,
                        n_segments=args.segments,
                        masks=masks,
                        projection=projection,
                        trial_batch_size=args.trial_batch_size,
                    )
                    control_response.append(response)
                    control_mass.append(mass)
                    elapsed += control_elapsed
                mean_control_response = np.stack(control_response, axis=1).mean(axis=1)
                mean_control_mass = np.stack(control_mass, axis=1).mean(axis=1)
                result_rows.append(
                    {
                        "shortcut_encoding": encoding,
                        "model_id": source_row.model_id,
                        "seed": int(seed),
                        "fold_id": int(fold_id),
                        "shortcut_probability": float(source_row.shortcut_probability),
                        "LIMESegment_target_prob": float(target_response.mean()),
                        "LIMESegment_control_prob": float(mean_control_response.mean()),
                        "LIMESegment_A_prob": float(
                            np.abs(target_response - mean_control_response).mean()
                        ),
                        "LIMESegment_target_mass": float(target_mass.mean()),
                        "LIMESegment_control_mass": float(mean_control_mass.mean()),
                        "LIMESegment_A_mass": float(
                            np.abs(target_mass - mean_control_mass).mean()
                        ),
                        "LIMESegment_seconds": float(elapsed),
                        "LIMESegment_seconds_per_trial": float(elapsed / len(sample)),
                        "LIMESegment_queries_per_trial": int(
                            args.masks * (1 + control_sample.shape[1])
                        ),
                        "LIMESegment_sample_trials": int(len(sample)),
                        "checkpoint": str(source_row.checkpoint),
                    }
                )
                completed.add(key)
                pd.DataFrame(result_rows).to_csv(partial_path, index=False)
                print(
                    f"[limesegment] {encoding} {source_row.model_id} seed={int(seed)} "
                    f"fold={int(fold_id)} q={float(source_row.shortcut_probability):.2f} "
                    f"target={target_response.mean():.4f} A={np.abs(target_response - mean_control_response).mean():.4f}",
                    flush=True,
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    results = pd.DataFrame(result_rows).sort_values(
        ["shortcut_encoding", "model_id", "seed", "fold_id", "shortcut_probability"]
    )
    results.to_csv(args.output_dir / "limesegment_baseline_rows.csv", index=False)
    for encoding in encodings:
        source = pd.read_csv(run_dirs[encoding] / "controlled_shortcut_runs.csv")
        addition = results[results.shortcut_encoding.eq(encoding)].drop(
            columns=["shortcut_encoding", "checkpoint"]
        )
        keys = ["model_id", "seed", "fold_id", "shortcut_probability"]
        merged = source.merge(addition, on=keys, how="left", validate="one_to_one")
        merged.to_csv(
            args.output_dir / f"{encoding}_controlled_shortcut_with_limesegment.csv",
            index=False,
        )

    protocol = {
        "method": "LIMESegment-style multivariate black-box surrogate",
        "official_reference_repository": "https://github.com/TortySivill/LIMESegment",
        "official_repository_commit": "e9084fef632a73bd243520b1dd44523b4d6ef30c",
        "adaptation": (
            "Four equal-duration EEG segments replace the official univariate NNSegment; "
            "inactive segments remove the same 30--40 Hz component used by the MuscleCF "
            "target or matched-control path. Random binary masks, locality weighting, and "
            "ridge surrogates follow the LIMESegment design."
        ),
        "n_segments": args.segments,
        "n_masks": args.masks,
        "kernel_width": args.kernel_width,
        "sample_trials_per_checkpoint": args.sample_trials,
        "query_access": "temperature-calibrated probability queries to the frozen checkpoint",
        "same_endpoint": "future cyclic-shortcut BA loss and spectral-versus-spatial encoding",
        "rows": int(len(results)),
        "encodings": encodings,
        "models": models,
        "seeds": seeds,
        "folds": folds,
        "levels": levels,
        "mask_weights": weights.tolist(),
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
