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
from controlled_shortcut_validation import normalize_with_source_stats
from counterfactual_ops import remove_artifact_muscle_band
from limesegment_blackbox_baseline import (
    balanced_trial_sample,
    encoding_context,
    load_model,
    mask_design,
    probability_queries,
)
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    preprocess_epochs,
)


def prefix_projections(
    masks: np.ndarray,
    budgets: list[int],
    *,
    kernel_width: float,
) -> dict[int, np.ndarray]:
    projections: dict[int, np.ndarray] = {}
    for budget in budgets:
        prefix = masks[:budget]
        distance = np.sqrt(np.mean((1.0 - prefix) ** 2, axis=1))
        weights = np.exp(-((distance / max(kernel_width, 1e-8)) ** 2))
        design = np.column_stack([np.ones(len(prefix)), prefix])
        weighted = design.T * weights[None, :]
        penalty = np.eye(design.shape[1], dtype=np.float64)
        penalty[0, 0] = 0.0
        projections[budget] = np.linalg.solve(
            weighted @ design + penalty, weighted
        )
    return projections


def segmented_budget_responses(
    model: torch.nn.Module,
    original: np.ndarray,
    removed_view: np.ndarray,
    *,
    temperature: float,
    device: torch.device,
    batch_size: int,
    n_segments: int,
    masks: np.ndarray,
    projections: dict[int, np.ndarray],
    trial_batch_size: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], float]:
    if original.shape != removed_view.shape:
        raise ValueError("original and removed_view must have equal shapes")
    edges = np.linspace(0, original.shape[-1], n_segments + 1, dtype=int)
    temporal_masks = np.zeros((len(masks), original.shape[-1]), dtype=np.float32)
    for index in range(n_segments):
        temporal_masks[:, edges[index] : edges[index + 1]] = masks[:, index, None]

    response_parts = {budget: [] for budget in projections}
    mass_parts = {budget: [] for budget in projections}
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
        for budget, projection in projections.items():
            parameters = np.einsum(
                "sm,bmk->bsk", projection, probabilities[:, :budget]
            )
            coefficients = parameters[:, 1:, :]
            full_effect = coefficients.sum(axis=1)
            response_parts[budget].append(0.5 * np.abs(full_effect).sum(axis=1))
            mass_parts[budget].append(
                0.5 * np.abs(coefficients).sum(axis=(1, 2))
            )
    responses = {
        budget: np.concatenate(parts) for budget, parts in response_parts.items()
    }
    masses = {budget: np.concatenate(parts) for budget, parts in mass_parts.items()}
    return responses, masses, perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--spectral-run", type=Path, default=Path("outputs/strong_accept_ig_pilot_spectral")
    )
    parser.add_argument(
        "--spatial-run", type=Path, default=Path("outputs/strong_accept_ig_pilot_spatial_snr0")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/limesegment_budget_sweep")
    )
    parser.add_argument("--encodings", default="spectral,spatial")
    parser.add_argument("--models", default="EEGNet,FBCNet,EEGConformer,AGTCNet")
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--levels", default="0.25,0.50")
    parser.add_argument("--sample-trials", type=int, default=96)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--mask-budgets", default="10,16,32,64")
    parser.add_argument(
        "--mask-seeds", default="20260719,20260720,20260721,20260722,20260723"
    )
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
    budgets = sorted({int(value) for value in args.mask_budgets.split(",") if value})
    mask_seeds = [int(value) for value in args.mask_seeds.split(",") if value]
    minimum = 2 + 2 * args.segments
    if not budgets or budgets[0] < minimum:
        raise ValueError(f"Every mask budget must be at least {minimum}.")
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

    designs = {}
    for mask_seed in mask_seeds:
        masks, _, _ = mask_design(
            args.segments,
            budgets[-1],
            seed=mask_seed,
            kernel_width=args.kernel_width,
        )
        designs[mask_seed] = (
            masks,
            prefix_projections(masks, budgets, kernel_width=args.kernel_width),
        )

    partial_path = args.output_dir / "limesegment_budget_rows.partial.csv"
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
            int(row["mask_seed"]),
            int(row["n_masks"]),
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

            first_checkpoint = torch.load(
                Path(block.iloc[0].checkpoint), map_location="cpu", weights_only=False
            )
            wave_index = np.asarray(first_checkpoint["wave_indices"]["test"], dtype=int)
            consistent = inject(
                clean_test, wave_index, y_test, float(first_checkpoint["snr_db"])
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
                muscle_controls, selected[:, :, None, None], axis=1
            )
            x_sample = x_test[sample]
            target_sample = muscle_target[sample]
            control_sample = matched_controls[sample]

            for _, source_row in block.iterrows():
                pending_seeds = [
                    mask_seed
                    for mask_seed in mask_seeds
                    if any(
                        (
                            encoding,
                            str(source_row.model_id),
                            int(seed),
                            int(fold_id),
                            float(source_row.shortcut_probability),
                            mask_seed,
                            budget,
                        )
                        not in completed
                        for budget in budgets
                    )
                ]
                if not pending_seeds:
                    continue
                _, model = load_model(
                    Path(source_row.checkpoint),
                    n_channels=x_sample.shape[1],
                    n_times=x_sample.shape[2],
                    device=device,
                )
                for mask_seed in pending_seeds:
                    masks, projections = designs[mask_seed]
                    target_response, target_mass, elapsed = segmented_budget_responses(
                        model,
                        x_sample,
                        target_sample,
                        temperature=float(source_row.temperature),
                        device=device,
                        batch_size=args.batch_size,
                        n_segments=args.segments,
                        masks=masks,
                        projections=projections,
                        trial_batch_size=args.trial_batch_size,
                    )
                    control_responses = {budget: [] for budget in budgets}
                    control_masses = {budget: [] for budget in budgets}
                    for control_index in range(control_sample.shape[1]):
                        responses, masses, control_elapsed = segmented_budget_responses(
                            model,
                            x_sample,
                            control_sample[:, control_index],
                            temperature=float(source_row.temperature),
                            device=device,
                            batch_size=args.batch_size,
                            n_segments=args.segments,
                            masks=masks,
                            projections=projections,
                            trial_batch_size=args.trial_batch_size,
                        )
                        elapsed += control_elapsed
                        for budget in budgets:
                            control_responses[budget].append(responses[budget])
                            control_masses[budget].append(masses[budget])

                    for budget in budgets:
                        key = (
                            encoding,
                            str(source_row.model_id),
                            int(seed),
                            int(fold_id),
                            float(source_row.shortcut_probability),
                            mask_seed,
                            budget,
                        )
                        if key in completed:
                            continue
                        mean_control_response = np.stack(
                            control_responses[budget], axis=1
                        ).mean(axis=1)
                        mean_control_mass = np.stack(
                            control_masses[budget], axis=1
                        ).mean(axis=1)
                        result_rows.append(
                            {
                                "shortcut_encoding": encoding,
                                "model_id": source_row.model_id,
                                "seed": int(seed),
                                "fold_id": int(fold_id),
                                "shortcut_probability": float(
                                    source_row.shortcut_probability
                                ),
                                "mask_seed": int(mask_seed),
                                "n_masks": int(budget),
                                "total_queries_per_trial": int(
                                    budget * (1 + control_sample.shape[1])
                                ),
                                "LIMESegment_target_prob": float(
                                    target_response[budget].mean()
                                ),
                                "LIMESegment_control_prob": float(
                                    mean_control_response.mean()
                                ),
                                "LIMESegment_A_prob": float(
                                    np.abs(
                                        target_response[budget]
                                        - mean_control_response
                                    ).mean()
                                ),
                                "LIMESegment_target_mass": float(
                                    target_mass[budget].mean()
                                ),
                                "LIMESegment_control_mass": float(
                                    mean_control_mass.mean()
                                ),
                                "LIMESegment_A_mass": float(
                                    np.abs(
                                        target_mass[budget] - mean_control_mass
                                    ).mean()
                                ),
                                "max_budget_seconds": float(elapsed),
                                "max_budget_seconds_per_trial": float(
                                    elapsed / len(sample)
                                ),
                                "sample_trials": int(len(sample)),
                                "checkpoint": str(source_row.checkpoint),
                            }
                        )
                        completed.add(key)
                    pd.DataFrame(result_rows).to_csv(partial_path, index=False)
                    print(
                        f"[lime-budget] {encoding} {source_row.model_id} "
                        f"seed={int(seed)} fold={int(fold_id)} "
                        f"q={float(source_row.shortcut_probability):.2f} "
                        f"mask_seed={mask_seed} rows={len(result_rows)}",
                        flush=True,
                    )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    results = pd.DataFrame(result_rows).sort_values(
        [
            "shortcut_encoding",
            "mask_seed",
            "n_masks",
            "model_id",
            "seed",
            "fold_id",
            "shortcut_probability",
        ]
    )
    expected = (
        len(encodings)
        * len(models)
        * len(seeds)
        * len(folds)
        * len(levels)
        * len(mask_seeds)
        * len(budgets)
    )
    if len(results) != expected:
        raise AssertionError(f"Expected {expected} rows, got {len(results)}.")
    results.to_csv(args.output_dir / "limesegment_budget_rows.csv", index=False)

    protocol = {
        "method": "matched-path LIMESegment-style multivariate surrogate",
        "design": (
            "Every setting uses the same MuscleCF target and three final-view-matched "
            "control paths as CCRC-MI. Prefix mask designs provide a query-budget curve; "
            "independent mask seeds quantify surrogate randomness."
        ),
        "n_segments": args.segments,
        "mask_budgets_per_path": budgets,
        "total_queries_per_trial": [4 * budget for budget in budgets],
        "mask_seeds": mask_seeds,
        "ccrc_queries_per_trial": 11,
        "sample_trials_per_checkpoint": args.sample_trials,
        "n_rows": int(len(results)),
        "encodings": encodings,
        "models": models,
        "training_seeds": seeds,
        "folds": folds,
        "shortcut_levels": levels,
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
