from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import load_bcic2a_ordered, loso_split_subjects
from counterfactual_operator_validation import complete_view_features, trace_normalized_cov
from counterfactual_ops import remove_artifact_proxy
from spatial_nulls import coordinates, geometry_nulls
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    apply_train_zscore,
    preprocess_epochs,
)


EPS = 1e-8
DEFAULT_RUNS = {
    2026: ROOT / "outputs/full_multiseed_geometry/geometry_audits/base_geometry/conditional_multicontrol_20260713_161355",
    2027: ROOT / "outputs/full_multiseed_geometry/geometry_audits/seed_2027_geometry/conditional_multicontrol_20260713_163602",
    2028: ROOT / "outputs/full_multiseed_geometry/geometry_audits/seed_2028_geometry/conditional_multicontrol_20260713_164127",
}
FAMILY_MAP = {
    "DeepConvNet": "conventional-cnn",
    "ShallowConvNet": "conventional-cnn",
    "EEGNet": "conventional-cnn",
    "EEGNeX": "conventional-cnn",
    "FBCNet": "filter-multibranch",
    "Sinc-EEGNet": "filter-multibranch",
    "EEG-Inception": "filter-multibranch",
    "TFOC-Net": "filter-multibranch",
    "ATCNet": "temporal-attention",
    "EEG-TCNet": "temporal-attention",
    "EEGITNet": "temporal-attention",
    "LMDA-Net": "temporal-attention",
    "EEGConformer": "structured-modern",
    "AGTCNet": "structured-modern",
    "STMambaNet": "structured-modern",
    "EEG-DG": "source-only",
    "SCSN-MMD": "source-only",
    "MIRepNet": "source-only",
}


def graph_laplacian() -> np.ndarray:
    xyz = coordinates()
    distance = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    positive = distance[distance > 0]
    sigma = float(np.median(positive))
    weight = np.exp(-(distance**2) / (2.0 * sigma**2))
    np.fill_diagonal(weight, 0.0)
    nearest = np.argsort(distance, axis=1)[:, 1:6]
    mask = np.zeros_like(weight, dtype=bool)
    rows = np.arange(len(xyz))[:, None]
    mask[rows, nearest] = True
    mask |= mask.T
    weight *= mask
    degree = np.diag(weight.sum(axis=1))
    return degree - weight


def normalized_psd(x: np.ndarray) -> np.ndarray:
    psd = np.abs(np.fft.rfft(x.astype(np.float64), axis=-1)) ** 2
    return psd / np.maximum(psd.sum(axis=-1, keepdims=True), EPS)


def phase_synchrony(x: np.ndarray, sfreq: float, low: float, high: float) -> np.ndarray:
    fft = np.fft.rfft(x.astype(np.float64), axis=-1)
    frequency = np.fft.rfftfreq(x.shape[-1], d=1.0 / sfreq)
    selected = (frequency >= low) & (frequency <= high)
    unit = fft[..., selected] / np.maximum(np.abs(fft[..., selected]), EPS)
    resultant = np.abs(unit.sum(axis=1)) ** 2
    channels = x.shape[1]
    pairwise = (resultant - channels) / max(channels * (channels - 1), 1)
    return pairwise.mean(axis=1)


def base_view_context(
    base: np.ndarray, sfreq: float, laplacian: np.ndarray
) -> dict[str, np.ndarray]:
    base64 = base.astype(np.float64)
    base_psd = normalized_psd(base64).sum(axis=1)
    base_psd /= np.maximum(base_psd.sum(axis=1, keepdims=True), EPS)
    base_lap = np.einsum("cd,ndt->nct", laplacian, base64)
    return {
        "energy": np.sum(base64**2, axis=(1, 2)) + EPS,
        "psd": base_psd,
        "covariance": trace_normalized_cov(base64),
        "laplacian": np.log(np.mean(base_lap**2, axis=(1, 2)) + EPS),
        "low_phase": phase_synchrony(base, sfreq, 0.5, 4.0),
        "high_phase": phase_synchrony(base, sfreq, 30.0, 40.0),
    }


def fit_source_reference(source_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.mean(source_features, axis=0)
    scale = np.std(source_features, axis=0, ddof=1)
    return center, np.where(scale > 1e-6, scale, 1.0)


def source_distance(
    features: np.ndarray, source_reference: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    center, scale = source_reference
    return np.sqrt(np.mean(((features - center) / scale) ** 2, axis=1))


def scalar_view_metrics(
    base: np.ndarray,
    view: np.ndarray,
    sfreq: float,
    laplacian: np.ndarray,
    source_reference: tuple[np.ndarray, np.ndarray],
    base_context: dict[str, np.ndarray],
) -> np.ndarray:
    view64 = view.astype(np.float64)
    base_energy = base_context["energy"]
    view_energy = np.sum(view64**2, axis=(1, 2))
    energy_shift = (view_energy - base_energy) / base_energy

    base_psd = base_context["psd"]
    view_psd = normalized_psd(view64).sum(axis=1)
    view_psd /= np.maximum(view_psd.sum(axis=1, keepdims=True), EPS)
    spectral_shift = np.linalg.norm(view_psd - base_psd, axis=1)

    covariance_shift = np.linalg.norm(
        trace_normalized_cov(view64) - base_context["covariance"], axis=(1, 2)
    )
    view_lap = np.einsum("cd,ndt->nct", laplacian, view64)
    spatial_shift = (
        np.log(np.mean(view_lap**2, axis=(1, 2)) + EPS) - base_context["laplacian"]
    )
    low_phase_shift = (
        phase_synchrony(view, sfreq, 0.5, 4.0) - base_context["low_phase"]
    )
    high_phase_shift = (
        phase_synchrony(view, sfreq, 30.0, 40.0) - base_context["high_phase"]
    )
    ood = source_distance(complete_view_features(view, sfreq), source_reference)
    return np.column_stack(
        [
            energy_shift,
            spectral_shift,
            covariance_shift,
            spatial_shift,
            low_phase_shift,
            high_phase_shift,
            ood,
        ]
    )


def control_views(x: np.ndarray, target: np.ndarray) -> np.ndarray:
    delta = target.astype(np.float64) - x.astype(np.float64)
    return np.stack(
        [(x.astype(np.float64) + delta[:, item.permutation, :]).astype(np.float32) for item in geometry_nulls()],
        axis=1,
    )


def matching_scale(target: np.ndarray, controls: np.ndarray) -> np.ndarray:
    differences = np.abs(controls - target[:, None, :]).reshape(-1, controls.shape[-1])
    scale = np.quantile(differences, 0.75, axis=0) - np.quantile(differences, 0.25, axis=0)
    fallback = np.std(differences, axis=0, ddof=1)
    return np.where(scale > 1e-8, scale, np.maximum(fallback, 1e-8))


def pair_diagnostics(
    target: np.ndarray, controls: np.ndarray, selected: np.ndarray
) -> dict[str, float]:
    target64 = target.astype(np.float64)
    target_psd = normalized_psd(target64)
    target_cov = trace_normalized_cov(target64)
    rows: dict[str, float] = {}
    for label, index in (("all", None), ("selected", selected)):
        if index is None:
            chosen = controls
        else:
            chosen = np.take_along_axis(controls, index[:, :, None], axis=1)
        difference = np.abs(chosen - target64[:, None, :])
        rows[f"{label}_scalar_gap"] = float(difference.mean())
    return rows


def paired_bootstrap_difference(
    coordinate: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    *,
    seed: int,
    n_boot: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    observed = float(
        spearmanr(coordinate, positive).statistic - spearmanr(coordinate, negative).statistic
    )
    samples = []
    for _ in range(n_boot):
        index = rng.integers(0, len(coordinate), len(coordinate))
        left = spearmanr(coordinate[index], positive[index]).statistic
        right = spearmanr(coordinate[index], negative[index]).statistic
        if np.isfinite(left) and np.isfinite(right):
            samples.append(float(left - right))
    values = np.asarray(samples)
    low, high = np.quantile(values, [0.025, 0.975])
    p_value = 2.0 * min(
        (1.0 + np.sum(values <= 0.0)) / (1.0 + len(values)),
        (1.0 + np.sum(values >= 0.0)) / (1.0 + len(values)),
    )
    return {
        "delta_rho": observed,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "paired_bootstrap_p": float(p_value),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/conditional_geometry_matching",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--folds", nargs="*", type=int, default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds = args.folds or list(range(1, 10))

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
    laplacian = graph_laplacian()
    selection_frames = []
    diagnostic_rows = []

    for fold_id in folds:
        split = loso_split_subjects(fold_id)
        train = np.isin(bundle.subject, split["train_subjects"])
        val = bundle.subject == split["val_subject"]
        test = bundle.subject == split["test_subject"]
        x_train, x_val, x_test = apply_train_zscore(x_all[train], x_all[val], x_all[test])
        source_x = np.concatenate([x_train, x_val])
        if len(source_x) > 1536:
            source_index = np.linspace(0, len(source_x) - 1, 1536, dtype=int)
            source_x = source_x[source_index]
        source_reference = fit_source_reference(complete_view_features(source_x, sfreq))
        del source_x

        val_target = remove_artifact_proxy(x_val, sfreq)
        val_controls = control_views(x_val, val_target)
        val_context = base_view_context(x_val, sfreq, laplacian)
        val_target_metrics = scalar_view_metrics(
            x_val, val_target, sfreq, laplacian, source_reference, val_context
        )
        val_control_metrics = np.stack(
            [
                scalar_view_metrics(
                    x_val,
                    val_controls[:, idx],
                    sfreq,
                    laplacian,
                    source_reference,
                    val_context,
                )
                for idx in range(val_controls.shape[1])
            ],
            axis=1,
        )
        scale = matching_scale(val_target_metrics, val_control_metrics)
        del val_target, val_controls, val_target_metrics, val_control_metrics, val_context

        test_target = remove_artifact_proxy(x_test, sfreq)
        test_controls = control_views(x_test, test_target)
        test_context = base_view_context(x_test, sfreq, laplacian)
        target_metrics = scalar_view_metrics(
            x_test, test_target, sfreq, laplacian, source_reference, test_context
        )
        control_metrics = np.stack(
            [
                scalar_view_metrics(
                    x_test,
                    test_controls[:, idx],
                    sfreq,
                    laplacian,
                    source_reference,
                    test_context,
                )
                for idx in range(test_controls.shape[1])
            ],
            axis=1,
        )
        feature_weights = np.ones(7, dtype=float)
        standardized_gap = (
            (control_metrics - target_metrics[:, None, :]) / scale[None, None, :]
        )
        distances = np.sqrt(
            np.average(standardized_gap**2, axis=2, weights=feature_weights)
        )
        control_order = np.argsort(distances, axis=1)
        selected = control_order[:, : args.top_k]
        selected_metrics = np.take_along_axis(
            control_metrics, selected[:, :, None], axis=1
        ).mean(axis=1)
        all_metrics = control_metrics.mean(axis=1)
        metric_names = [
            "energy",
            "spectrum",
            "covariance",
            "spatial_laplacian",
            "low_phase",
            "high_phase",
            "source_ood",
        ]
        row: dict[str, float | int | str] = {
            "fold_id": fold_id,
            "n_trials": int(len(x_test)),
            "top_k": args.top_k,
            "mean_selected_distance": float(
                np.take_along_axis(distances, selected, axis=1).mean()
            ),
            "mean_all_distance": float(distances.mean()),
            "target_source_ood_mean": float(target_metrics[:, 6].mean()),
            "all_control_source_ood_mean": float(all_metrics[:, 6].mean()),
            "selected_control_source_ood_mean": float(selected_metrics[:, 6].mean()),
        }
        for index, name in enumerate(metric_names):
            row[f"all_{name}_abs_gap"] = float(
                np.mean(np.abs(all_metrics[:, index] - target_metrics[:, index]))
            )
            row[f"selected_{name}_abs_gap"] = float(
                np.mean(np.abs(selected_metrics[:, index] - target_metrics[:, index]))
            )
        diagnostic_rows.append(row)
        selection_frame = pd.DataFrame(
                {
                    "fold_id": fold_id,
                    "test_subject": fold_id,
                    "trial_order": bundle.trial_order[test].astype(int),
                    "selected_controls": [
                        ",".join(str(value + 1) for value in values) for values in selected
                    ],
                    "control_order": [
                        ",".join(str(value + 1) for value in values)
                        for values in control_order
                    ],
                    "selected_distance": np.take_along_axis(
                        distances, selected, axis=1
                    ).mean(axis=1),
                    "all_distance": distances.mean(axis=1),
                }
            )
        for index in range(7):
            selection_frame[f"control_{index + 1}_distance"] = distances[:, index]
        selection_frames.append(selection_frame)
        print(f"[conditional-geometry] fold {fold_id}", flush=True)

    selections = pd.concat(selection_frames, ignore_index=True)
    diagnostics = pd.DataFrame(diagnostic_rows)
    selections.to_csv(args.output_dir / "trial_control_selection.csv", index=False)
    diagnostics.to_csv(args.output_dir / "view_matching_by_fold.csv", index=False)

    endpoint = pd.read_csv(
        ROOT / "outputs/final_multiseed_validation/final_validation_model_summary.csv"
    )[
        [
            "model_id",
            "synthetic_smr_slope",
            "artifact_flip",
            "emg_flip",
            "eog_flip",
            "clean_control_flip",
        ]
    ]
    seed_frames = []
    for seed, run_dir in DEFAULT_RUNS.items():
        trial = pd.read_csv(run_dir / "conditional_multicontrol_trial.csv")
        trial = trial.merge(
            selections,
            on=["fold_id", "test_subject", "trial_order"],
            validate="many_to_one",
        )
        control_columns = [f"response_artifact_control_{index}" for index in range(1, 8)]
        response_matrix = trial[control_columns].to_numpy()
        control_order = np.asarray(
            [[int(value) - 1 for value in values.split(",")] for values in trial.control_order]
        )
        for top_k in (1, 3, 5, 7):
            selected_response = np.take_along_axis(
                response_matrix, control_order[:, :top_k], axis=1
            ).mean(axis=1)
            trial[f"A_k{top_k}"] = trial.response_artifact_target - selected_response
        trial["A_conditional"] = trial["A_k3"]
        trial["TD"] = 0.5 * (trial.response_erd_target + trial.response_cov_target)
        trial["AR"] = trial.response_artifact_target
        trial["seed"] = seed
        seed_frames.append(
            trial.groupby(["model_id", "test_subject", "seed"], as_index=False).agg(
                TD=("TD", "mean"),
                AR=("AR", "mean"),
                A_conditional=("A_conditional", "mean"),
                A_k1=("A_k1", "mean"),
                A_k3=("A_k3", "mean"),
                A_k5=("A_k5", "mean"),
                A_k7=("A_k7", "mean"),
            )
        )
    subject = pd.concat(seed_frames, ignore_index=True)
    model = subject.groupby("model_id", as_index=False).agg(
        TD=("TD", "mean"),
        AR=("AR", "mean"),
        A_conditional=("A_conditional", "mean"),
        A_k1=("A_k1", "mean"),
        A_k3=("A_k3", "mean"),
        A_k5=("A_k5", "mean"),
        A_k7=("A_k7", "mean"),
    )
    model["architecture_family"] = model.model_id.map(FAMILY_MAP)
    model = model.merge(endpoint, on="model_id", validate="one_to_one")
    model.to_csv(args.output_dir / "conditional_coordinate_model_summary.csv", index=False)
    subject.to_csv(args.output_dir / "conditional_coordinate_subject_summary.csv", index=False)

    associations = []
    for coordinate, outcome in (
        ("TD", "synthetic_smr_slope"),
        ("AR", "artifact_flip"),
        ("AR", "clean_control_flip"),
        ("A_conditional", "emg_flip"),
        ("A_conditional", "artifact_flip"),
        ("A_conditional", "clean_control_flip"),
    ):
        result = spearmanr(model[coordinate], model[outcome])
        associations.append(
            {
                "coordinate": coordinate,
                "outcome": outcome,
                "rho": float(result.statistic),
                "p_value": float(result.pvalue),
                "n_models": len(model),
            }
        )
    pd.DataFrame(associations).to_csv(
        args.output_dir / "construct_associations.csv", index=False
    )

    top_k_rows = []
    for top_k in (1, 3, 5, 7):
        coordinate = f"A_k{top_k}"
        for outcome in ("emg_flip", "artifact_flip", "clean_control_flip"):
            result = spearmanr(model[coordinate], model[outcome])
            top_k_rows.append(
                {
                    "top_k": top_k,
                    "outcome": outcome,
                    "rho": float(result.statistic),
                    "p_value": float(result.pvalue),
                }
            )
    pd.DataFrame(top_k_rows).to_csv(
        args.output_dir / "top_k_sensitivity.csv", index=False
    )

    specificity_rows = []
    for coordinate, positive in (("AR", "artifact_flip"), ("A_conditional", "emg_flip")):
        specificity_rows.append(
            {
                "coordinate": coordinate,
                "positive_endpoint": positive,
                "negative_endpoint": "clean_control_flip",
                **paired_bootstrap_difference(
                    model[coordinate].to_numpy(),
                    model[positive].to_numpy(),
                    model.clean_control_flip.to_numpy(),
                    seed=20260720 + len(specificity_rows),
                    n_boot=args.n_bootstrap,
                ),
            }
        )
    pd.DataFrame(specificity_rows).to_csv(
        args.output_dir / "artifact_specificity_difference.csv", index=False
    )

    family_rows = []
    for omitted in sorted(model.architecture_family.unique()):
        kept = model[model.architecture_family.ne(omitted)]
        for coordinate, outcome in (
            ("TD", "synthetic_smr_slope"),
            ("AR", "artifact_flip"),
            ("A_conditional", "emg_flip"),
        ):
            result = spearmanr(kept[coordinate], kept[outcome])
            family_rows.append(
                {
                    "omitted_family": omitted,
                    "coordinate": coordinate,
                    "outcome": outcome,
                    "n_models": len(kept),
                    "rho": float(result.statistic),
                    "p_value": float(result.pvalue),
                }
            )
    family = pd.DataFrame(family_rows)
    family.to_csv(args.output_dir / "leave_one_family_out.csv", index=False)

    summary = {
        "top_k": args.top_k,
        "n_trials": int(len(selections)),
        "matching_features": metric_names,
        "matching_feature_weights": {
            name: float(weight)
            for name, weight in zip(metric_names, feature_weights, strict=True)
        },
        "top_k_sensitivity": top_k_rows,
        "mean_distance_reduction": float(
            1.0 - diagnostics.mean_selected_distance.mean() / diagnostics.mean_all_distance.mean()
        ),
        "metric_gap_reduction": {
            name: float(
                1.0
                - diagnostics[f"selected_{name}_abs_gap"].mean()
                / diagnostics[f"all_{name}_abs_gap"].mean()
            )
            for name in metric_names
        },
        "family_loo_ranges": (
            family.groupby("coordinate")
            .agg(rho_min=("rho", "min"), rho_max=("rho", "max"), p_max=("p_value", "max"))
            .reset_index()
            .to_dict("records")
        ),
        "streaming_safe": True,
        "selection_statistics": "training/validation-subject scale; current trial only",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
