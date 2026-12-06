from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import balanced_accuracy_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import CH_NAMES, load_bcic2a_ordered, loso_split_subjects
from audit_second_order_from_checkpoints import _load_model
from conditional_geometry_matching_analysis import (
    base_view_context,
    control_views,
    fit_source_reference,
    graph_laplacian,
    matching_scale,
    scalar_view_metrics,
)
from counterfactual_operator_validation import complete_view_features
from counterfactual_ops import (
    bandpass_epochs,
    covariance_task_counterfactual,
    fit_covariance_task_model,
    remove_artifact_low_frequency,
    remove_artifact_muscle_band,
    remove_task_erd_ers,
)
from external_artifact_injection_validation import (
    inject_at_snr,
    load_wave_bank,
    make_projected_noise,
)
from risk_features import probs_from_logits
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    TEMP_GRID,
    collect_logits,
    preprocess_epochs,
    select_temperature,
)


DEFAULT_RUNS = {
    2026: ROOT
    / "outputs/health_replaced_runs/ccrc_sota_train_audit_health_replaced_20260705_094548",
    2027: ROOT
    / "outputs/full_multiseed_geometry/ccrc_sota_train_audit_mi_sota_car_250_20260713_000810",
    2028: ROOT
    / "outputs/full_multiseed_geometry/ccrc_sota_train_audit_mi_sota_car_250_20260713_080740",
}


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32, copy=False)


def model_probabilities(
    model: torch.nn.Module,
    x: np.ndarray,
    device: torch.device,
    temperature: float,
    batch_size: int,
) -> np.ndarray:
    logits = collect_logits(model, x, device, batch_size=batch_size)
    if bool(getattr(model, "returns_log_probs", False)):
        logits = np.log(np.maximum(np.exp(logits), 1e-12))
    return probs_from_logits(logits, temperature)


def response(p_base: np.ndarray, p_view: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probability_distance = 0.5 * np.abs(p_base - p_view).sum(axis=1)
    flip = p_base.argmax(axis=1) != p_view.argmax(axis=1)
    common = 0.5 * (probability_distance + flip.astype(float))
    return common, probability_distance, flip.astype(float)


def matched_views(
    x_source: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    val_target: np.ndarray,
    test_target: np.ndarray,
    sfreq: float,
) -> tuple[np.ndarray, dict[str, float]]:
    laplacian = graph_laplacian()
    source = x_source
    if len(source) > 1536:
        source = source[np.linspace(0, len(source) - 1, 1536, dtype=int)]
    source_reference = fit_source_reference(complete_view_features(source, sfreq))

    val_controls = control_views(x_val, val_target)
    val_context = base_view_context(x_val, sfreq, laplacian)
    val_target_metrics = scalar_view_metrics(
        x_val, val_target, sfreq, laplacian, source_reference, val_context
    )
    val_control_metrics = np.stack(
        [
            scalar_view_metrics(
                x_val,
                val_controls[:, index],
                sfreq,
                laplacian,
                source_reference,
                val_context,
            )
            for index in range(7)
        ],
        axis=1,
    )
    scale = matching_scale(val_target_metrics, val_control_metrics)

    test_controls = control_views(x_test, test_target)
    test_context = base_view_context(x_test, sfreq, laplacian)
    test_target_metrics = scalar_view_metrics(
        x_test, test_target, sfreq, laplacian, source_reference, test_context
    )
    test_control_metrics = np.stack(
        [
            scalar_view_metrics(
                x_test,
                test_controls[:, index],
                sfreq,
                laplacian,
                source_reference,
                test_context,
            )
            for index in range(7)
        ],
        axis=1,
    )
    standardized = (test_control_metrics - test_target_metrics[:, None, :]) / scale[
        None, None, :
    ]
    distances = np.sqrt(np.mean(standardized**2, axis=2))
    selected = np.argsort(distances, axis=1)[:, :3]
    selected_distances = np.take_along_axis(distances, selected, axis=1)
    selected_metrics = np.take_along_axis(
        test_control_metrics, selected[:, :, None], axis=1
    )
    views = np.stack(
        [test_controls[np.arange(len(x_test)), selected[:, index]] for index in range(3)],
        axis=1,
    )
    diagnostics = {
        "all_composite_distance": float(distances.mean()),
        "selected_composite_distance": float(selected_distances.mean()),
        "distance_reduction_fraction": float(
            1.0 - selected_distances.mean() / max(distances.mean(), 1e-12)
        ),
        "target_source_distance": float(test_target_metrics[:, 6].mean()),
        "all_control_source_distance": float(test_control_metrics[:, :, 6].mean()),
        "selected_control_source_distance": float(selected_metrics[:, :, 6].mean()),
    }
    return views, diagnostics


def bootstrap_rho_difference(
    coordinate: np.ndarray,
    source: np.ndarray,
    control: np.ndarray,
    *,
    seed: int,
    samples: int = 10000,
) -> tuple[float, float, float]:
    if len(coordinate) < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        index = rng.integers(0, len(coordinate), len(coordinate))
        source_rho = spearmanr(coordinate[index], source[index]).statistic
        control_rho = spearmanr(coordinate[index], control[index]).statistic
        if np.isfinite(source_rho) and np.isfinite(control_rho):
            values.append(float(source_rho - control_rho))
    if not values:
        return float("nan"), float("nan"), float("nan")
    low, high = np.quantile(values, [0.025, 0.975])
    observed = float(
        spearmanr(coordinate, source).statistic
        - spearmanr(coordinate, control).statistic
    )
    return observed, float(low), float(high)


def crossed_seed_fold_intervals(
    coordinates: pd.DataFrame,
    *,
    samples: int = 10000,
) -> pd.DataFrame:
    coordinate_names = [
        "TD",
        "TD_prob",
        "AR_low",
        "A_low",
        "AR_muscle",
        "A_muscle",
        "AR_low_prob",
        "A_low_prob",
        "AR_muscle_prob",
        "A_muscle_prob",
    ]
    rows = []
    for model_index, (model_id, part) in enumerate(
        coordinates.groupby("model_id", sort=True)
    ):
        seeds = sorted(part.seed.unique())
        folds = sorted(part.fold_id.unique())
        rng = np.random.default_rng(20260714 + model_index)
        seed_index = rng.integers(0, len(seeds), size=(samples, len(seeds)))
        fold_index = rng.integers(0, len(folds), size=(samples, len(folds)))
        for coordinate in coordinate_names:
            matrix = (
                part.pivot(index="seed", columns="fold_id", values=coordinate)
                .reindex(index=seeds, columns=folds)
                .to_numpy(float)
            )
            if not np.isfinite(matrix).all():
                raise ValueError(
                    f"Incomplete seed-fold matrix for {model_id} {coordinate}"
                )
            sampled = matrix[
                seed_index[:, :, None], fold_index[:, None, :]
            ].mean(axis=(1, 2))
            low, high = np.quantile(sampled, [0.025, 0.975])
            rows.append(
                {
                    "model_id": model_id,
                    "coordinate": coordinate,
                    "mean": float(matrix.mean()),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "n_seeds": len(seeds),
                    "n_folds": len(folds),
                }
            )
    return pd.DataFrame(rows)


def seed_rank_stability(coordinates: pd.DataFrame) -> pd.DataFrame:
    names = [
        "TD_prob",
        "AR_low_prob",
        "A_low_prob",
        "AR_muscle_prob",
        "A_muscle_prob",
    ]
    seed_model = coordinates.groupby(
        ["seed", "model_id"], as_index=False
    )[names].mean()
    seeds = sorted(seed_model.seed.unique())
    rows = []
    for coordinate in names:
        wide = seed_model.pivot(
            index="model_id", columns="seed", values=coordinate
        )
        for left_index, left in enumerate(seeds):
            for right in seeds[left_index + 1 :]:
                result = spearmanr(wide[left], wide[right])
                rows.append(
                    {
                        "coordinate": coordinate,
                        "seed_left": left,
                        "seed_right": right,
                        "rho": float(result.statistic),
                        "p_value": float(result.pvalue),
                        "n_models": int(len(wide)),
                    }
                )
    return pd.DataFrame(rows)


def summarize(
    coordinates: pd.DataFrame,
    injections: pd.DataFrame,
    output_dir: Path,
) -> dict:
    coordinate_model = coordinates.groupby("model_id", as_index=False).agg(
        balanced_accuracy=("balanced_accuracy", "mean"),
        parameter_count=("parameter_count", "first"),
        TD=("TD", "mean"),
        TD_prob=("TD_prob", "mean"),
        AR_low=("AR_low", "mean"),
        A_low=("A_low", "mean"),
        AR_low_prob=("AR_low_prob", "mean"),
        A_low_prob=("A_low_prob", "mean"),
        AR_muscle=("AR_muscle", "mean"),
        A_muscle=("A_muscle", "mean"),
        AR_muscle_prob=("AR_muscle_prob", "mean"),
        A_muscle_prob=("A_muscle_prob", "mean"),
    )
    injection_model = injections.groupby(
        ["model_id", "band", "source"], as_index=False
    ).agg(
        probability_distance=("probability_distance", "mean"),
        flip_rate=("flip_rate", "mean"),
    )
    wide_prob = injection_model.pivot(
        index="model_id", columns=["band", "source"], values="probability_distance"
    )
    wide_flip = injection_model.pivot(
        index="model_id", columns=["band", "source"], values="flip_rate"
    )
    model = coordinate_model.copy()
    for band, source in [("low", "artifact"), ("low", "clean"), ("muscle", "artifact"), ("muscle", "clean")]:
        model[f"{band}_{source}_probability_distance"] = model.model_id.map(
            wide_prob[(band, source)]
        )
        model[f"{band}_{source}_flip_rate"] = model.model_id.map(
            wide_flip[(band, source)]
        )
    for band in ["low", "muscle"]:
        for endpoint in ["probability_distance", "flip_rate"]:
            model[f"{band}_source_minus_clean_{endpoint}"] = (
                model[f"{band}_artifact_{endpoint}"]
                - model[f"{band}_clean_{endpoint}"]
            )

    association_rows = []
    # Construct associations use probability distance on both sides. This
    # prevents a shared hard-flip term from inflating the coordinate--endpoint
    # relationship. The flip-inclusive response is retained as a sensitivity
    # analysis.
    primary_pairs = [
        ("AR_low_prob", "AR_low", "low"),
        ("A_low_prob", "A_low", "low"),
        ("AR_muscle_prob", "AR_muscle", "muscle"),
        ("A_muscle_prob", "A_muscle", "muscle"),
    ]
    for index, (validation_coordinate, coordinate, band) in enumerate(primary_pairs):
        x = model[validation_coordinate].to_numpy(float)
        source = model[f"{band}_artifact_probability_distance"].to_numpy(float)
        control = model[f"{band}_clean_probability_distance"].to_numpy(float)
        specificity = source - control
        source_test = spearmanr(x, source)
        control_test = spearmanr(x, control)
        specificity_test = spearmanr(x, specificity)
        delta, delta_low, delta_high = bootstrap_rho_difference(
            x, source, control, seed=20260714 + index
        )
        association_rows.append(
            {
                "coordinate": coordinate,
                "validation_coordinate": validation_coordinate,
                "band": band,
                "n_models": len(model),
                "source_rho": float(source_test.statistic),
                "source_p": float(source_test.pvalue),
                "clean_rho": float(control_test.statistic),
                "clean_p": float(control_test.pvalue),
                "source_minus_clean_rho": float(specificity_test.statistic),
                "source_minus_clean_p": float(specificity_test.pvalue),
                "source_minus_clean_rho_difference": delta,
                "rho_difference_ci_low": delta_low,
                "rho_difference_ci_high": delta_high,
            }
        )

    paired_rows = []
    for band_index, band in enumerate(["low", "muscle"]):
        for endpoint_index, endpoint in enumerate(
            ["probability_distance", "flip_rate"]
        ):
            source = model[f"{band}_artifact_{endpoint}"].to_numpy(float)
            control = model[f"{band}_clean_{endpoint}"].to_numpy(float)
            difference = source - control
            test = wilcoxon(source, control, alternative="greater", zero_method="wilcox")
            rng = np.random.default_rng(
                20260714 + 10 * band_index + endpoint_index
            )
            selected = rng.integers(
                0, len(difference), size=(10000, len(difference))
            )
            boot = difference[selected].mean(axis=1)
            ci_low, ci_high = np.quantile(boot, [0.025, 0.975])
            paired_rows.append(
                {
                    "band": band,
                    "endpoint": endpoint,
                    "n_models": len(model),
                    "artifact_mean": float(np.mean(source)),
                    "clean_mean": float(np.mean(control)),
                    "artifact_minus_clean_mean": float(np.mean(difference)),
                    "artifact_minus_clean_ci_low": float(ci_low),
                    "artifact_minus_clean_ci_high": float(ci_high),
                    "positive_models": int(np.sum(source > control)),
                    "wilcoxon_p": float(test.pvalue),
                }
            )

    intervals = crossed_seed_fold_intervals(coordinates)
    stability = seed_rank_stability(coordinates)
    natural_task_columns = [
        "model_id",
        "task_true_class_drop_correct_hand",
        "task_drop_positive_fraction_correct_hand",
        "task_lateralization_drop_rho",
        "n_correct_hand",
    ]
    natural_task = coordinates[natural_task_columns].groupby(
        "model_id", as_index=False
    ).agg(
        task_true_class_drop_correct_hand=(
            "task_true_class_drop_correct_hand",
            "mean",
        ),
        task_drop_positive_fraction_correct_hand=(
            "task_drop_positive_fraction_correct_hand",
            "mean",
        ),
        task_lateralization_drop_rho=("task_lateralization_drop_rho", "mean"),
        n_correct_hand=("n_correct_hand", "sum"),
    )
    drop_test = wilcoxon(
        natural_task.task_true_class_drop_correct_hand,
        alternative="greater",
        zero_method="wilcox",
    )

    coordinates.to_csv(output_dir / "frequency_aligned_coordinate_folds.csv", index=False)
    injections.to_csv(output_dir / "frequency_aligned_injection_folds.csv", index=False)
    model.to_csv(output_dir / "frequency_aligned_model_summary.csv", index=False)
    pd.DataFrame(association_rows).to_csv(
        output_dir / "frequency_aligned_associations.csv", index=False
    )
    pd.DataFrame(paired_rows).to_csv(
        output_dir / "frequency_aligned_paired_specificity.csv", index=False
    )
    intervals.to_csv(
        output_dir / "frequency_aligned_coordinate_intervals.csv", index=False
    )
    stability.to_csv(
        output_dir / "frequency_aligned_seed_rank_stability.csv", index=False
    )
    natural_task.to_csv(
        output_dir / "natural_task_lateralization_validation.csv", index=False
    )
    summary = {
        "n_models": int(model.model_id.nunique()),
        "n_seeds": int(coordinates.seed.nunique()),
        "n_folds": int(coordinates.fold_id.nunique()),
        "n_injection_views": int(len(injections)),
        "n_injection_model_trial_evaluations": int(injections.n_trials.sum()),
        "design": "band-, SNR-, and projection-matched artifact versus clean-EEG source validation",
        "associations": association_rows,
        "paired_specificity": paired_rows,
        "natural_task_validation": {
            "positive_true_class_drop_models": int(
                (natural_task.task_true_class_drop_correct_hand > 0).sum()
            ),
            "mean_true_class_drop": float(
                natural_task.task_true_class_drop_correct_hand.mean()
            ),
            "true_class_drop_wilcoxon_p": float(drop_test.pvalue),
            "positive_lateralization_association_models": int(
                (natural_task.task_lateralization_drop_rho > 0).sum()
            ),
            "median_lateralization_association": float(
                natural_task.task_lateralization_drop_rho.median()
            ),
        },
        "seed_rank_stability": {
            coordinate: {
                "rho_min": float(part.rho.min()),
                "rho_max": float(part.rho.max()),
            }
            for coordinate, part in stability.groupby("coordinate")
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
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
    n_times = x_all.shape[-1]
    data_root = args.eegdenoise_root / "data"
    banks = {
        ("low", "artifact"): load_wave_bank(
            data_root, "EOG_all_epochs.npy", n_times, sfreq, (0.5, 4.0)
        ),
        ("low", "clean"): load_wave_bank(
            data_root, "EEG_all_epochs.npy", n_times, sfreq, (0.5, 4.0)
        ),
        ("muscle", "artifact"): load_wave_bank(
            data_root, "EMG_all_epochs.npy", n_times, sfreq, (30.0, 40.0)
        ),
        ("muscle", "clean"): load_wave_bank(
            data_root, "EEG_all_epochs.npy", n_times, sfreq, (30.0, 40.0)
        ),
    }
    projected = {
        key: make_projected_noise(bank, "eog" if key[0] == "low" else "emg")
        for key, bank in banks.items()
    }
    model_ids = [
        value.strip()
        for value in args.models.split(",")
        if value.strip()
    ]
    if not model_ids:
        model_ids = pd.read_csv(
            ROOT / "outputs/geometry_multiseed_audit/multiseed_model_summary.csv"
        ).model_id.tolist()
    folds = [int(value) for value in args.folds.split(",")]
    snrs = [float(value) for value in args.snrs.split(",")]
    partial_coordinates = args.output_dir / "frequency_aligned_coordinate_folds.partial.csv"
    partial_injections = args.output_dir / "frequency_aligned_injection_folds.partial.csv"
    partial_matching = args.output_dir / "frequency_aligned_matching_diagnostics.partial.csv"
    if args.resume and partial_coordinates.exists() and partial_injections.exists():
        coordinate_rows = pd.read_csv(partial_coordinates).to_dict(orient="records")
        injection_rows = pd.read_csv(partial_injections).to_dict(orient="records")
        matching_rows = (
            pd.read_csv(partial_matching).to_dict(orient="records")
            if partial_matching.exists()
            else []
        )
    else:
        coordinate_rows, injection_rows, matching_rows = [], [], []
    completed = {
        (int(row["seed"]), int(row["fold_id"]), str(row["model_id"]))
        for row in coordinate_rows
    }

    checkpoint_runs = dict(DEFAULT_RUNS)
    if args.checkpoint_runs:
        checkpoint_runs = {}
        for item in args.checkpoint_runs:
            seed_text, path_text = item.split("=", 1)
            checkpoint_runs[int(seed_text)] = Path(path_text)
    checkpoint_overrides = {}
    for item in args.checkpoint_overrides:
        seed_text, path_text = item.split("=", 1)
        checkpoint_overrides[int(seed_text)] = Path(path_text)

    matched_folds = {
        (int(row["seed"]), int(row["fold_id"]), str(row["band"]))
        for row in matching_rows
    }
    for seed, run_dir in checkpoint_runs.items():
        if args.seeds and seed not in [int(value) for value in args.seeds.split(",")]:
            continue
        for fold_id in folds:
            split = loso_split_subjects(fold_id)
            train_mask = np.isin(bundle.subject, split["train_subjects"])
            val_mask = bundle.subject == split["val_subject"]
            test_mask = bundle.subject == split["test_subject"]
            clean_train, y_train = x_all[train_mask], bundle.y[train_mask]
            clean_val, y_val = x_all[val_mask], bundle.y[val_mask]
            clean_test, y_test = x_all[test_mask], bundle.y[test_mask]
            source_mean = clean_train.mean(axis=(0, 2), keepdims=True)
            source_std = np.maximum(clean_train.std(axis=(0, 2), keepdims=True), 1e-6)
            x_train = normalize(clean_train, source_mean, source_std)
            x_val = normalize(clean_val, source_mean, source_std)
            x_test = normalize(clean_test, source_mean, source_std)
            source = np.concatenate([x_train, x_val])
            covariance_model = fit_covariance_task_model(
                source, np.concatenate([y_train, y_val]), sfreq
            )
            task_erd = remove_task_erd_ers(x_test, sfreq)
            task_cov = covariance_task_counterfactual(
                x_test, sfreq, covariance_model
            )
            natural_task_band = bandpass_epochs(clean_test, sfreq, 8.0, 30.0)
            c3_index = CH_NAMES.index("C3")
            c4_index = CH_NAMES.index("C4")
            c3_log_power = np.log(
                np.mean(natural_task_band[:, c3_index] ** 2, axis=1) + 1e-12
            )
            c4_log_power = np.log(
                np.mean(natural_task_band[:, c4_index] ** 2, axis=1) + 1e-12
            )
            natural_lateralization = np.where(
                y_test == 0,
                c3_log_power - c4_log_power,
                c4_log_power - c3_log_power,
            )

            low_val = remove_artifact_low_frequency(x_val, sfreq)
            low_test = remove_artifact_low_frequency(x_test, sfreq)
            muscle_val = remove_artifact_muscle_band(x_val, sfreq)
            muscle_test = remove_artifact_muscle_band(x_test, sfreq)
            selected_views = {}
            for band, val_target, test_target in [
                ("low", low_val, low_test),
                ("muscle", muscle_val, muscle_test),
            ]:
                selected_views[band], diagnostics = matched_views(
                    source, x_val, x_test, val_target, test_target, sfreq
                )
                matching_key = (seed, fold_id, band)
                if matching_key not in matched_folds:
                    matching_rows.append(
                        {
                            "seed": seed,
                            "fold_id": fold_id,
                            "band": band,
                            **diagnostics,
                        }
                    )
                    matched_folds.add(matching_key)
                    pd.DataFrame(matching_rows).to_csv(partial_matching, index=False)
            injection_views = {}
            rng = np.random.default_rng(seed * 100 + fold_id)
            for band in ["low", "muscle"]:
                n_bank = min(
                    len(projected[(band, "artifact")]),
                    len(projected[(band, "clean")]),
                )
                indices = rng.integers(0, n_bank, size=len(clean_test))
                for source_kind in ["artifact", "clean"]:
                    noise = projected[(band, source_kind)][indices]
                    for snr in snrs:
                        injected = inject_at_snr(clean_test, noise, snr)
                        injection_views[(band, source_kind, snr)] = normalize(
                            injected, source_mean, source_std
                        )

            for model_id in model_ids:
                key = (seed, fold_id, model_id)
                if key in completed:
                    print(f"[frequency-aligned] skip {key}", flush=True)
                    continue
                checkpoint = run_dir / "checkpoints" / model_id / f"fold_{fold_id}.pt"
                override_run = checkpoint_overrides.get(seed)
                if override_run is not None:
                    override = (
                        override_run
                        / "checkpoints"
                        / model_id
                        / f"fold_{fold_id}.pt"
                    )
                    if override.exists():
                        checkpoint = override
                canonical_id, model, _ = _load_model(
                    model_id,
                    checkpoint,
                    n_channels=x_test.shape[1],
                    n_times=x_test.shape[2],
                    device=device,
                )
                val_logits = collect_logits(model, x_val, device, batch_size=args.batch_size)
                temperature = select_temperature(val_logits, y_val)
                p_base = model_probabilities(
                    model, x_test, device, temperature, args.batch_size
                )
                coordinate_row = {
                    "seed": seed,
                    "fold_id": fold_id,
                    "model_id": canonical_id,
                    "n_trials": int(len(x_test)),
                    "temperature": temperature,
                    "balanced_accuracy": balanced_accuracy_score(
                        y_test, p_base.argmax(axis=1)
                    ),
                    "parameter_count": sum(
                        parameter.numel() for parameter in model.parameters()
                    ),
                }
                p_erd = model_probabilities(
                    model, task_erd, device, temperature, args.batch_size
                )
                p_cov = model_probabilities(
                    model, task_cov, device, temperature, args.batch_size
                )
                erd_common, erd_probability, _ = response(p_base, p_erd)
                cov_common, cov_probability, _ = response(p_base, p_cov)
                coordinate_row["TD"] = float(
                    0.5 * (erd_common.mean() + cov_common.mean())
                )
                coordinate_row["TD_prob"] = float(
                    0.5 * (erd_probability.mean() + cov_probability.mean())
                )
                task_probabilities = 0.5 * (p_erd + p_cov)
                hand = np.isin(y_test, [0, 1])
                correct_hand = hand & (p_base.argmax(axis=1) == y_test)
                true_index = np.arange(len(y_test))
                true_class_drop = (
                    p_base[true_index, y_test]
                    - task_probabilities[true_index, y_test]
                )
                if int(correct_hand.sum()) >= 3:
                    lateralization_result = spearmanr(
                        natural_lateralization[correct_hand],
                        true_class_drop[correct_hand],
                    )
                    lateralization_rho = float(lateralization_result.statistic)
                else:
                    lateralization_rho = float("nan")
                coordinate_row["n_correct_hand"] = int(correct_hand.sum())
                coordinate_row["task_true_class_drop_correct_hand"] = float(
                    true_class_drop[correct_hand].mean()
                )
                coordinate_row[
                    "task_drop_positive_fraction_correct_hand"
                ] = float((true_class_drop[correct_hand] > 0).mean())
                coordinate_row["task_lateralization_drop_rho"] = lateralization_rho
                for band, target in [("low", low_test), ("muscle", muscle_test)]:
                    p_target = model_probabilities(
                        model, target, device, temperature, args.batch_size
                    )
                    target_common, target_probability, _ = response(p_base, p_target)
                    control_common = []
                    control_probability = []
                    for index in range(3):
                        p_control = model_probabilities(
                            model,
                            selected_views[band][:, index],
                            device,
                            temperature,
                            args.batch_size,
                        )
                        common, probability, _ = response(p_base, p_control)
                        control_common.append(common)
                        control_probability.append(probability)
                    matched_common = np.stack(control_common, axis=1).mean(axis=1)
                    matched_probability = np.stack(
                        control_probability, axis=1
                    ).mean(axis=1)
                    coordinate_row[f"AR_{band}"] = float(target_common.mean())
                    coordinate_row[f"matched_{band}"] = float(matched_common.mean())
                    coordinate_row[f"A_{band}"] = float(
                        np.abs(target_common - matched_common).mean()
                    )
                    coordinate_row[f"A_{band}_signed"] = float(
                        (target_common - matched_common).mean()
                    )
                    coordinate_row[f"AR_{band}_prob"] = float(
                        target_probability.mean()
                    )
                    coordinate_row[f"matched_{band}_prob"] = float(
                        matched_probability.mean()
                    )
                    coordinate_row[f"A_{band}_prob"] = float(
                        np.abs(target_probability - matched_probability).mean()
                    )
                    coordinate_row[f"A_{band}_prob_signed"] = float(
                        (target_probability - matched_probability).mean()
                    )
                coordinate_rows.append(coordinate_row)

                for (band, source_kind, snr), view in injection_views.items():
                    p_view = model_probabilities(
                        model, view, device, temperature, args.batch_size
                    )
                    _, probability_distance, flip = response(p_base, p_view)
                    injection_rows.append(
                        {
                            "seed": seed,
                            "fold_id": fold_id,
                            "model_id": canonical_id,
                            "band": band,
                            "source": source_kind,
                            "snr_db": snr,
                            "n_trials": int(len(x_test)),
                            "probability_distance": float(probability_distance.mean()),
                            "flip_rate": float(flip.mean()),
                        }
                    )
                completed.add(key)
                pd.DataFrame(coordinate_rows).to_csv(partial_coordinates, index=False)
                pd.DataFrame(injection_rows).to_csv(partial_injections, index=False)
                print(
                    f"[frequency-aligned] seed={seed} fold={fold_id} {canonical_id} "
                    f"ARlow={coordinate_row['AR_low']:.3f} "
                    f"ARmuscle={coordinate_row['AR_muscle']:.3f}",
                    flush=True,
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    coordinates = pd.DataFrame(coordinate_rows)
    injections = pd.DataFrame(injection_rows)
    summary = summarize(coordinates, injections, args.output_dir)
    matching = pd.DataFrame(matching_rows)
    matching.to_csv(
        args.output_dir / "frequency_aligned_matching_diagnostics.csv", index=False
    )
    summary["matching_diagnostics"] = {
        band: {
            column: float(part[column].mean())
            for column in [
                "all_composite_distance",
                "selected_composite_distance",
                "distance_reduction_fraction",
                "target_source_distance",
                "all_control_source_distance",
                "selected_control_source_distance",
            ]
        }
        for band, part in matching.groupby("band")
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    protocol = {
        "dataset": "BCIC2a",
        "checkpoint_runs": {
            str(seed): str(path) for seed, path in checkpoint_runs.items()
        },
        "checkpoint_overrides": {
            str(seed): str(path) for seed, path in checkpoint_overrides.items()
        },
        "bands": {"low": [0.5, 4.0], "muscle": [30.0, 40.0]},
        "counterfactual_removal_strength": 1.0,
        "artifact_sources": {"low": "EEGdenoiseNet EOG", "muscle": "EEGdenoiseNet EMG"},
        "controls": "EEGdenoiseNet clean EEG filtered to the same band, paired by source index, projected through the same spatial weights, and injected at the same trial-wise SNR",
        "snr_db": snrs,
        "models": model_ids,
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    return args.output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/frequency_aligned_artifact_validation",
    )
    parser.add_argument(
        "--eegdenoise-root", type=Path, default=ROOT / "external/EEGdenoiseNet"
    )
    parser.add_argument("--models", default="")
    parser.add_argument(
        "--checkpoint-runs",
        action="append",
        default=[],
        help="Optional SEED=RUN_DIR override; repeat once per seed.",
    )
    parser.add_argument(
        "--checkpoint-overrides",
        action="append",
        default=[],
        help="Optional SEED=RUN_DIR; models present there replace the base run.",
    )
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--snrs", default="6,0,-6")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    print(run(args))


if __name__ == "__main__":
    main()
