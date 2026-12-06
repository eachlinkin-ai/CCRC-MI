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
    covariance_task_counterfactual,
    fit_covariance_task_model,
    remove_artifact_muscle_band,
    remove_artifact_proxy,
    remove_task_erd_ers,
)
from external_artifact_injection_validation import load_wave_bank
from explanation_audit_baselines import matched_integrated_gradients_coordinates
from risk_features import probs_from_logits
from spatial_nulls import coordinates
from train_audit_sota_loso import (
    ARCHITECTURE_MODEL_BUILDERS,
    LOCAL_MOABB_ROOT,
    MODEL_BUILDERS,
    PREPROCESSING_PROFILES,
    TEMP_GRID,
    collect_logits,
    preprocess_epochs,
    select_temperature,
    set_seed,
    train_model,
)


MODEL_ID_TO_BUILDER = {model_id: builder for model_id, builder in MODEL_BUILDERS.values()}


def muscle_spatial_template() -> np.ndarray:
    values = {
        "FC3": 0.55,
        "C5": 1.00,
        "C3": 0.70,
        "CP3": 0.45,
        "FC4": 0.55,
        "C6": 1.00,
        "C4": 0.70,
        "CP4": 0.45,
    }
    weight = np.zeros(len(CH_NAMES), dtype=np.float32)
    for channel, value in values.items():
        weight[CH_NAMES.index(channel)] = value
    # Match the common-average-referenced signal space.
    weight -= weight.mean()
    weight /= max(float(np.linalg.norm(weight)), 1e-8)
    return weight


def class_spatial_templates() -> np.ndarray:
    channel_sets = [
        {"FC3": 0.65, "C5": 1.00, "C3": 0.70, "CP3": 0.75, "P1": 0.35},
        {"FC4": 0.65, "C6": 1.00, "C4": 0.70, "CP4": 0.75, "P2": 0.35},
        {"Fz": 1.00, "FC1": 0.65, "FC2": 0.65, "FCz": 0.80, "Cz": 0.30},
        {"CPz": 0.55, "P1": 0.75, "P2": 0.75, "POz": 1.00, "Cz": 0.25},
    ]
    templates = []
    for values in channel_sets:
        weight = np.zeros(len(CH_NAMES), dtype=np.float32)
        for channel, value in values.items():
            weight[CH_NAMES.index(channel)] = value
        weight -= weight.mean()
        weight /= max(float(np.linalg.norm(weight)), 1e-8)
        templates.append(weight)
    return np.stack(templates)


def continuous_spatial_templates() -> np.ndarray:
    """Smooth class templates that are not members of the control permutation bank."""
    xyz = coordinates()
    distance = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    smoother = np.exp(-(distance**2) / (2.0 * 0.065**2))
    smoother /= np.maximum(smoother.sum(axis=1, keepdims=True), 1e-8)
    rng = np.random.default_rng(20270714)
    templates = []
    for _ in range(4):
        weight = smoother @ rng.normal(size=len(CH_NAMES))
        weight -= weight.mean()
        weight /= max(float(np.linalg.norm(weight)), 1e-8)
        templates.append(weight.astype(np.float32))
    return np.stack(templates)


def temporal_burst_envelopes(n_times: int) -> np.ndarray:
    time = np.linspace(0.0, 1.0, n_times, endpoint=False)
    centers = (0.20, 0.40, 0.60, 0.80)
    width = 0.075
    envelopes = [np.exp(-0.5 * ((time - center) / width) ** 2) for center in centers]
    return np.stack(envelopes).astype(np.float32)


def identity_assignment_draws(
    labels: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    labels = labels.astype(int)
    alternatives = rng.integers(0, 3, size=len(labels))
    wrong = alternatives + (alternatives >= labels)
    return rng.random(len(labels)), wrong.astype(int)


def assigned_identities(
    labels: np.ndarray,
    probability: float,
    uniform_draw: np.ndarray,
    wrong_identity: np.ndarray,
) -> np.ndarray:
    return np.where(
        uniform_draw < float(probability), labels.astype(int), wrong_identity
    ).astype(int)


def inject_spectral_shortcut(
    x: np.ndarray,
    wave_banks: np.ndarray,
    wave_index: np.ndarray,
    identity_index: np.ndarray,
    spatial_template: np.ndarray,
    snr_db: float,
) -> np.ndarray:
    waves = wave_banks[identity_index, wave_index]
    noise = waves[:, None, :] * spatial_template[None, :, None]
    noise -= noise.mean(axis=1, keepdims=True)
    noise_rms = np.sqrt(np.mean(noise**2, axis=(1, 2), keepdims=True))
    signal_rms = np.sqrt(np.mean(x**2, axis=(1, 2), keepdims=True))
    scale = signal_rms / (
        np.power(10.0, float(snr_db) / 20.0) * np.maximum(noise_rms, 1e-8)
    )
    return (x + scale * noise).astype(np.float32, copy=False)


def inject_spatial_shortcut(
    x: np.ndarray,
    waves: np.ndarray,
    wave_index: np.ndarray,
    identity_index: np.ndarray,
    spatial_templates: np.ndarray,
    snr_db: float,
) -> np.ndarray:
    noise = (
        waves[wave_index, None, :]
        * spatial_templates[identity_index, :, None]
    )
    noise -= noise.mean(axis=1, keepdims=True)
    noise_rms = np.sqrt(np.mean(noise**2, axis=(1, 2), keepdims=True))
    signal_rms = np.sqrt(np.mean(x**2, axis=(1, 2), keepdims=True))
    scale = signal_rms / (
        np.power(10.0, float(snr_db) / 20.0) * np.maximum(noise_rms, 1e-8)
    )
    return (x + scale * noise).astype(np.float32, copy=False)


def inject_temporal_burst_shortcut(
    x: np.ndarray,
    waves: np.ndarray,
    wave_index: np.ndarray,
    identity_index: np.ndarray,
    envelopes: np.ndarray,
    spatial_template: np.ndarray,
    snr_db: float,
) -> np.ndarray:
    class_envelope = envelopes[identity_index]
    noise = (
        waves[wave_index, None, :]
        * class_envelope[:, None, :]
        * spatial_template[None, :, None]
    )
    noise -= noise.mean(axis=1, keepdims=True)
    noise_rms = np.sqrt(np.mean(noise**2, axis=(1, 2), keepdims=True))
    signal_rms = np.sqrt(np.mean(x**2, axis=(1, 2), keepdims=True))
    scale = signal_rms / (
        np.power(10.0, float(snr_db) / 20.0) * np.maximum(noise_rms, 1e-8)
    )
    return (x + scale * noise).astype(np.float32, copy=False)


def normalize_with_source_stats(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32, copy=False)


def common_response(p_base: np.ndarray, p_view: np.ndarray) -> np.ndarray:
    distance = 0.5 * np.abs(p_base - p_view).sum(axis=1)
    flip = p_base.argmax(axis=1) != p_view.argmax(axis=1)
    return 0.5 * (distance + flip.astype(float))


def probability_distance_response(
    p_base: np.ndarray, p_view: np.ndarray
) -> np.ndarray:
    return 0.5 * np.abs(p_base - p_view).sum(axis=1)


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


def select_conditional_controls(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    sfreq: float,
    operator=remove_artifact_proxy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    laplacian = graph_laplacian()
    source = np.concatenate([x_train, x_val])
    if len(source) > 1536:
        source = source[np.linspace(0, len(source) - 1, 1536, dtype=int)]
    source_reference = fit_source_reference(complete_view_features(source, sfreq))

    val_target = operator(x_val, sfreq)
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

    target = operator(x_test, sfreq)
    controls = control_views(x_test, target)
    context = base_view_context(x_test, sfreq, laplacian)
    target_metrics = scalar_view_metrics(
        x_test, target, sfreq, laplacian, source_reference, context
    )
    control_metrics = np.stack(
        [
            scalar_view_metrics(
                x_test,
                controls[:, index],
                sfreq,
                laplacian,
                source_reference,
                context,
            )
            for index in range(7)
        ],
        axis=1,
    )
    standardized = (control_metrics - target_metrics[:, None, :]) / scale[None, None, :]
    distance = np.sqrt(np.mean(standardized**2, axis=2))
    selected = np.argsort(distance, axis=1)[:, :3]
    return target, controls, selected


def slope_by_block(frame: pd.DataFrame, value: str) -> pd.DataFrame:
    rows = []
    for keys, part in frame.groupby(["model_id", "seed", "fold_id"]):
        part = part.sort_values("shortcut_probability")
        if part.shortcut_probability.nunique() < 2:
            slope = float("nan")
            rho = float("nan")
        else:
            slope = float(np.polyfit(part.shortcut_probability, part[value], 1)[0])
            rho = float(spearmanr(part.shortcut_probability, part[value]).statistic)
        rows.append(
            {
                "model_id": keys[0],
                "seed": keys[1],
                "fold_id": keys[2],
                "metric": value,
                "slope": slope,
                "rho": rho,
            }
        )
    return pd.DataFrame(rows)


def summarize(
    rows: pd.DataFrame,
    output_dir: Path,
    *,
    primary_artifact_metric: str = "AR_muscle_prob",
    compute_direct_prediction: bool = True,
) -> dict:
    metrics = [
        "shortcut_ba_gap",
        "TD",
        "TD_prob",
        "AR",
        "matched_control_response",
        "A",
        "AR_prob",
        "matched_control_response_prob",
        "A_prob",
        "AR_muscle",
        "matched_muscle_control_response",
        "A_muscle",
        "AR_muscle_prob",
        "matched_muscle_control_response_prob",
        "A_muscle_prob",
    ]
    slopes = pd.concat([slope_by_block(rows, metric) for metric in metrics], ignore_index=True)
    fold_slopes = (
        slopes.groupby(["model_id", "fold_id", "metric"], as_index=False)
        .agg(slope=("slope", "mean"), seed_sd=("slope", "std"))
    )
    tests = []
    expected = {
        "shortcut_ba_gap": "greater",
        "TD": "less",
        "TD_prob": "less",
        "AR": "greater",
        "matched_control_response": "greater",
        "A": "greater",
        "AR_prob": "greater",
        "matched_control_response_prob": "greater",
        "A_prob": "greater",
        "AR_muscle": "greater",
        "matched_muscle_control_response": "greater",
        "A_muscle": "greater",
        "AR_muscle_prob": "greater",
        "matched_muscle_control_response_prob": "greater",
        "A_muscle_prob": "greater",
    }
    for metric, alternative in expected.items():
        raw_values = slopes.loc[slopes.metric.eq(metric), "slope"].to_numpy(float)
        metric_model_fold = fold_slopes.loc[
            fold_slopes.metric.eq(metric), ["model_id", "fold_id", "slope"]
        ]
        values = metric_model_fold.groupby("fold_id").slope.mean().to_numpy(float)
        architecture_values = (
            metric_model_fold.groupby("model_id").slope.mean().to_numpy(float)
        )
        result = wilcoxon(values, alternative=alternative, zero_method="wilcox")
        tests.append(
            {
                "metric": metric,
                "n_folds": int(len(values)),
                "n_architectures": int(len(architecture_values)),
                "n_model_fold_blocks": int(len(metric_model_fold)),
                "n_seed_fold_blocks": int(len(raw_values)),
                "median_slope": float(np.median(values)),
                "positive_fold_fraction": float(np.mean(values > 0)),
                "positive_architecture_fraction": float(
                    np.mean(architecture_values > 0)
                ),
                "positive_model_fold_fraction": float(
                    np.mean(metric_model_fold.slope.to_numpy(float) > 0)
                ),
                "positive_seed_fold_fraction": float(np.mean(raw_values > 0)),
                "wilcoxon_alternative": alternative,
                "wilcoxon_p": float(result.pvalue),
            }
        )

    primary_metrics = ["shortcut_ba_gap", "TD_prob", primary_artifact_metric]
    primary_indices = [
        index for index, row in enumerate(tests) if row["metric"] in primary_metrics
    ]
    ordered = sorted(primary_indices, key=lambda index: tests[index]["wilcoxon_p"])
    running = 0.0
    for rank, index in enumerate(ordered):
        adjusted = min(
            1.0,
            tests[index]["wilcoxon_p"] * (len(ordered) - rank),
        )
        running = max(running, adjusted)
        tests[index]["holm_p_primary_family"] = running

    centered = rows.copy()
    coordinate_columns = [
        "TD",
        "TD_prob",
        "AR",
        "matched_control_response",
        "A",
        "AR_prob",
        "matched_control_response_prob",
        "A_prob",
        "AR_muscle",
        "matched_muscle_control_response",
        "A_muscle",
        "AR_muscle_prob",
        "matched_muscle_control_response_prob",
        "A_muscle_prob",
    ]
    for column in ["shortcut_ba_gap", *coordinate_columns]:
        centered[column] = centered[column] - centered.groupby(
            ["model_id", "seed", "fold_id"]
        )[column].transform("mean")
    associations = []
    for coordinate in coordinate_columns:
        result = spearmanr(centered[coordinate], centered.shortcut_ba_gap)
        associations.append(
            {
                "coordinate": coordinate,
                "outcome": "within-block shortcut_ba_gap",
                "rho": float(result.statistic),
                "p_value": float(result.pvalue),
                "n": int(len(centered)),
            }
        )

    # Direct pre-shift audit -> post-shift failure analysis. Averaging seeds
    # within each architecture-fold block avoids treating paired seeds as
    # independent observations. Centering within block isolates the controlled
    # shortcut change from architecture and held-out-subject baselines.
    model_fold = (
        rows.groupby(
            ["model_id", "fold_id", "shortcut_probability"], as_index=False
        )
        .agg(
            shortcut_ba_gap=("shortcut_ba_gap", "mean"),
            TD=("TD", "mean"),
            TD_prob=("TD_prob", "mean"),
            AR=("AR", "mean"),
            matched_control_response=("matched_control_response", "mean"),
            A=("A", "mean"),
            AR_prob=("AR_prob", "mean"),
            matched_control_response_prob=(
                "matched_control_response_prob", "mean"
            ),
            A_prob=("A_prob", "mean"),
            AR_muscle=("AR_muscle", "mean"),
            matched_muscle_control_response=(
                "matched_muscle_control_response", "mean"
            ),
            A_muscle=("A_muscle", "mean"),
            AR_muscle_prob=("AR_muscle_prob", "mean"),
            matched_muscle_control_response_prob=(
                "matched_muscle_control_response_prob", "mean"
            ),
            A_muscle_prob=("A_muscle_prob", "mean"),
        )
    )
    centered_fold = model_fold.copy()
    for column in ["shortcut_ba_gap", *coordinate_columns]:
        centered_fold[column] -= centered_fold.groupby(
            ["model_id", "fold_id"]
        )[column].transform("mean")

    direct_rows = []
    if compute_direct_prediction:
        rng = np.random.default_rng(20260714)
        architecture_keys = sorted(centered_fold.model_id.unique())
        fold_keys = sorted(centered_fold.fold_id.unique())
        block_keys = list(
            centered_fold[["model_id", "fold_id"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        direct_coordinates = [
            "TD_prob",
            "AR_muscle_prob",
            "matched_muscle_control_response_prob",
            "A_muscle_prob",
        ]
        levels = sorted(centered_fold.shortcut_probability.unique())
        complete_index = pd.MultiIndex.from_product(
            [architecture_keys, fold_keys], names=["model_id", "fold_id"]
        )
        outcome_cube = (
            centered_fold.pivot(
                index=["model_id", "fold_id"],
                columns="shortcut_probability",
                values="shortcut_ba_gap",
            )
            .reindex(index=complete_index, columns=levels)
            .to_numpy(float)
            .reshape(len(architecture_keys), len(fold_keys), len(levels))
        )
        if not np.isfinite(outcome_cube).all():
            raise ValueError("Incomplete architecture-fold-level outcome cube")
        for coordinate in direct_coordinates:
            if len(levels) < 2:
                continue
            observed = float(
                spearmanr(
                    centered_fold[coordinate], centered_fold.shortcut_ba_gap
                ).statistic
            )
            coordinate_cube = (
                centered_fold.pivot(
                    index=["model_id", "fold_id"],
                    columns="shortcut_probability",
                    values=coordinate,
                )
                .reindex(index=complete_index, columns=levels)
                .to_numpy(float)
                .reshape(len(architecture_keys), len(fold_keys), len(levels))
            )
            if not np.isfinite(coordinate_cube).all():
                raise ValueError(
                    f"Incomplete architecture-fold-level cube for {coordinate}"
                )
            bootstrap_values = []
            for _ in range(5000):
                architecture_index = rng.integers(
                    0, len(architecture_keys), len(architecture_keys)
                )
                fold_index = rng.integers(0, len(fold_keys), len(fold_keys))
                sampled_coordinate = coordinate_cube[
                    architecture_index[:, None], fold_index[None, :], :
                ].ravel()
                sampled_outcome = outcome_cube[
                    architecture_index[:, None], fold_index[None, :], :
                ].ravel()
                value = spearmanr(sampled_coordinate, sampled_outcome).statistic
                if np.isfinite(value):
                    bootstrap_values.append(float(value))

            permutation_values = []
            for _ in range(5000):
                permuted = np.empty_like(outcome_cube)
                for architecture_index in range(len(architecture_keys)):
                    for fold_index in range(len(fold_keys)):
                        permuted[architecture_index, fold_index] = rng.permutation(
                            outcome_cube[architecture_index, fold_index]
                        )
                permutation_values.append(
                    float(
                        spearmanr(coordinate_cube.ravel(), permuted.ravel()).statistic
                    )
                )
            if observed >= 0:
                p_value = (
                    1 + sum(value >= observed for value in permutation_values)
                ) / (1 + len(permutation_values))
            else:
                p_value = (
                    1 + sum(value <= observed for value in permutation_values)
                ) / (1 + len(permutation_values))
            low, high = np.quantile(bootstrap_values, [0.025, 0.975])
            loo = {}
            for omitted in sorted(centered_fold.model_id.unique()):
                part = centered_fold[~centered_fold.model_id.eq(omitted)]
                loo[omitted] = float(
                    spearmanr(part[coordinate], part.shortcut_ba_gap).statistic
                )
            direct_rows.append(
                {
                    "coordinate": coordinate,
                    "outcome": "future cyclic-shift BA loss",
                    "n_architectures": int(centered_fold.model_id.nunique()),
                    "n_model_fold_blocks": int(len(block_keys)),
                    "n_centered_levels": int(len(centered_fold)),
                    "rho": observed,
                    "cluster_bootstrap_ci_low": float(low),
                    "cluster_bootstrap_ci_high": float(high),
                    "within_block_permutation_p": float(p_value),
                    "leave_one_architecture_rho_min": (
                        float(min(loo.values())) if loo else np.nan
                    ),
                    "leave_one_architecture_rho_max": (
                        float(max(loo.values())) if loo else np.nan
                    ),
                }
            )

    level = rows.groupby(["model_id", "shortcut_probability"], as_index=False).agg(
        n_runs=("fold_id", "size"),
        consistent_ba=("consistent_ba", "mean"),
        shifted_ba=("shifted_ba", "mean"),
        shortcut_ba_gap=("shortcut_ba_gap", "mean"),
        TD=("TD", "mean"),
        TD_prob=("TD_prob", "mean"),
        AR=("AR", "mean"),
        matched_control_response=("matched_control_response", "mean"),
        A=("A", "mean"),
        AR_prob=("AR_prob", "mean"),
        matched_control_response_prob=(
            "matched_control_response_prob", "mean"
        ),
        A_prob=("A_prob", "mean"),
        AR_muscle=("AR_muscle", "mean"),
        matched_muscle_control_response=(
            "matched_muscle_control_response", "mean"
        ),
        A_muscle=("A_muscle", "mean"),
        AR_muscle_prob=("AR_muscle_prob", "mean"),
        matched_muscle_control_response_prob=(
            "matched_muscle_control_response_prob", "mean"
        ),
        A_muscle_prob=("A_muscle_prob", "mean"),
    )
    rows.to_csv(output_dir / "controlled_shortcut_runs.csv", index=False)
    level.to_csv(output_dir / "controlled_shortcut_levels.csv", index=False)
    slopes.to_csv(output_dir / "controlled_shortcut_block_slopes.csv", index=False)
    fold_slopes.to_csv(
        output_dir / "controlled_shortcut_fold_slopes.csv", index=False
    )
    pd.DataFrame(tests).to_csv(output_dir / "controlled_shortcut_slope_tests.csv", index=False)
    pd.DataFrame(associations).to_csv(
        output_dir / "controlled_shortcut_within_block_associations.csv", index=False
    )
    pd.DataFrame(direct_rows).to_csv(
        output_dir / "controlled_shortcut_direct_prediction.csv", index=False
    )
    summary = {
        "design": "same-architecture LOSO models; only label-consistent EMG shortcut probability varies",
        "n_runs": int(len(rows)),
        "n_blocks": int(rows.groupby(["model_id", "seed", "fold_id"]).ngroups),
        "levels": sorted(rows.shortcut_probability.unique().tolist()),
        "slope_tests": tests,
        "within_block_associations": associations,
        "direct_prediction": direct_rows,
        "direct_prediction_bootstrap": "crossed architecture-by-held-out-subject bootstrap",
        "primary_artifact_metric": primary_artifact_metric,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run(args: argparse.Namespace) -> Path:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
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
    frequency_bands = [(30.0, 32.5), (32.5, 35.0), (35.0, 37.5), (37.5, 40.0)]
    if args.shortcut_encoding == "spectral":
        banks = [
            load_wave_bank(
                args.eegdenoise_root / "data",
                "EMG_all_epochs.npy",
                x_all.shape[-1],
                sfreq,
                band,
            )
            for band in frequency_bands
        ]
        n_waves = min(len(bank) for bank in banks)
        wave_banks = np.stack([bank[:n_waves] for bank in banks])
        spatial_template = muscle_spatial_template()

        def inject(x, wave_index, identity_index):
            return inject_spectral_shortcut(
                x,
                wave_banks,
                wave_index,
                identity_index,
                spatial_template,
                args.snr_db,
            )

        encoding_detail = (
            "class identity is spectral; all classes share one CAR-compatible "
            "bilateral temporal-muscle projection"
        )
        encoding_bands = frequency_bands
    elif args.shortcut_encoding == "spatial":
        waves = load_wave_bank(
            args.eegdenoise_root / "data",
            "EMG_all_epochs.npy",
            x_all.shape[-1],
            sfreq,
            (30.0, 40.0),
        )
        n_waves = len(waves)
        spatial_templates = class_spatial_templates()

        def inject(x, wave_index, identity_index):
            return inject_spatial_shortcut(
                x,
                waves,
                wave_index,
                identity_index,
                spatial_templates,
                args.snr_db,
            )
        encoding_detail = "class identity uses four CAR-compatible spatial templates"
        encoding_bands = [[30.0, 40.0]]
    elif args.shortcut_encoding == "temporal_burst":
        waves = load_wave_bank(
            args.eegdenoise_root / "data",
            "EMG_all_epochs.npy",
            x_all.shape[-1],
            sfreq,
            (20.0, 45.0),
        )
        n_waves = len(waves)
        envelopes = temporal_burst_envelopes(x_all.shape[-1])
        spatial_template = muscle_spatial_template()

        def inject(x, wave_index, identity_index):
            return inject_temporal_burst_shortcut(
                x,
                waves,
                wave_index,
                identity_index,
                envelopes,
                spatial_template,
                args.snr_db,
            )
        encoding_detail = (
            "class identity is a short EMG-burst onset; carriers drift over 20--45 Hz "
            "and share one spatial projection"
        )
        encoding_bands = [[20.0, 45.0]]
    else:
        waves = load_wave_bank(
            args.eegdenoise_root / "data",
            "EMG_all_epochs.npy",
            x_all.shape[-1],
            sfreq,
            (20.0, 45.0),
        )
        n_waves = len(waves)
        spatial_templates = continuous_spatial_templates()

        def inject(x, wave_index, identity_index):
            return inject_spatial_shortcut(
                x,
                waves,
                wave_index,
                identity_index,
                spatial_templates,
                args.snr_db,
            )
        encoding_detail = (
            "class identity uses four continuous smooth projections outside the seven "
            "discrete residual placements; carriers span 20--45 Hz"
        )
        encoding_bands = [[20.0, 45.0]]
    levels = [float(value) for value in args.levels.split(",")]
    seeds = [int(value) for value in args.seeds.split(",")]
    folds = [int(value) for value in args.folds.split(",")]
    model_keys = [value.strip().lower() for value in args.models.split(",") if value.strip()]
    active_builders = (
        ARCHITECTURE_MODEL_BUILDERS if args.architecture_builders else MODEL_BUILDERS
    )
    partial_path = output_dir / "controlled_shortcut_runs.partial.csv"
    if args.resume and partial_path.exists():
        rows = pd.read_csv(partial_path).to_dict(orient="records")
    else:
        rows = []
    completed = {
        (str(row["model_id"]), int(row["seed"]), int(row["fold_id"]), float(row["shortcut_probability"]))
        for row in rows
    }

    for model_key in model_keys:
        model_id, builder = active_builders[model_key]
        for seed in seeds:
            for fold_id in folds:
                block_keys = {
                    (model_id, seed, fold_id, probability)
                    for probability in levels
                }
                if block_keys.issubset(completed):
                    print(
                        f"[shortcut] skip completed block {model_id} "
                        f"seed={seed} fold={fold_id}",
                        flush=True,
                    )
                    continue
                split = loso_split_subjects(fold_id)
                train_mask = np.isin(bundle.subject, split["train_subjects"])
                val_mask = bundle.subject == split["val_subject"]
                test_mask = bundle.subject == split["test_subject"]
                clean_train, y_train = x_all[train_mask], bundle.y[train_mask]
                clean_val, y_val = x_all[val_mask], bundle.y[val_mask]
                clean_test, y_test = x_all[test_mask], bundle.y[test_mask]

                # Fix the source-only transform within each paired block so the
                # shortcut probability is the only preprocessing change.
                source_mean = clean_train.mean(axis=(0, 2), keepdims=True)
                source_std = np.maximum(
                    clean_train.std(axis=(0, 2), keepdims=True), 1e-6
                )
                clean_train_z = normalize_with_source_stats(
                    clean_train, source_mean, source_std
                )
                clean_val_z = normalize_with_source_stats(
                    clean_val, source_mean, source_std
                )

                rng_base = np.random.default_rng(seed * 100 + fold_id)
                wave_indices = {
                    "train": rng_base.integers(0, n_waves, size=len(clean_train)),
                    "val": rng_base.integers(0, n_waves, size=len(clean_val)),
                    "test": rng_base.integers(0, n_waves, size=len(clean_test)),
                }
                assignment_rng = np.random.default_rng(seed * 100000 + fold_id)
                train_assignment = identity_assignment_draws(
                    y_train, assignment_rng
                )
                val_assignment = identity_assignment_draws(y_val, assignment_rng)
                test_consistent = inject(
                    clean_test, wave_indices["test"], y_test
                )
                test_shifted = inject(
                    clean_test, wave_indices["test"], (y_test + 1) % 4
                )
                val_consistent = inject(
                    clean_val, wave_indices["val"], y_val
                )

                x_test = normalize_with_source_stats(
                    test_consistent, source_mean, source_std
                )
                x_shifted = normalize_with_source_stats(
                    test_shifted, source_mean, source_std
                )
                x_clean = normalize_with_source_stats(
                    clean_test, source_mean, source_std
                )
                val_consistent_z = normalize_with_source_stats(
                    val_consistent, source_mean, source_std
                )

                # These views are fixed across shortcut probabilities. Fitting
                # them once strengthens the paired causal comparison and avoids
                # repeating the expensive geometry-matching pass.
                cov_model = fit_covariance_task_model(
                    np.concatenate([clean_train_z, clean_val_z]),
                    np.concatenate([y_train, y_val]),
                    sfreq,
                )
                task_erd = remove_task_erd_ers(x_test, sfreq)
                task_cov = covariance_task_counterfactual(x_test, sfreq, cov_model)
                selection_path = output_dir / (
                    f"geometry_selection_{args.shortcut_encoding}_fullremoval_"
                    f"seed_{seed}_fold_{fold_id}.npz"
                )
                artifact_target = remove_artifact_proxy(x_test, sfreq)
                controls = control_views(x_test, artifact_target)
                muscle_target = remove_artifact_muscle_band(x_test, sfreq)
                muscle_controls = control_views(x_test, muscle_target)
                if selection_path.exists():
                    cached = np.load(selection_path)
                    selected = cached["selected"]
                    muscle_selected = cached["muscle_selected"]
                else:
                    artifact_target, controls, selected = (
                        select_conditional_controls(
                            clean_train_z, val_consistent_z, x_test, sfreq
                        )
                    )
                    muscle_target, muscle_controls, muscle_selected = (
                        select_conditional_controls(
                            clean_train_z,
                            val_consistent_z,
                            x_test,
                            sfreq,
                            operator=remove_artifact_muscle_band,
                        )
                    )
                    np.savez_compressed(
                        selection_path,
                        selected=selected,
                        muscle_selected=muscle_selected,
                    )
                random_rng = np.random.default_rng(seed * 100000 + fold_id + 731)
                random_muscle_selected = np.stack(
                    [random_rng.choice(7, size=3, replace=False) for _ in range(len(x_test))]
                )

                for level_index, probability in enumerate(levels):
                    key = (model_id, seed, fold_id, probability)
                    if key in completed:
                        print(
                            f"[shortcut] skip completed {model_id} seed={seed} "
                            f"fold={fold_id} q={probability:.2f}",
                            flush=True,
                        )
                        continue
                    train_identity = assigned_identities(
                        y_train, probability, *train_assignment
                    )
                    val_identity = assigned_identities(
                        y_val, probability, *val_assignment
                    )
                    train_aug = inject(
                        clean_train, wave_indices["train"], train_identity
                    )
                    val_aug = inject(
                        clean_val, wave_indices["val"], val_identity
                    )
                    x_train = normalize_with_source_stats(
                        train_aug, source_mean, source_std
                    )
                    x_val = normalize_with_source_stats(
                        val_aug, source_mean, source_std
                    )

                    # Hold initialization and batch order fixed within each
                    # seed--fold block; shortcut probability is the only change.
                    set_seed(seed + 10000 * fold_id)
                    model = builder(
                        n_channels=x_train.shape[1], n_classes=4, n_times=x_train.shape[2]
                    )
                    print(
                        f"[shortcut] train {model_id} seed={seed} fold={fold_id} "
                        f"q={probability:.2f}",
                        flush=True,
                    )
                    model, train_info = train_model(
                        model,
                        x_train,
                        y_train,
                        x_val,
                        y_val,
                        device=device,
                        max_epochs=args.epochs,
                        patience=args.patience,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        optimizer_name="adam",
                        gradient_clip_val=3.0,
                        num_workers=0,
                        prefetch_factor=2,
                        scheduler_name="linear_warmup_cosine",
                        warmup_epochs=min(5, args.epochs // 4),
                        t_max=args.epochs,
                        eta_min=1e-6,
                    )

                    checkpoint_path = None
                    if args.save_checkpoints:
                        checkpoint_path = (
                            output_dir
                            / "checkpoints"
                            / args.shortcut_encoding
                            / model_id
                            / f"seed_{seed}_fold_{fold_id}_q_{probability:.2f}.pt"
                        )
                        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "model_id": model_id,
                                "model_key": model_key,
                                "builder": builder.__name__,
                                "architecture_specific_builders": bool(
                                    args.architecture_builders
                                ),
                                "seed": seed,
                                "fold_id": fold_id,
                                "shortcut_probability": probability,
                                "shortcut_encoding": args.shortcut_encoding,
                                "snr_db": float(args.snr_db),
                                "state_dict": model.state_dict(),
                                "train_info": train_info,
                                "split": split,
                                "source_mean": source_mean,
                                "source_std": source_std,
                                "wave_indices": wave_indices,
                                "train_assignment_uniform": train_assignment[0],
                                "train_assignment_wrong": train_assignment[1],
                                "val_assignment_uniform": val_assignment[0],
                                "val_assignment_wrong": val_assignment[1],
                                "temperature_validation_input": "label-consistent validation shortcut",
                                "preprocessing": profile,
                            },
                            checkpoint_path,
                        )

                    val_logits = collect_logits(model, val_consistent_z, device, batch_size=args.batch_size)
                    temperature = select_temperature(val_logits, y_val)
                    p_base = model_probabilities(
                        model, x_test, device, temperature, args.batch_size
                    )
                    p_shifted = model_probabilities(
                        model, x_shifted, device, temperature, args.batch_size
                    )
                    p_clean = model_probabilities(
                        model, x_clean, device, temperature, args.batch_size
                    )
                    base_entropy = float(
                        (-(p_base * np.log(np.maximum(p_base, 1e-12))).sum(axis=1)).mean()
                    )
                    base_max_probability = float(p_base.max(axis=1).mean())
                    consistent_ba = balanced_accuracy_score(y_test, p_base.argmax(axis=1))
                    shifted_ba = balanced_accuracy_score(y_test, p_shifted.argmax(axis=1))
                    clean_ba = balanced_accuracy_score(y_test, p_clean.argmax(axis=1))

                    p_erd = model_probabilities(
                        model, task_erd, device, temperature, args.batch_size
                    )
                    p_cov = model_probabilities(
                        model, task_cov, device, temperature, args.batch_size
                    )
                    td = 0.5 * (
                        common_response(p_base, p_erd) + common_response(p_base, p_cov)
                    )
                    td_prob = 0.5 * (
                        probability_distance_response(p_base, p_erd)
                        + probability_distance_response(p_base, p_cov)
                    )

                    p_artifact = model_probabilities(
                        model, artifact_target, device, temperature, args.batch_size
                    )
                    ar = common_response(p_base, p_artifact)
                    ar_prob = probability_distance_response(p_base, p_artifact)
                    control_responses = []
                    control_probability_responses = []
                    for control_index in range(7):
                        p_control = model_probabilities(
                            model,
                            controls[:, control_index],
                            device,
                            temperature,
                            args.batch_size,
                        )
                        control_responses.append(common_response(p_base, p_control))
                        control_probability_responses.append(
                            probability_distance_response(p_base, p_control)
                        )
                    control_responses = np.stack(control_responses, axis=1)
                    control_probability_responses = np.stack(
                        control_probability_responses, axis=1
                    )
                    matched = np.take_along_axis(control_responses, selected, axis=1).mean(axis=1)
                    matched_prob = np.take_along_axis(
                        control_probability_responses, selected, axis=1
                    ).mean(axis=1)

                    p_muscle = model_probabilities(
                        model, muscle_target, device, temperature, args.batch_size
                    )
                    ar_muscle = common_response(p_base, p_muscle)
                    ar_muscle_prob = probability_distance_response(
                        p_base, p_muscle
                    )
                    muscle_control_responses = []
                    muscle_control_probability_responses = []
                    for control_index in range(7):
                        p_control = model_probabilities(
                            model,
                            muscle_controls[:, control_index],
                            device,
                            temperature,
                            args.batch_size,
                        )
                        muscle_control_responses.append(
                            common_response(p_base, p_control)
                        )
                        muscle_control_probability_responses.append(
                            probability_distance_response(p_base, p_control)
                        )
                    muscle_control_responses = np.stack(
                        muscle_control_responses, axis=1
                    )
                    muscle_control_probability_responses = np.stack(
                        muscle_control_probability_responses, axis=1
                    )
                    matched_muscle = np.take_along_axis(
                        muscle_control_responses, muscle_selected, axis=1
                    ).mean(axis=1)
                    matched_muscle_prob = np.take_along_axis(
                        muscle_control_probability_responses,
                        muscle_selected,
                        axis=1,
                    ).mean(axis=1)
                    nearest_muscle_prob = np.take_along_axis(
                        muscle_control_probability_responses,
                        muscle_selected[:, :1],
                        axis=1,
                    ).mean(axis=1)
                    random_muscle_prob = np.take_along_axis(
                        muscle_control_probability_responses,
                        random_muscle_selected,
                        axis=1,
                    ).mean(axis=1)
                    all_muscle_prob = muscle_control_probability_responses.mean(axis=1)
                    muscle_max_probability_change = np.abs(
                        p_base.max(axis=1) - p_muscle.max(axis=1)
                    )

                    ig_coordinates = {}
                    if args.compute_ig:
                        matched_muscle_views = np.take_along_axis(
                            muscle_controls,
                            muscle_selected[:, :, None, None],
                            axis=1,
                        )
                        ig_coordinates = matched_integrated_gradients_coordinates(
                            model,
                            x_test,
                            muscle_target,
                            matched_muscle_views,
                            p_base.argmax(axis=1),
                            device=device,
                            steps=args.ig_steps,
                            batch_size=args.ig_batch_size,
                        )

                    row = {
                        "model_id": model_id,
                        "seed": seed,
                        "fold_id": fold_id,
                        "shortcut_probability": probability,
                        "snr_db": args.snr_db,
                        "n_test": len(y_test),
                        "consistent_ba": consistent_ba,
                        "shifted_ba": shifted_ba,
                        "clean_ba": clean_ba,
                        "base_entropy": base_entropy,
                        "base_max_probability": base_max_probability,
                        "shortcut_ba_gap": consistent_ba - shifted_ba,
                        "output_shift_response": float(common_response(p_base, p_shifted).mean()),
                        "output_shift_response_prob": float(
                            probability_distance_response(p_base, p_shifted).mean()
                        ),
                        "TD": float(td.mean()),
                        "TD_prob": float(td_prob.mean()),
                        "AR": float(ar.mean()),
                        "matched_control_response": float(matched.mean()),
                        "A": float(np.abs(ar - matched).mean()),
                        "A_signed": float((ar - matched).mean()),
                        "AR_prob": float(ar_prob.mean()),
                        "matched_control_response_prob": float(
                            matched_prob.mean()
                        ),
                        "A_prob": float(np.abs(ar_prob - matched_prob).mean()),
                        "A_prob_signed": float((ar_prob - matched_prob).mean()),
                        "AR_muscle": float(ar_muscle.mean()),
                        "matched_muscle_control_response": float(
                            matched_muscle.mean()
                        ),
                        "A_muscle": float(
                            np.abs(ar_muscle - matched_muscle).mean()
                        ),
                        "A_muscle_signed": float(
                            (ar_muscle - matched_muscle).mean()
                        ),
                        "AR_muscle_prob": float(ar_muscle_prob.mean()),
                        "matched_muscle_control_response_prob": float(
                            matched_muscle_prob.mean()
                        ),
                        "A_muscle_prob": float(
                            np.abs(ar_muscle_prob - matched_muscle_prob).mean()
                        ),
                        "A_muscle_prob_signed": float(
                            (ar_muscle_prob - matched_muscle_prob).mean()
                        ),
                        "muscle_max_probability_change": float(
                            muscle_max_probability_change.mean()
                        ),
                        "nearest_muscle_control_response_prob": float(
                            nearest_muscle_prob.mean()
                        ),
                        "random_muscle_control_response_prob": float(
                            random_muscle_prob.mean()
                        ),
                        "all_muscle_control_response_prob": float(
                            all_muscle_prob.mean()
                        ),
                        "A_muscle_nearest_prob": float(
                            np.abs(ar_muscle_prob - nearest_muscle_prob).mean()
                        ),
                        "A_muscle_nearest_prob_signed": float(
                            (ar_muscle_prob - nearest_muscle_prob).mean()
                        ),
                        "A_muscle_random_prob": float(
                            np.abs(ar_muscle_prob - random_muscle_prob).mean()
                        ),
                        "A_muscle_random_prob_signed": float(
                            (ar_muscle_prob - random_muscle_prob).mean()
                        ),
                        "A_muscle_all_prob": float(
                            np.abs(ar_muscle_prob - all_muscle_prob).mean()
                        ),
                        "A_muscle_all_prob_signed": float(
                            (ar_muscle_prob - all_muscle_prob).mean()
                        ),
                        "temperature": temperature,
                        "epochs_ran": int(train_info["epochs_ran"]),
                        "best_val_accuracy": float(train_info["best_val_accuracy"]),
                        "checkpoint": (
                            str(checkpoint_path) if checkpoint_path is not None else ""
                        ),
                        **ig_coordinates,
                    }
                    rows.append(row)
                    completed.add(key)
                    pd.DataFrame(rows).to_csv(
                        partial_path, index=False
                    )
                    print(
                        f"[shortcut] {model_id} seed={seed} fold={fold_id} q={probability:.2f} "
                        f"BA={consistent_ba:.3f} gap={row['shortcut_ba_gap']:.3f} "
                        f"TD={row['TD']:.3f} ARm={row['AR_muscle']:.3f} "
                        f"Am={row['A_muscle']:.3f}",
                        flush=True,
                    )

    frame = pd.DataFrame(rows)
    summarize(
        frame,
        output_dir,
        primary_artifact_metric=(
            "AR_muscle_prob"
            if args.shortcut_encoding in {"spectral", "temporal_burst"}
            else "A_muscle_prob"
        ),
        compute_direct_prediction=len(levels) >= 2,
    )
    coverage_models = sorted(frame["model_id"].dropna().astype(str).unique().tolist())
    coverage_model_keys = sorted(
        key
        for key, (model_id, _) in active_builders.items()
        if model_id in coverage_models
    )
    coverage_seeds = sorted(frame["seed"].dropna().astype(int).unique().tolist())
    coverage_folds = sorted(frame["fold_id"].dropna().astype(int).unique().tolist())
    coverage_levels = sorted(
        frame["shortcut_probability"].dropna().astype(float).unique().tolist()
    )
    if "IG_target_abs" in frame.columns:
        ig_present = pd.to_numeric(frame["IG_target_abs"], errors="coerce").notna()
    else:
        ig_present = pd.Series(False, index=frame.index)
    ig_levels = sorted(
        frame.loc[ig_present, "shortcut_probability"]
        .dropna()
        .astype(float)
        .unique()
        .tolist()
    )
    ig_expected = frame["shortcut_probability"].astype(float).isin(ig_levels)
    metadata = {
        "dataset": "BCIC2a",
        "model_keys": coverage_model_keys,
        "model_ids": coverage_models,
        "model_builders": {
            model_id: builder.__name__
            for model_id, builder in active_builders.values()
            if model_id in coverage_models
        },
        "architecture_specific_builders": bool(args.architecture_builders),
        "seeds": coverage_seeds,
        "folds": coverage_folds,
        "shortcut_levels": coverage_levels,
        "n_rows": int(len(frame)),
        "shortcut_source": "EEGdenoiseNet EMG with encoding-specific spectral support",
        "shortcut_snr_db": float(args.snr_db),
        "artifact_counterfactual_strength": 1.0,
        "primary_response": "total-variation distance between temperature-scaled class probabilities",
        "geometry_contrast": "trial mean absolute target-minus-matched-control response; signed contrast retained in row outputs",
        "shortcut_encoding": args.shortcut_encoding,
        "shortcut_encoding_detail": encoding_detail,
        "shortcut_frequency_bands_hz": encoding_bands,
        "shortcut_baselines": [
            "AR_M",
            "base entropy",
            "base maximum probability",
            "maximum-probability change under MuscleCF",
            "nearest matched control",
            "three random controls",
            "all seven controls",
        ],
        "test_endpoint": "balanced-accuracy drop from label-consistent to cyclically shifted template",
        "paired_design": "source normalization, counterfactual operators, and geometry controls fixed within each seed-fold block",
        "nested_assignment": "fixed uniform draws and fixed wrong identities; increasing q changes only the consistency threshold",
        "preprocessing": profile,
        "saved_checkpoints": bool(
            "checkpoint" in frame.columns
            and frame["checkpoint"].fillna("").astype(str).str.len().gt(0).any()
        ),
        "integrated_gradients": {
            "enabled": bool(ig_present.any()),
            "evaluated_levels": ig_levels,
            "n_rows": int(ig_present.sum()),
            "complete_on_evaluated_levels": bool(
                ig_expected.any() and ig_present.loc[ig_expected].all()
            ),
            "steps": int(args.ig_steps),
            "batch_size": int(args.ig_batch_size),
            "target": "original predicted-class logit",
            "paths": "MuscleCF target plus three geometry-matched controls",
        },
        "last_resume_invocation": {
            "seeds": seeds,
            "folds": folds,
            "shortcut_levels": levels,
            "compute_ig": bool(args.compute_ig),
        },
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "controlled_shortcut_validation",
    )
    parser.add_argument(
        "--eegdenoise-root",
        type=Path,
        default=ROOT / "external" / "EEGdenoiseNet",
    )
    parser.add_argument("--models", default="eegnet")
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--levels", default="0.25,0.50,0.75,1.00")
    parser.add_argument("--snr-db", type=float, default=0.0)
    parser.add_argument(
        "--shortcut-encoding",
        choices=["spectral", "spatial", "temporal_burst", "continuous_spatial"],
        default="spectral",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=9e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Save shortcut-trained model weights and paired-design metadata.",
    )
    parser.add_argument(
        "--compute-ig",
        action="store_true",
        help="Compute Integrated Gradients on the target and matched-control paths.",
    )
    parser.add_argument("--ig-steps", type=int, default=16)
    parser.add_argument("--ig-batch-size", type=int, default=16)
    parser.add_argument("--architecture-builders", action="store_true")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    print(run(args))


if __name__ == "__main__":
    main()
