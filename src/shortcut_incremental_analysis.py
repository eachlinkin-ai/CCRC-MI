from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cluster_resampling import crossed_cluster_samples

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPECTRAL = (
    ROOT
    / "outputs/controlled_shortcut_multiarc_spectral_magnitude"
    / "controlled_shortcut_runs.csv"
)
DEFAULT_SPATIAL = (
    ROOT
    / "outputs/controlled_shortcut_multiarc_spatial_snr6_magnitude"
    / "controlled_shortcut_runs.csv"
)

BASE_NUMERIC = ["shortcut_probability", "consistent_ba", "temperature"]
BASE_CATEGORICAL = ["model_id", "fold_id", "seed"]
COORDINATES = {
    "AR_M": "AR_muscle_prob",
    "control_M": "matched_muscle_control_response_prob",
    "A_M_abs": "A_muscle_prob",
    "A_M_signed": "A_muscle_prob_signed",
}

OPTIONAL_PREDICTORS = {
    "base+entropy": ["base_entropy"],
    "base+max_probability": ["base_max_probability"],
    "base+max_probability_change": ["muscle_max_probability_change"],
    "base+AR_M": ["AR_muscle_prob"],
    "base+matched_control_M": ["matched_muscle_control_response_prob"],
    "base+nearest_control_M": ["nearest_muscle_control_response_prob"],
    "base+random_control_M": ["random_muscle_control_response_prob"],
    "base+all_control_M": ["all_muscle_control_response_prob"],
    "base+A_M_abs": ["A_muscle_prob"],
    "base+A_M_signed": ["A_muscle_prob_signed"],
    "base+A_M_nearest_abs": ["A_muscle_nearest_prob"],
    "base+A_M_nearest_signed": ["A_muscle_nearest_prob_signed"],
    "base+A_M_random_abs": ["A_muscle_random_prob"],
    "base+A_M_random_signed": ["A_muscle_random_prob_signed"],
    "base+A_M_all_abs": ["A_muscle_all_prob"],
    "base+A_M_all_signed": ["A_muscle_all_prob_signed"],
    "base+AR_M+A_M_abs": ["AR_muscle_prob", "A_muscle_prob"],
    "base+AR_M+A_M_nearest_abs": [
        "AR_muscle_prob",
        "A_muscle_nearest_prob",
    ],
    "base+AR_M+A_M_random_abs": [
        "AR_muscle_prob",
        "A_muscle_random_prob",
    ],
    "base+AR_M+A_M_all_abs": ["AR_muscle_prob", "A_muscle_all_prob"],
    "base+IG_target_abs": ["IG_target_abs"],
    "base+IG_target_norm": ["IG_target_norm"],
    "base+IG_A_abs": ["IG_A_abs"],
    "base+IG_A_norm_abs": ["IG_A_norm_abs"],
    "base+IG_completeness_contrast": ["IG_logit_completeness_contrast"],
    "base+IG_target+IG_A": ["IG_target_abs", "IG_A_abs"],
    "base+LIMESegment_target": ["LIMESegment_target_prob"],
    "base+LIMESegment_A": ["LIMESegment_A_prob"],
    "base+LIMESegment_target+LIMESegment_A": [
        "LIMESegment_target_prob",
        "LIMESegment_A_prob",
    ],
}


def prediction_definitions(*frames: pd.DataFrame) -> dict[str, list[str]]:
    common = set(frames[0].columns)
    for frame in frames[1:]:
        common &= set(frame.columns)
    definitions = {"base": []}
    definitions.update(
        {
            label: columns
            for label, columns in OPTIONAL_PREDICTORS.items()
            if all(column in common for column in columns)
        }
    )
    return definitions


def design(frame: pd.DataFrame, columns: list[str]) -> ColumnTransformer:
    numeric = [column for column in columns if column not in BASE_CATEGORICAL]
    categorical = [column for column in columns if column in BASE_CATEGORICAL]
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def rank_residual(
    frame: pd.DataFrame, value: str, controls: list[str]
) -> np.ndarray:
    target = rankdata(frame[value].to_numpy(float))
    model = make_pipeline(design(frame, controls), Ridge(alpha=1.0))
    model.fit(frame[controls], target)
    return target - model.predict(frame[controls])


def adjusted_associations(frame: pd.DataFrame) -> pd.DataFrame:
    controls = BASE_NUMERIC + BASE_CATEGORICAL
    outcome_residual = rank_residual(frame, "shortcut_ba_gap", controls)
    rows = []
    for label, column in COORDINATES.items():
        coordinate_residual = rank_residual(frame, column, controls)
        test = spearmanr(coordinate_residual, outcome_residual)
        rows.append(
            {
                "coordinate": label,
                "adjustment": "q+consistent_BA+temperature+architecture+fold+seed",
                "partial_spearman": float(test.statistic),
                "p_value": float(test.pvalue),
                "n_rows": len(frame),
            }
        )
    return pd.DataFrame(rows)


def fixed_q_associations(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for probability, part in frame.groupby("shortcut_probability", sort=True):
        for label, column in COORDINATES.items():
            if part[column].nunique() < 2 or part.shortcut_ba_gap.nunique() < 2:
                rho, p_value = float("nan"), float("nan")
            else:
                test = spearmanr(part[column], part.shortcut_ba_gap)
                rho, p_value = float(test.statistic), float(test.pvalue)
            rows.append(
                {
                    "shortcut_probability": probability,
                    "coordinate": label,
                    "rho": rho,
                    "p_value": p_value,
                    "n_rows": len(part),
                }
            )
    return pd.DataFrame(rows)


def leave_one_architecture_prediction(
    frame: pd.DataFrame, *, bootstrap_samples: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    definitions = prediction_definitions(frame)
    predictions = []
    outcome = frame.shortcut_ba_gap.to_numpy(float)
    for held_out in sorted(frame.model_id.unique()):
        train = ~frame.model_id.eq(held_out)
        test = ~train
        for method, additions in definitions.items():
            columns = BASE_NUMERIC + additions
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(frame.loc[train, columns], outcome[train])
            values = model.predict(frame.loc[test, columns])
            for row_index, prediction in zip(frame.index[test], values):
                predictions.append(
                    {
                        "row_index": int(row_index),
                        "held_out_architecture": held_out,
                        "method": method,
                        "prediction": float(prediction),
                        "outcome": float(frame.loc[row_index, "shortcut_ba_gap"]),
                        "model_id": frame.loc[row_index, "model_id"],
                        "seed": int(frame.loc[row_index, "seed"]),
                        "fold_id": int(frame.loc[row_index, "fold_id"]),
                    }
                )
    prediction_frame = pd.DataFrame(predictions)
    summary_rows = []
    pivot = prediction_frame.pivot(index="row_index", columns="method", values="prediction")
    y = frame.loc[pivot.index, "shortcut_ba_gap"].to_numpy(float)
    base_rmse = float(np.sqrt(mean_squared_error(y, pivot["base"])))
    meta = frame.loc[pivot.index]
    resamples = crossed_cluster_samples(
        meta, samples=bootstrap_samples, seed=20260714
    )
    for method in definitions:
        prediction = pivot[method].to_numpy(float)
        rmse = float(np.sqrt(mean_squared_error(y, prediction)))
        improvements = []
        for indices in resamples:
            base_value = np.sqrt(mean_squared_error(y[indices], pivot["base"].to_numpy()[indices]))
            method_value = np.sqrt(mean_squared_error(y[indices], prediction[indices]))
            improvements.append(float(base_value - method_value))
        low, high = np.quantile(improvements, [0.025, 0.975])
        summary_rows.append(
            {
                "method": method,
                "loao_rmse": rmse,
                "rmse_improvement_vs_base": base_rmse - rmse,
                "improvement_ci95_low": float(low),
                "improvement_ci95_high": float(high),
                "n_rows": len(y),
                "held_out_architectures": frame.model_id.nunique(),
            }
        )
    return prediction_frame, pd.DataFrame(summary_rows)


def encoding_classification(
    spectral: pd.DataFrame,
    spatial: pd.DataFrame,
    *,
    negative_label: str = "spectral",
    positive_label: str = "spatial",
) -> pd.DataFrame:
    common_models = sorted(set(spectral.model_id) & set(spatial.model_id))
    spectral = spectral[spectral.model_id.isin(common_models)].copy()
    spatial = spatial[spatial.model_id.isin(common_models)].copy()
    frame = pd.concat(
        [spectral.assign(spatial_encoding=0), spatial.assign(spatial_encoding=1)],
        ignore_index=True,
    )
    definitions = prediction_definitions(spectral, spatial)
    rows = []
    for method, additions in definitions.items():
        columns = BASE_NUMERIC + additions
        predictions = np.zeros(len(frame), dtype=float)
        for held_out in sorted(frame.model_id.unique()):
            train = ~frame.model_id.eq(held_out)
            test = ~train
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
            )
            model.fit(frame.loc[train, columns], frame.loc[train, "spatial_encoding"])
            predictions[test] = model.predict_proba(frame.loc[test, columns])[:, 1]
        rows.append(
            {
                "method": method,
                "loao_auroc": float(roc_auc_score(frame.spatial_encoding, predictions)),
                "negative_encoding": negative_label,
                "positive_encoding": positive_label,
                "n_rows": len(frame),
                "held_out_architectures": frame.model_id.nunique(),
            }
        )
    return pd.DataFrame(rows)


def paired_directionality(
    spectral: pd.DataFrame,
    spatial: pd.DataFrame,
    *,
    bootstrap_samples: int,
    negative_label: str = "spectral",
    positive_label: str = "spatial",
) -> pd.DataFrame:
    common_models = sorted(set(spectral.model_id) & set(spatial.model_id))
    spectral = spectral[spectral.model_id.isin(common_models)].copy()
    spatial = spatial[spatial.model_id.isin(common_models)].copy()
    keys = ["model_id", "seed", "fold_id", "shortcut_probability"]
    columns = keys + [
        "A_muscle_prob",
        "A_muscle_prob_signed",
        "AR_muscle_prob",
        "matched_muscle_control_response_prob",
    ]
    paired = spectral[columns].merge(
        spatial[columns], on=keys, suffixes=("_spectral", "_spatial"), validate="one_to_one"
    )
    rows = []
    resamples = crossed_cluster_samples(
        paired, samples=bootstrap_samples, seed=20260715
    )
    for label, column in COORDINATES.items():
        difference = paired[f"{column}_spatial"] - paired[f"{column}_spectral"]
        bootstrap = []
        for index in resamples:
            bootstrap.append(float(difference.iloc[index].mean()))
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        rows.append(
            {
                "coordinate": label,
                "negative_encoding": negative_label,
                "positive_encoding": positive_label,
                "mean_positive_minus_negative": float(difference.mean()),
                "mean_spatial_minus_spectral": float(difference.mean()),
                "ci95_low": float(low),
                "ci95_high": float(high),
                "positive_pairs": int((difference > 0).sum()),
                "n_pairs": len(difference),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spectral", type=Path, default=DEFAULT_SPECTRAL)
    parser.add_argument("--spatial", type=Path, default=DEFAULT_SPATIAL)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "shortcut_incremental_analysis",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--spectral-label", default="spectral")
    parser.add_argument("--spatial-label", default="spatial")
    parser.add_argument(
        "--primary-max-q",
        type=float,
        default=0.50,
        help=(
            "Maximum shortcut probability used for primary incremental analyses. "
            "The q=1 condition remains in fixed-q and saturation diagnostics."
        ),
    )
    parser.add_argument(
        "--primary-levels",
        default="",
        help="Optional comma-separated exact q levels; overrides --primary-max-q.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    spectral = pd.read_csv(args.spectral)
    spatial = pd.read_csv(args.spatial)
    if args.primary_levels.strip():
        primary_levels = np.asarray(
            [float(value) for value in args.primary_levels.split(",")], dtype=float
        )
        spectral_primary = spectral[
            np.isclose(
                spectral.shortcut_probability.to_numpy()[:, None], primary_levels
            ).any(axis=1)
        ].copy()
        spatial_primary = spatial[
            np.isclose(
                spatial.shortcut_probability.to_numpy()[:, None], primary_levels
            ).any(axis=1)
        ].copy()
    else:
        primary_levels = None
        spectral_primary = spectral[
            spectral.shortcut_probability.le(args.primary_max_q)
        ].copy()
        spatial_primary = spatial[
            spatial.shortcut_probability.le(args.primary_max_q)
        ].copy()
    all_adjusted = []
    all_fixed_q = []
    all_prediction = []
    all_prediction_summary = []
    for encoding, frame, full_frame in (
        (args.spectral_label, spectral_primary, spectral),
        (args.spatial_label, spatial_primary, spatial),
    ):
        adjusted = adjusted_associations(frame)
        adjusted.insert(0, "encoding", encoding)
        all_adjusted.append(adjusted)
        fixed_q = fixed_q_associations(full_frame)
        fixed_q.insert(0, "encoding", encoding)
        all_fixed_q.append(fixed_q)
        prediction, prediction_summary = leave_one_architecture_prediction(
            frame, bootstrap_samples=args.bootstrap_samples
        )
        prediction.insert(0, "encoding", encoding)
        prediction_summary.insert(0, "encoding", encoding)
        all_prediction.append(prediction)
        all_prediction_summary.append(prediction_summary)

    adjusted = pd.concat(all_adjusted, ignore_index=True)
    fixed_q = pd.concat(all_fixed_q, ignore_index=True)
    prediction = pd.concat(all_prediction, ignore_index=True)
    prediction_summary = pd.concat(all_prediction_summary, ignore_index=True)
    encoding = encoding_classification(
        spectral_primary,
        spatial_primary,
        negative_label=args.spectral_label,
        positive_label=args.spatial_label,
    )
    directionality = paired_directionality(
        spectral_primary,
        spatial_primary,
        bootstrap_samples=args.bootstrap_samples,
        negative_label=args.spectral_label,
        positive_label=args.spatial_label,
    )

    saturation = pd.concat(
        [
            spectral.assign(encoding=args.spectral_label),
            spatial.assign(encoding=args.spatial_label),
        ],
        ignore_index=True,
    )
    saturation = (
        saturation.groupby(["encoding", "shortcut_probability"], as_index=False)
        .agg(
            n_rows=("shortcut_ba_gap", "size"),
            median_shift_loss=("shortcut_ba_gap", "median"),
            median_AR_M=("AR_muscle_prob", "median"),
            median_A_M_abs=("A_muscle_prob", "median"),
            median_A_M_signed=("A_muscle_prob_signed", "median"),
        )
    )

    adjusted.to_csv(args.output_dir / "adjusted_associations.csv", index=False)
    fixed_q.to_csv(args.output_dir / "fixed_q_associations.csv", index=False)
    prediction.to_csv(args.output_dir / "loao_predictions.csv", index=False)
    prediction_summary.to_csv(
        args.output_dir / "loao_prediction_summary.csv", index=False
    )
    encoding.to_csv(args.output_dir / "encoding_classification.csv", index=False)
    directionality.to_csv(args.output_dir / "paired_directionality.csv", index=False)
    saturation.to_csv(args.output_dir / "saturation_diagnostic.csv", index=False)

    spectral_ar = prediction_summary[
        prediction_summary.encoding.eq(args.spectral_label)
        & prediction_summary.method.eq("base+AR_M")
    ].iloc[0]
    spatial_a = encoding[encoding.method.eq("base+A_M_abs")].iloc[0]
    summary = {
        "spectral_AR_M_loao_rmse": float(spectral_ar.loao_rmse),
        "spectral_AR_M_rmse_improvement": float(
            spectral_ar.rmse_improvement_vs_base
        ),
        "spectral_AR_M_improvement_ci95": [
            float(spectral_ar.improvement_ci95_low),
            float(spectral_ar.improvement_ci95_high),
        ],
        "A_M_spatial_encoding_loao_auroc": float(spatial_a.loao_auroc),
        "primary_shortcut_probability_max": float(args.primary_max_q),
        "primary_shortcut_probability_levels": (
            None if primary_levels is None else primary_levels.tolist()
        ),
        "higher_q_handling": (
            "Conditions above the primary maximum are retained in fixed-q and "
            "saturation diagnostics. They are excluded from primary incremental "
            "models because near-perfect shortcut learning creates a bounded-response "
            "saturation regime."
        ),
        "interpretation": (
            "AR_M is evaluated as a shift-loss predictor; A_M is evaluated as a "
            "geometry-encoding discriminator. Signed and absolute discrepancies are "
            "reported separately."
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
