from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cluster_resampling import crossed_cluster_samples
from shortcut_incremental_analysis import (
    BASE_NUMERIC,
    OPTIONAL_PREDICTORS,
    leave_one_architecture_prediction,
)


ROOT = Path(__file__).resolve().parents[1]
RISK_CCRC = "base+AR_M"
RISK_COMPARATORS = [
    "base",
    "base+matched_control_M",
    "base+max_probability_change",
    "base+IG_target+IG_A",
    "base+IG_target_abs",
    "base+IG_completeness_contrast",
    "base+LIMESegment_target",
    "base+LIMESegment_target+LIMESegment_A",
]
ENCODING_CCRC = "base+AR_M+A_M_abs"
ENCODING_COMPARATORS = [
    "base",
    "base+AR_M",
    "base+A_M_abs",
    "base+A_M_nearest_abs",
    "base+A_M_random_abs",
    "base+A_M_all_abs",
    "base+AR_M+A_M_nearest_abs",
    "base+AR_M+A_M_random_abs",
    "base+AR_M+A_M_all_abs",
    "base+matched_control_M",
    "base+max_probability_change",
    "base+IG_target+IG_A",
    "base+IG_completeness_contrast",
    "base+LIMESegment_A",
    "base+LIMESegment_target+LIMESegment_A",
]


def risk_comparisons(
    frame: pd.DataFrame,
    *,
    encoding: str,
    bootstrap_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions, _ = leave_one_architecture_prediction(
        frame, bootstrap_samples=max(100, min(bootstrap_samples, 500))
    )
    pivot = predictions.pivot(index="row_index", columns="method", values="prediction")
    aligned = frame.loc[pivot.index].copy()
    y = aligned.shortcut_ba_gap.to_numpy(float)
    resamples = crossed_cluster_samples(
        aligned, samples=bootstrap_samples, seed=20260716
    )
    rows = []
    architecture_rows = []
    block_rows = []
    ccrc = pivot[RISK_CCRC].to_numpy(float)
    ccrc_rmse = float(np.sqrt(mean_squared_error(y, ccrc)))
    for comparator in RISK_COMPARATORS:
        if comparator not in pivot:
            continue
        baseline = pivot[comparator].to_numpy(float)
        baseline_rmse = float(np.sqrt(mean_squared_error(y, baseline)))
        differences = []
        for indices in resamples:
            baseline_value = np.sqrt(mean_squared_error(y[indices], baseline[indices]))
            ccrc_value = np.sqrt(mean_squared_error(y[indices], ccrc[indices]))
            differences.append(float(baseline_value - ccrc_value))
        low, high = np.quantile(differences, [0.025, 0.975])
        rows.append(
            {
                "encoding": encoding,
                "ccrc_method": RISK_CCRC,
                "comparator": comparator,
                "ccrc_rmse": ccrc_rmse,
                "comparator_rmse": baseline_rmse,
                "rmse_advantage_ccrc": baseline_rmse - ccrc_rmse,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "n_rows": len(y),
                "n_architectures": aligned.model_id.nunique(),
                "n_folds": aligned.fold_id.nunique(),
            }
        )
        for model_id, part in aligned.groupby("model_id"):
            indices = aligned.index.get_indexer(part.index)
            architecture_rows.append(
                {
                    "encoding": encoding,
                    "model_id": model_id,
                    "ccrc_method": RISK_CCRC,
                    "comparator": comparator,
                    "ccrc_rmse": float(
                        np.sqrt(mean_squared_error(y[indices], ccrc[indices]))
                    ),
                    "comparator_rmse": float(
                        np.sqrt(mean_squared_error(y[indices], baseline[indices]))
                    ),
                }
            )
        for keys, part in aligned.groupby(["model_id", "seed", "fold_id"]):
            indices = aligned.index.get_indexer(part.index)
            block_rows.append(
                {
                    "encoding": encoding,
                    "model_id": keys[0],
                    "seed": int(keys[1]),
                    "fold_id": int(keys[2]),
                    "ccrc_method": RISK_CCRC,
                    "comparator": comparator,
                    "ccrc_rmse": float(
                        np.sqrt(mean_squared_error(y[indices], ccrc[indices]))
                    ),
                    "comparator_rmse": float(
                        np.sqrt(mean_squared_error(y[indices], baseline[indices]))
                    ),
                }
            )
    architecture_frame = pd.DataFrame(architecture_rows)
    if not architecture_frame.empty:
        architecture_frame["ccrc_better"] = (
            architecture_frame.ccrc_rmse < architecture_frame.comparator_rmse
        )
    block_frame = pd.DataFrame(block_rows)
    if not block_frame.empty:
        block_frame["ccrc_better"] = (
            block_frame.ccrc_rmse < block_frame.comparator_rmse
        )
    predictions = predictions.copy()
    predictions.insert(0, "encoding", encoding)
    return pd.DataFrame(rows), architecture_frame, block_frame, predictions


def pooled_risk_comparisons(
    predictions: pd.DataFrame,
    *,
    bootstrap_samples: int,
) -> pd.DataFrame:
    pivot = predictions.pivot(
        index=["encoding", "row_index"], columns="method", values="prediction"
    )
    meta = (
        predictions.drop_duplicates(["encoding", "row_index"])
        .set_index(["encoding", "row_index"])
        .loc[pivot.index]
    )
    y = meta.outcome.to_numpy(float)
    ccrc = pivot[RISK_CCRC].to_numpy(float)
    ccrc_rmse = float(np.sqrt(mean_squared_error(y, ccrc)))
    resamples = crossed_cluster_samples(
        meta.reset_index(), samples=bootstrap_samples, seed=20260718
    )
    rows = []
    for comparator in RISK_COMPARATORS:
        if comparator not in pivot:
            continue
        baseline = pivot[comparator].to_numpy(float)
        baseline_rmse = float(np.sqrt(mean_squared_error(y, baseline)))
        differences = [
            float(
                np.sqrt(mean_squared_error(y[index], baseline[index]))
                - np.sqrt(mean_squared_error(y[index], ccrc[index]))
            )
            for index in resamples
        ]
        low, high = np.quantile(differences, [0.025, 0.975])
        rows.append(
            {
                "encoding": "pooled",
                "ccrc_method": RISK_CCRC,
                "comparator": comparator,
                "ccrc_rmse": ccrc_rmse,
                "comparator_rmse": baseline_rmse,
                "rmse_advantage_ccrc": baseline_rmse - ccrc_rmse,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "n_rows": len(y),
                "n_architectures": meta.model_id.nunique(),
                "n_folds": meta.fold_id.nunique(),
                "n_encodings": meta.reset_index().encoding.nunique(),
            }
        )
    return pd.DataFrame(rows)


def encoding_predictions(
    spectral: pd.DataFrame,
    spatial: pd.DataFrame,
) -> pd.DataFrame:
    frame = pd.concat(
        [spectral.assign(spatial_encoding=0), spatial.assign(spatial_encoding=1)],
        ignore_index=True,
    )
    methods = [ENCODING_CCRC, *ENCODING_COMPARATORS]
    rows = []
    for method in methods:
        additions = [] if method == "base" else OPTIONAL_PREDICTORS.get(method)
        if additions is None or any(column not in frame for column in additions):
            continue
        columns = BASE_NUMERIC + additions
        prediction = np.zeros(len(frame), dtype=float)
        for held_out in sorted(frame.model_id.unique()):
            test = frame.model_id.eq(held_out)
            train = ~test
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
            )
            model.fit(frame.loc[train, columns], frame.loc[train, "spatial_encoding"])
            prediction[test] = model.predict_proba(frame.loc[test, columns])[:, 1]
        for index, value in enumerate(prediction):
            rows.append(
                {
                    "row_index": index,
                    "method": method,
                    "prediction": float(value),
                    "outcome": int(frame.loc[index, "spatial_encoding"]),
                    "model_id": frame.loc[index, "model_id"],
                    "fold_id": int(frame.loc[index, "fold_id"]),
                    "seed": int(frame.loc[index, "seed"]),
                    "shortcut_probability": float(
                        frame.loc[index, "shortcut_probability"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def encoding_comparisons(
    predictions: pd.DataFrame,
    *,
    bootstrap_samples: int,
) -> pd.DataFrame:
    pivot = predictions.pivot(index="row_index", columns="method", values="prediction")
    meta = (
        predictions.drop_duplicates("row_index")
        .set_index("row_index")
        .loc[pivot.index]
    )
    y = meta.outcome.to_numpy(int)
    ccrc = pivot[ENCODING_CCRC].to_numpy(float)
    ccrc_auc = float(roc_auc_score(y, ccrc))
    resamples = crossed_cluster_samples(
        meta.reset_index(), samples=bootstrap_samples, seed=20260717
    )
    rows = []
    for comparator in ENCODING_COMPARATORS:
        if comparator not in pivot:
            continue
        baseline = pivot[comparator].to_numpy(float)
        baseline_auc = float(roc_auc_score(y, baseline))
        differences = []
        for indices in resamples:
            if len(np.unique(y[indices])) < 2:
                continue
            differences.append(
                float(
                    roc_auc_score(y[indices], ccrc[indices])
                    - roc_auc_score(y[indices], baseline[indices])
                )
            )
        low, high = np.quantile(differences, [0.025, 0.975])
        rows.append(
            {
                "ccrc_method": ENCODING_CCRC,
                "comparator": comparator,
                "ccrc_auroc": ccrc_auc,
                "comparator_auroc": baseline_auc,
                "auroc_advantage_ccrc": ccrc_auc - baseline_auc,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "n_rows": len(y),
                "n_architectures": meta.model_id.nunique(),
                "n_folds": meta.fold_id.nunique(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spectral", type=Path, required=True)
    parser.add_argument("--spatial", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--primary-max-q", type=float, default=0.50)
    parser.add_argument(
        "--primary-levels",
        default="",
        help="Optional comma-separated exact q levels; overrides --primary-max-q.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    spectral = pd.read_csv(args.spectral)
    spatial = pd.read_csv(args.spatial)
    if args.primary_levels.strip():
        levels = np.asarray(
            [float(value) for value in args.primary_levels.split(",")], dtype=float
        )
        spectral = spectral[
            np.isclose(spectral.shortcut_probability.to_numpy()[:, None], levels).any(axis=1)
        ].copy()
        spatial = spatial[
            np.isclose(spatial.shortcut_probability.to_numpy()[:, None], levels).any(axis=1)
        ].copy()
    else:
        levels = None
        spectral = spectral[spectral.shortcut_probability.le(args.primary_max_q)].copy()
        spatial = spatial[spatial.shortcut_probability.le(args.primary_max_q)].copy()

    risk_frames = []
    architecture_frames = []
    block_frames = []
    risk_prediction_frames = []
    for encoding, frame in (("spectral", spectral), ("spatial", spatial)):
        comparison, architecture, blocks, risk_predictions = risk_comparisons(
            frame,
            encoding=encoding,
            bootstrap_samples=args.bootstrap_samples,
        )
        risk_frames.append(comparison)
        architecture_frames.append(architecture)
        block_frames.append(blocks)
        risk_prediction_frames.append(risk_predictions)
    risk = pd.concat(risk_frames, ignore_index=True)
    architecture = pd.concat(architecture_frames, ignore_index=True)
    blocks = pd.concat(block_frames, ignore_index=True)
    risk_predictions = pd.concat(risk_prediction_frames, ignore_index=True)
    pooled_risk = pooled_risk_comparisons(
        risk_predictions, bootstrap_samples=args.bootstrap_samples
    )
    encoding_prediction = encoding_predictions(spectral, spatial)
    encoding = encoding_comparisons(
        encoding_prediction, bootstrap_samples=args.bootstrap_samples
    )

    risk.to_csv(args.output_dir / "risk_prediction_paired_comparisons.csv", index=False)
    architecture.to_csv(
        args.output_dir / "risk_prediction_by_architecture.csv", index=False
    )
    blocks.to_csv(
        args.output_dir / "risk_prediction_by_seed_fold_block.csv", index=False
    )
    risk_predictions.to_csv(
        args.output_dir / "risk_prediction_predictions.csv", index=False
    )
    pooled_risk.to_csv(
        args.output_dir / "risk_prediction_pooled_comparisons.csv", index=False
    )
    encoding_prediction.to_csv(
        args.output_dir / "encoding_predictions.csv", index=False
    )
    encoding.to_csv(
        args.output_dir / "encoding_paired_comparisons.csv", index=False
    )
    summary = {
        "primary_max_q": args.primary_max_q,
        "primary_levels": None if levels is None else levels.tolist(),
        "risk_ccrc_method": RISK_CCRC,
        "encoding_ccrc_method": ENCODING_CCRC,
        "bootstrap_unit": (
            "crossed architecture, held-out fold, and training-seed clusters; "
            "shortcut levels remain paired within each sampled cell"
        ),
        "risk_results": risk.to_dict(orient="records"),
        "pooled_risk_results": pooled_risk.to_dict(orient="records"),
        "encoding_results": encoding.to_dict(orient="records"),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
