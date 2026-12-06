from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cluster_resampling import crossed_cluster_samples

SUBSETS = ["all", "correct", "high_confidence", "correct_high_confidence"]
BASE_COLUMNS = ["shortcut_probability", "consistent_ba", "temperature"]


def loao_predictions(frame: pd.DataFrame, coordinate: str) -> pd.DataFrame:
    rows = []
    for held_out in sorted(frame.model_id.unique()):
        test = frame.model_id.eq(held_out)
        train = ~test
        for method, columns in (
            ("base", BASE_COLUMNS),
            (f"base+{coordinate}", [*BASE_COLUMNS, coordinate]),
        ):
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(frame.loc[train, columns], frame.loc[train, "shortcut_ba_gap"])
            prediction = model.predict(frame.loc[test, columns])
            for index, value in zip(frame.index[test], prediction):
                rows.append(
                    {
                        "row_index": int(index),
                        "method": method,
                        "prediction": float(value),
                        "outcome": float(frame.loc[index, "shortcut_ba_gap"]),
                        "model_id": frame.loc[index, "model_id"],
                        "fold_id": int(frame.loc[index, "fold_id"]),
                    }
                )
    return pd.DataFrame(rows)


def compare(
    frame: pd.DataFrame,
    coordinate: str,
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, float]:
    prediction = loao_predictions(frame, coordinate)
    pivot = prediction.pivot(index="row_index", columns="method", values="prediction")
    meta = frame.loc[pivot.index]
    y = meta.shortcut_ba_gap.to_numpy(float)
    base = pivot["base"].to_numpy(float)
    audit = pivot[f"base+{coordinate}"].to_numpy(float)
    base_rmse = float(np.sqrt(mean_squared_error(y, base)))
    audit_rmse = float(np.sqrt(mean_squared_error(y, audit)))
    resamples = crossed_cluster_samples(
        meta, samples=bootstrap_samples, seed=seed
    )
    improvements = []
    for indices in resamples:
        improvements.append(
            float(
                np.sqrt(mean_squared_error(y[indices], base[indices]))
                - np.sqrt(mean_squared_error(y[indices], audit[indices]))
            )
        )
    low, high = np.quantile(improvements, [0.025, 0.975])
    return {
        "base_rmse": base_rmse,
        "audit_rmse": audit_rmse,
        "rmse_improvement": base_rmse - audit_rmse,
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_rows": len(frame),
        "n_architectures": frame.model_id.nunique(),
        "n_folds": frame.fold_id.nunique(),
    }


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

    rows = []
    for encoding, path in (("spectral", args.spectral), ("spatial", args.spatial)):
        frame = pd.read_csv(path)
        if args.primary_levels.strip():
            levels = np.asarray(
                [float(value) for value in args.primary_levels.split(",")], dtype=float
            )
            frame = frame[
                np.isclose(frame.shortcut_probability.to_numpy()[:, None], levels).any(axis=1)
            ].copy()
        else:
            frame = frame[frame.shortcut_probability.le(args.primary_max_q)].copy()
        for subset_index, subset in enumerate(SUBSETS):
            coordinate = f"AR_M_{subset}"
            available = frame.dropna(subset=[coordinate]).copy()
            result = compare(
                available,
                coordinate,
                bootstrap_samples=args.bootstrap_samples,
                seed=20260720 + subset_index,
            )
            rows.append(
                {
                    "encoding": encoding,
                    "prediction_state_subset": subset,
                    "coordinate": coordinate,
                    "median_subset_trials": float(frame[f"n_{subset}"].median()),
                    **result,
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "prediction_state_robustness.csv", index=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(result.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
