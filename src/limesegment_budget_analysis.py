from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RISK_BASE = ["shortcut_probability", "consistent_ba", "temperature"]
RISK_METHODS = {
    "CCRC": ["AR_muscle_prob"],
    "LIMESegment": ["LIMESegment_target_prob", "LIMESegment_A_prob"],
}
ENCODING_METHODS = {
    "CCRC": ["AR_muscle_prob", "A_muscle_prob"],
    "LIMESegment": ["LIMESegment_target_prob", "LIMESegment_A_prob"],
}


def merge_setting(source: pd.DataFrame, addition: pd.DataFrame) -> pd.DataFrame:
    keys = ["model_id", "seed", "fold_id", "shortcut_probability"]
    keep = keys + [
        "LIMESegment_target_prob",
        "LIMESegment_control_prob",
        "LIMESegment_A_prob",
        "LIMESegment_target_mass",
        "LIMESegment_control_mass",
        "LIMESegment_A_mass",
    ]
    return source.merge(
        addition[keep], on=keys, how="inner", validate="one_to_one"
    )


def loao_ridge(frame: pd.DataFrame, additions: list[str]) -> np.ndarray:
    columns = RISK_BASE + additions
    prediction = np.zeros(len(frame), dtype=float)
    y = frame.shortcut_ba_gap.to_numpy(float)
    for held_out in sorted(frame.model_id.unique()):
        test = frame.model_id.eq(held_out)
        train = ~test
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        estimator.fit(frame.loc[train, columns], y[train])
        prediction[test] = estimator.predict(frame.loc[test, columns])
    return prediction


def loao_logistic(frame: pd.DataFrame, additions: list[str]) -> np.ndarray:
    columns = RISK_BASE + additions
    prediction = np.zeros(len(frame), dtype=float)
    for held_out in sorted(frame.model_id.unique()):
        test = frame.model_id.eq(held_out)
        train = ~test
        estimator = make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
        )
        estimator.fit(frame.loc[train, columns], frame.loc[train, "spatial_encoding"])
        prediction[test] = estimator.predict_proba(frame.loc[test, columns])[:, 1]
    return prediction


def evaluate_setting(spectral: pd.DataFrame, spatial: pd.DataFrame) -> dict[str, float]:
    risk_outcomes = []
    risk_predictions = {method: [] for method in RISK_METHODS}
    for frame in (spectral, spatial):
        risk_outcomes.append(frame.shortcut_ba_gap.to_numpy(float))
        for method, additions in RISK_METHODS.items():
            risk_predictions[method].append(loao_ridge(frame, additions))
    y_risk = np.concatenate(risk_outcomes)
    risk_rmse = {
        method: float(
            np.sqrt(
                mean_squared_error(y_risk, np.concatenate(prediction_parts))
            )
        )
        for method, prediction_parts in risk_predictions.items()
    }

    encoding = pd.concat(
        [
            spectral.assign(spatial_encoding=0),
            spatial.assign(spatial_encoding=1),
        ],
        ignore_index=True,
    )
    encoding_auc = {
        method: float(
            roc_auc_score(
                encoding.spatial_encoding,
                loao_logistic(encoding, additions),
            )
        )
        for method, additions in ENCODING_METHODS.items()
    }
    return {
        "ccrc_risk_rmse": risk_rmse["CCRC"],
        "lime_risk_rmse": risk_rmse["LIMESegment"],
        "ccrc_minus_lime_risk_rmse": (
            risk_rmse["CCRC"] - risk_rmse["LIMESegment"]
        ),
        "ccrc_encoding_auroc": encoding_auc["CCRC"],
        "lime_encoding_auroc": encoding_auc["LIMESegment"],
        "ccrc_minus_lime_encoding_auroc": (
            encoding_auc["CCRC"] - encoding_auc["LIMESegment"]
        ),
    }


def mask_seed_stability(rows: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "shortcut_encoding",
        "model_id",
        "seed",
        "fold_id",
        "shortcut_probability",
    ]
    metrics = ["LIMESegment_target_prob", "LIMESegment_A_prob"]
    output = []
    for budget, part in rows.groupby("n_masks", sort=True):
        for metric in metrics:
            wide = part.pivot(index=keys, columns="mask_seed", values=metric)
            correlations = []
            for left, right in combinations(wide.columns, 2):
                rho = spearmanr(wide[left], wide[right]).statistic
                if np.isfinite(rho):
                    correlations.append(float(rho))
            output.append(
                {
                    "n_masks": int(budget),
                    "total_queries_per_trial": int(4 * budget),
                    "metric": metric,
                    "median_pairwise_spearman": float(np.median(correlations)),
                    "min_pairwise_spearman": float(np.min(correlations)),
                    "max_pairwise_spearman": float(np.max(correlations)),
                    "n_mask_seed_pairs": int(len(correlations)),
                }
            )
    return pd.DataFrame(output)


def evaluate_rows(
    rows: pd.DataFrame,
    source: dict[str, pd.DataFrame],
    *,
    expected_per_encoding: int | None,
) -> pd.DataFrame:
    settings = []
    for (mask_seed, budget), part in rows.groupby(["mask_seed", "n_masks"], sort=True):
        spectral = merge_setting(
            source["spectral"], part[part.shortcut_encoding.eq("spectral")]
        )
        spatial = merge_setting(
            source["spatial"], part[part.shortcut_encoding.eq("spatial")]
        )
        if len(spectral) != len(spatial) or not len(spectral):
            raise AssertionError(
                f"Unbalanced setting seed={mask_seed}, budget={budget}: "
                f"spectral={len(spectral)}, spatial={len(spatial)}"
            )
        if expected_per_encoding is not None and len(spectral) != expected_per_encoding:
            raise AssertionError(
                f"Incomplete setting seed={mask_seed}, budget={budget}: "
                f"expected={expected_per_encoding}, observed={len(spectral)}"
            )
        result = evaluate_setting(spectral, spatial)
        settings.append(
            {
                "mask_seed": int(mask_seed),
                "n_masks": int(budget),
                "total_queries_per_trial": int(4 * budget),
                "rows_per_encoding": int(len(spectral)),
                **result,
            }
        )
    return pd.DataFrame(settings)


def summarize_settings(setting_frame: pd.DataFrame) -> pd.DataFrame:
    summary_rows = []
    for budget, part in setting_frame.groupby("n_masks", sort=True):
        summary_rows.append(
            {
                "n_masks": int(budget),
                "total_queries_per_trial": int(part.total_queries_per_trial.iloc[0]),
                "n_mask_seeds": int(len(part)),
                "rows_per_encoding": int(part.rows_per_encoding.iloc[0]),
                "ccrc_queries_per_trial": 11,
                "ccrc_risk_rmse": float(part.ccrc_risk_rmse.iloc[0]),
                "lime_risk_rmse_mean": float(part.lime_risk_rmse.mean()),
                "lime_risk_rmse_sd": float(part.lime_risk_rmse.std(ddof=0)),
                "lime_risk_rmse_min": float(part.lime_risk_rmse.min()),
                "lime_risk_rmse_max": float(part.lime_risk_rmse.max()),
                "ccrc_encoding_auroc": float(part.ccrc_encoding_auroc.iloc[0]),
                "lime_encoding_auroc_mean": float(part.lime_encoding_auroc.mean()),
                "lime_encoding_auroc_sd": float(
                    part.lime_encoding_auroc.std(ddof=0)
                ),
                "lime_encoding_auroc_min": float(part.lime_encoding_auroc.min()),
                "lime_encoding_auroc_max": float(part.lime_encoding_auroc.max()),
                "ccrc_better_risk_all_seeds": bool(
                    (part.ccrc_risk_rmse <= part.lime_risk_rmse).all()
                ),
                "ccrc_better_encoding_all_seeds": bool(
                    (part.ccrc_encoding_auroc >= part.lime_encoding_auroc).all()
                ),
                "ccrc_jointly_pareto_dominates_all_seeds": bool(
                    (
                        (part.ccrc_risk_rmse <= part.lime_risk_rmse)
                        & (part.ccrc_encoding_auroc >= part.lime_encoding_auroc)
                    ).all()
                ),
            }
        )
    return pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rows",
        type=Path,
        default=Path("outputs/limesegment_budget_curve/limesegment_budget_rows.csv"),
    )
    parser.add_argument(
        "--stability-rows",
        type=Path,
        default=Path(
            "outputs/limesegment_mask_stability/limesegment_budget_rows.csv"
        ),
    )
    parser.add_argument(
        "--spectral-run", type=Path, default=Path("outputs/strong_accept_ig_pilot_spectral")
    )
    parser.add_argument(
        "--spatial-run", type=Path, default=Path("outputs/strong_accept_ig_pilot_spatial_snr0")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/limesegment_budget_analysis")
    )
    parser.add_argument("--reference-budget", type=int, default=32)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = pd.read_csv(args.rows)
    source = {
        "spectral": pd.read_csv(args.spectral_run / "controlled_shortcut_runs.csv"),
        "spatial": pd.read_csv(args.spatial_run / "controlled_shortcut_runs.csv"),
    }
    setting_frame = evaluate_rows(rows, source, expected_per_encoding=216)
    budget_summary = summarize_settings(setting_frame)

    extra_stability = pd.read_csv(args.stability_rows)
    reference_seed = rows[
        rows.n_masks.eq(args.reference_budget)
        & rows.fold_id.isin([1, 5, 9])
    ].copy()
    stability_rows = pd.concat(
        [reference_seed, extra_stability], ignore_index=True
    ).drop_duplicates(
        [
            "shortcut_encoding",
            "model_id",
            "seed",
            "fold_id",
            "shortcut_probability",
            "mask_seed",
            "n_masks",
        ],
        keep="last",
    )
    expected_stability = 2 * 4 * 3 * 3 * 2 * 5
    if len(stability_rows) != expected_stability:
        raise AssertionError(
            f"Expected {expected_stability} stability rows, got {len(stability_rows)}."
        )
    stability = mask_seed_stability(stability_rows)
    stability_setting_frame = evaluate_rows(
        stability_rows, source, expected_per_encoding=72
    )
    stability_summary = summarize_settings(stability_setting_frame)

    reference = budget_summary[
        budget_summary.n_masks.eq(args.reference_budget)
    ].iloc[0]
    stability_reference = stability_summary[
        stability_summary.n_masks.eq(args.reference_budget)
    ].iloc[0]
    gate_passed = bool(
        reference.ccrc_jointly_pareto_dominates_all_seeds
        and stability_reference.ccrc_jointly_pareto_dominates_all_seeds
        and reference.ccrc_queries_per_trial
        < reference.total_queries_per_trial
    )
    setting_frame.to_csv(args.output_dir / "setting_results.csv", index=False)
    budget_summary.to_csv(args.output_dir / "budget_summary.csv", index=False)
    stability.to_csv(args.output_dir / "mask_seed_stability.csv", index=False)
    stability_rows.to_csv(
        args.output_dir / "stability_checkpoint_rows.csv", index=False
    )
    stability_setting_frame.to_csv(
        args.output_dir / "stability_setting_results.csv", index=False
    )
    stability_summary.to_csv(
        args.output_dir / "stability_performance_summary.csv", index=False
    )
    summary = {
        "comparison": (
            "CCRC-MI versus a matched-path LIMESegment-style surrogate that receives "
            "the same MuscleCF target and three final-view-matched control paths."
        ),
        "ccrc_queries_per_trial": 11,
        "budgets": budget_summary.to_dict(orient="records"),
        "stability_performance": stability_summary.to_dict(orient="records"),
        "mask_seed_stability": stability.to_dict(orient="records"),
        "reference_budget_masks_per_path": args.reference_budget,
        "gate": {
            "criterion": (
                "At the pre-existing 32-mask reference, CCRC-MI uses fewer queries and "
                "has no worse risk RMSE or encoding AUROC in the full benchmark and "
                "for every mask seed in the fixed fold subset."
            ),
            "passed": gate_passed,
        },
    }
    (args.output_dir / "protocol_and_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
