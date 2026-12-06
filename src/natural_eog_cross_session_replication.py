from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from natural_eog_validation import crossed_interval


METRICS = {
    "ccrc_pairwise_accuracy": 0.5,
    "gradient_directional_pairwise_accuracy": 0.5,
    "ccrc_minus_gradient": 0.0,
}


def block_summary(trials: pd.DataFrame) -> pd.DataFrame:
    strict = trials[trials.strict_energy_match.eq(1)].copy()
    keys = ["model_id", "seed", "fold_id", "test_subject", "session"]
    blocks = (
        strict.groupby(keys, as_index=False)[
            ["ccrc_pairwise_accuracy", "gradient_directional_pairwise_accuracy"]
        ]
        .mean()
    )
    blocks["ccrc_minus_gradient"] = (
        blocks.ccrc_pairwise_accuracy
        - blocks.gradient_directional_pairwise_accuracy
    )
    counts = strict.groupby(keys).size().rename("n_strict_trials").reset_index()
    return blocks.merge(counts, on=keys, validate="one_to_one")


def session_results(blocks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for session in sorted(blocks.session.unique()):
        part = blocks[blocks.session.eq(session)].copy()
        for index, (metric, null) in enumerate(METRICS.items()):
            mean, low, high = crossed_interval(
                part, metric, samples=10000, seed=20260720 + 100 * session + index
            )
            subject_values = part.groupby("fold_id")[metric].mean().to_numpy(float)
            centered = subject_values - null
            pvalue = (
                float(
                    wilcoxon(
                        centered,
                        alternative="greater",
                        zero_method="wilcox",
                    ).pvalue
                )
                if np.any(centered != 0)
                else 1.0
            )
            model_values = part.groupby("model_id")[metric].mean()
            rows.append(
                {
                    "session": int(session),
                    "metric": metric,
                    "null": null,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "subject_wilcoxon_p": pvalue,
                    "models_above_null": int((model_values > null).sum()),
                    "n_models": int(len(model_values)),
                    "n_blocks": int(len(part)),
                    "n_strict_trials": int(part.n_strict_trials.sum()),
                }
            )
    return pd.DataFrame(rows)


def cross_session_results(blocks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_session = (
        blocks.groupby(["model_id", "session"], as_index=False)[
            ["ccrc_pairwise_accuracy", "ccrc_minus_gradient"]
        ]
        .mean()
    )
    rank_rows = []
    rng = np.random.default_rng(20260720)
    for metric in ("ccrc_pairwise_accuracy", "ccrc_minus_gradient"):
        wide = model_session.pivot(index="model_id", columns="session", values=metric)
        rho = float(spearmanr(wide[0], wide[1]).statistic)
        draws = []
        values = wide.to_numpy(float)
        for _ in range(10000):
            index = rng.integers(0, len(values), size=len(values))
            draw = spearmanr(values[index, 0], values[index, 1]).statistic
            if np.isfinite(draw):
                draws.append(float(draw))
        rank_rows.append(
            {
                "metric": metric,
                "spearman_rho": rho,
                "bootstrap_ci95_low": float(np.quantile(draws, 0.025)),
                "bootstrap_ci95_high": float(np.quantile(draws, 0.975)),
                "n_models": int(len(wide)),
            }
        )

    paired = blocks.pivot(
        index=["model_id", "seed", "fold_id", "test_subject"],
        columns="session",
        values=["ccrc_pairwise_accuracy", "ccrc_minus_gradient"],
    )
    difference = paired.xs(1, axis=1, level="session") - paired.xs(
        0, axis=1, level="session"
    )
    difference = difference.reset_index()
    difference.columns.name = None
    difference = difference.rename(
        columns={
            "ccrc_pairwise_accuracy": "ccrc_session1_minus_session0",
            "ccrc_minus_gradient": "advantage_session1_minus_session0",
        }
    )
    return pd.DataFrame(rank_rows), difference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trial-csv",
        type=Path,
        default=Path(
            "outputs/natural_eog_method_comparison/method_comparison_trials.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/natural_eog_cross_session_replication"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    trials = pd.read_csv(args.trial_csv)
    blocks = block_summary(trials)
    sessions = session_results(blocks)
    ranks, paired_differences = cross_session_results(blocks)

    ccrc = sessions[sessions.metric.eq("ccrc_pairwise_accuracy")].sort_values(
        "session"
    )
    advantage = sessions[sessions.metric.eq("ccrc_minus_gradient")].sort_values(
        "session"
    )
    gate_passed = bool(
        ccrc.ci95_low.gt(0.5).all()
        and advantage.ci95_low.gt(0.0).all()
        and ccrc.models_above_null.ge(15).all()
        and advantage.models_above_null.ge(15).all()
    )

    blocks.to_csv(args.output_dir / "session_blocks.csv", index=False)
    sessions.to_csv(args.output_dir / "session_results.csv", index=False)
    ranks.to_csv(args.output_dir / "model_rank_replication.csv", index=False)
    paired_differences.to_csv(
        args.output_dir / "paired_session_differences.csv", index=False
    )
    summary = {
        "dataset": "BCIC2a / BNCI2014_001",
        "endpoint": (
            "Pairwise identification of the synchronous decoder-excluded EOG "
            "component against three energy-matched circular shifts."
        ),
        "replication_design": (
            "The primary endpoint is evaluated independently in the calibration "
            "and evaluation sessions with the same fixed operators and controls."
        ),
        "n_models": int(blocks.model_id.nunique()),
        "n_seeds": int(blocks.seed.nunique()),
        "n_subjects": int(blocks.fold_id.nunique()),
        "session_results": sessions.to_dict(orient="records"),
        "model_rank_replication": ranks.to_dict(orient="records"),
        "gate": {
            "criteria": [
                "CCRC pairwise-accuracy 95% CI lower bound > 0.5 in both sessions",
                "CCRC-minus-gradient 95% CI lower bound > 0 in both sessions",
                "at least 15/18 models above each null in both sessions",
            ],
            "passed": gate_passed,
        },
    }
    (args.output_dir / "protocol_and_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
