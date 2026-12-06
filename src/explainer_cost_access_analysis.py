from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


AUDITED_MODELS = ("EEGNet", "FBCNet", "EEGConformer", "AGTCNet")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize measured CCRC/IG cost and explainer access assumptions."
    )
    parser.add_argument("--spectral", required=True, type=Path)
    parser.add_argument("--spatial", required=True, type=Path)
    parser.add_argument("--ccrc-runtime", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def median_iqr(values: pd.Series) -> tuple[float, float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size == 0:
        return np.nan, np.nan, np.nan
    return (
        float(np.median(clean)),
        float(np.quantile(clean, 0.25)),
        float(np.quantile(clean, 0.75)),
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runs = pd.concat(
        [
            pd.read_csv(args.spectral).assign(shortcut_encoding="spectral"),
            pd.read_csv(args.spatial).assign(shortcut_encoding="spatial"),
        ],
        ignore_index=True,
    )
    runtime = pd.read_csv(args.ccrc_runtime)
    runtime = runtime[runtime["model_id"].isin(AUDITED_MODELS)].copy()

    ig_med, ig_q1, ig_q3 = median_iqr(runs["IG_seconds_per_trial"] * 1000.0)
    ccrc_med, ccrc_q1, ccrc_q3 = median_iqr(runtime["latency_median_ms"])
    ig_steps = int(pd.to_numeric(runs["IG_steps"], errors="coerce").dropna().median())
    ig_paths = int(
        pd.to_numeric(runs["IG_paths_per_trial"], errors="coerce").dropna().median()
    )
    ccrc_views = int(
        pd.to_numeric(runtime["decoder_views_per_trial"], errors="coerce")
        .dropna()
        .median()
    )

    cost_rows = [
        {
            "method": "CCRC-MI",
            "measured_scope": "11 current-trial counterfactual views in one batch",
            "median_ms_per_trial": ccrc_med,
            "iqr_low_ms": ccrc_q1,
            "iqr_high_ms": ccrc_q3,
            "decoder_views_or_gradient_steps": ccrc_views,
            "n_result_rows": int(len(runtime)),
        },
        {
            "method": "Integrated Gradients",
            "measured_scope": f"{ig_paths} paths x {ig_steps} integration steps",
            "median_ms_per_trial": ig_med,
            "iqr_low_ms": ig_q1,
            "iqr_high_ms": ig_q3,
            "decoder_views_or_gradient_steps": ig_paths * ig_steps,
            "n_result_rows": int(runs["IG_seconds_per_trial"].notna().sum()),
        },
    ]
    cost = pd.DataFrame(cost_rows)
    cost["latency_ratio_to_ccrc"] = cost["median_ms_per_trial"] / ccrc_med
    cost.to_csv(args.output_dir / "measured_runtime_comparison.csv", index=False)

    access = pd.DataFrame(
        [
            {
                "method": "CCRC-MI",
                "decoder_access": "probability queries",
                "extra_training": "none",
                "official_implementation_plug_compatible": "yes",
                "same_endpoint_numeric_comparison": "yes",
                "reason_if_not_ranked": "",
            },
            {
                "method": "Integrated Gradients",
                "decoder_access": "input gradients and logits",
                "extra_training": "none",
                "official_implementation_plug_compatible": "yes, if differentiable",
                "same_endpoint_numeric_comparison": "yes",
                "reason_if_not_ranked": "",
            },
            {
                "method": "FIT (official)",
                "decoder_access": "predictive distributions on time prefixes",
                "extra_training": "conditional feature generator",
                "official_implementation_plug_compatible": "no; custom adapter required",
                "same_endpoint_numeric_comparison": "no",
                "reason_if_not_ranked": (
                    "Official implementation sends truncated prefixes to the predictor; "
                    "the audited EEG decoders require the full fixed window. A custom "
                    "wrapper and source-trained generator would constitute an adaptation."
                ),
            },
            {
                "method": "TimeX++ (official)",
                "decoder_access": "method-owned encoder embeddings and predictions",
                "extra_training": "encoder, mask generator, and consistency modules",
                "official_implementation_plug_compatible": "no; method adaptation required",
                "same_endpoint_numeric_comparison": "no",
                "reason_if_not_ranked": (
                    "Official mask generation and consistency losses depend on the "
                    "method-owned encoder interface, which the heterogeneous checkpoints lack; "
                    "replacing that interface would change the evaluated method."
                ),
            },
        ]
    )
    access.to_csv(args.output_dir / "method_access_assumptions.csv", index=False)

    summary = {
        "ccrc_median_ms_per_trial": ccrc_med,
        "ig_median_ms_per_trial": ig_med,
        "ig_to_ccrc_latency_ratio": float(ig_med / ccrc_med),
        "ccrc_decoder_views_per_trial": ccrc_views,
        "ig_paths_per_trial": ig_paths,
        "ig_steps_per_path": ig_steps,
        "numeric_ranking_policy": (
            "Only methods that operate on the same frozen checkpoint and test trial under "
            "their documented access assumptions are numerically ranked."
        ),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
