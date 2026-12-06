from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr

from distributional_audit_recompute import VIEW_PREFIXES, logit_columns


def distance(base: np.ndarray, view: np.ndarray, metric: str) -> np.ndarray:
    if metric == "total_variation":
        return 0.5 * np.abs(base - view).sum(axis=1)
    if metric == "hellinger":
        return np.sqrt(0.5 * ((np.sqrt(base) - np.sqrt(view)) ** 2).sum(axis=1))
    if metric == "jensen_shannon":
        midpoint = np.maximum((base + view) / 2.0, 1e-12)
        base_safe = np.maximum(base, 1e-12)
        view_safe = np.maximum(view, 1e-12)
        divergence = 0.5 * (
            (base_safe * np.log(base_safe / midpoint)).sum(axis=1)
            + (view_safe * np.log(view_safe / midpoint)).sum(axis=1)
        )
        return np.sqrt(np.maximum(divergence, 0.0) / np.log(2.0))
    if metric == "normalized_logit":
        base_centered = base - base.mean(axis=1, keepdims=True)
        view_centered = view - view.mean(axis=1, keepdims=True)
        base_unit = base_centered / np.maximum(
            np.linalg.norm(base_centered, axis=1, keepdims=True), 1e-12
        )
        view_unit = view_centered / np.maximum(
            np.linalg.norm(view_centered, axis=1, keepdims=True), 1e-12
        )
        return np.linalg.norm(base_unit - view_unit, axis=1) / 2.0
    raise ValueError(metric)


def coordinates(
    trial: pd.DataFrame,
    loso: pd.DataFrame,
    *,
    metric: str,
    calibrated: bool,
    include_distance: bool,
    temperature_multiplier: float = 1.0,
) -> pd.DataFrame:
    temp = trial.merge(
        loso[["model_id", "fold_id", "temperature"]].drop_duplicates(),
        on=["model_id", "fold_id"],
        validate="many_to_one",
    )["temperature"].to_numpy(float)
    if not calibrated:
        temp = np.ones_like(temp)
    else:
        temp = temp * temperature_multiplier
    probs = {}
    logits_by_view = {}
    for name in ["base", "erd", "erd_control", "cov", "cov_control", "artifact", "artifact_control"]:
        logits = trial[logit_columns(trial, VIEW_PREFIXES[name])].to_numpy(float)
        logits_by_view[name] = logits
        probs[name] = softmax(logits / np.maximum(temp[:, None], 1e-6), axis=1)
    base_pred = probs["base"].argmax(axis=1)
    responses = {}
    for name in ["erd", "erd_control", "cov", "cov_control", "artifact", "artifact_control"]:
        flip = (base_pred != probs[name].argmax(axis=1)).astype(float)
        if include_distance:
            if metric == "normalized_logit":
                responses[name] = distance(
                    logits_by_view["base"], logits_by_view[name], metric
                )
            else:
                responses[name] = distance(probs["base"], probs[name], metric)
        else:
            responses[name] = flip
    values = pd.DataFrame({
        "T": (responses["erd"] + responses["cov"]) / 2.0,
        "A": np.abs(responses["artifact"] - responses["artifact_control"]),
        "model_id": trial["model_id"].to_numpy(),
    })
    return values.groupby("model_id")[["T", "A"]].mean()


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, bins: int = 15
) -> float:
    confidence = probabilities.max(axis=1)
    correctness = probabilities.argmax(axis=1).eq(labels) if isinstance(labels, pd.Series) else probabilities.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            value += selected.mean() * abs(
                correctness[selected].mean() - confidence[selected].mean()
            )
    return float(value)


def calibration_summary(trial: pd.DataFrame, loso: pd.DataFrame) -> pd.DataFrame:
    merged = trial.merge(
        loso[["model_id", "fold_id", "temperature"]].drop_duplicates(),
        on=["model_id", "fold_id"],
        validate="many_to_one",
    )
    base_logits = merged[logit_columns(merged, VIEW_PREFIXES["base"])].to_numpy(float)
    labels = merged["label"].to_numpy(int)
    rows = []
    for model_id, index in merged.groupby("model_id", sort=True).groups.items():
        selected = np.asarray(list(index), dtype=int)
        for setting, temperatures in (
            ("uncalibrated", np.ones(len(selected))),
            ("validation_temperature", merged.loc[selected, "temperature"].to_numpy(float)),
        ):
            probabilities = softmax(
                base_logits[selected] / np.maximum(temperatures[:, None], 1e-6), axis=1
            )
            true_probability = np.maximum(
                probabilities[np.arange(len(selected)), labels[selected]], 1e-12
            )
            rows.append(
                {
                    "model_id": model_id,
                    "setting": setting,
                    "ece_15bin": expected_calibration_error(
                        probabilities, labels[selected], bins=15
                    ),
                    "nll": float(-np.log(true_probability).mean()),
                    "median_temperature": float(np.median(temperatures)),
                    "n_trials": len(selected),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    trial = pd.read_csv(args.run_dir / "trial_risk_scores.csv", encoding="utf-8-sig")
    loso = pd.read_csv(args.run_dir / "model_loso.csv", encoding="utf-8-sig")
    base = coordinates(
        trial, loso, metric="total_variation", calibrated=True, include_distance=True
    )
    rows = []
    settings = [
        ("uncalibrated_total_variation", "total_variation", False, True, 1.0),
        ("temperature_x0.75", "total_variation", True, True, 0.75),
        ("temperature_x1.25", "total_variation", True, True, 1.25),
        ("calibrated_jensen_shannon", "jensen_shannon", True, True, 1.0),
        ("calibrated_hellinger", "hellinger", True, True, 1.0),
        ("normalized_logit_distance", "normalized_logit", True, True, 1.0),
    ]
    for name, metric, calibrated, include_distance, temperature_multiplier in settings:
        alt = coordinates(
            trial,
            loso,
            metric=metric,
            calibrated=calibrated,
            include_distance=include_distance,
            temperature_multiplier=temperature_multiplier,
        )
        common = base.index.intersection(alt.index)
        row = {"response_variant": name}
        for coordinate in ["T", "A"]:
            result = spearmanr(base.loc[common, coordinate], alt.loc[common, coordinate])
            row[f"spearman_rho_for_{coordinate}_rank"] = float(result.statistic)
            row[f"{coordinate}_p_value"] = float(result.pvalue)
        rows.append(row)
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(
        args.run_dir / "distributional_response_sensitivity.csv", index=False
    )
    calibration = calibration_summary(trial, loso)
    calibration.to_csv(args.run_dir / "calibration_summary.csv", index=False)
    print(sensitivity.to_string(index=False))
    print(calibration.groupby("setting")[["ece_15bin", "nll"]].mean().to_string())


if __name__ == "__main__":
    main()
