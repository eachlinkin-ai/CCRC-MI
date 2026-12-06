from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax


VIEW_PREFIXES = {
    "base": "logit_base",
    "erd": "logit_task_cf",
    "cov": "logit_cov_task_cf",
    "joint": "logit_task_all_cf",
    "artifact": "logit_artifact_cf",
    "artifact_control": "logit_artifact_control",
    "erd_control": "logit_neg_band",
    "cov_control": "logit_neg_cov",
}


def logit_columns(frame: pd.DataFrame, prefix: str) -> list[str]:
    columns = []
    index = 0
    while f"{prefix}_{index}" in frame:
        columns.append(f"{prefix}_{index}")
        index += 1
    if len(columns) < 2:
        raise KeyError(f"Could not find class logits for {prefix}")
    return columns


def probabilities(frame: pd.DataFrame, prefix: str, temperature: np.ndarray) -> np.ndarray:
    logits = frame[logit_columns(frame, prefix)].to_numpy(float)
    return softmax(logits / np.maximum(temperature[:, None], 1e-6), axis=1)


def tv_distance(base: np.ndarray, view: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(base - view).sum(axis=1)


def response(base: np.ndarray, view: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tv = tv_distance(base, view)
    flip = (base.argmax(axis=1) != view.argmax(axis=1)).astype(float)
    return (tv + flip) / 2.0, tv, flip


def recompute(
    trial: pd.DataFrame,
    loso: pd.DataFrame,
    *,
    temperature_override: float | None = None,
) -> pd.DataFrame:
    temperatures = loso[["model_id", "fold_id", "temperature"]].drop_duplicates()
    frame = trial.merge(temperatures, on=["model_id", "fold_id"], how="left", validate="many_to_one")
    if frame["temperature"].isna().any():
        raise ValueError("Missing validation-fixed temperature for one or more trial rows")
    temp = frame["temperature"].to_numpy(float)
    if temperature_override is not None:
        temp = np.full_like(temp, float(temperature_override))
    probs = {name: probabilities(frame, prefix, temp) for name, prefix in VIEW_PREFIXES.items()}
    base = probs["base"]
    for name in VIEW_PREFIXES:
        if name == "base":
            continue
        r, tv, flip = response(base, probs[name])
        frame[f"response_{name}"] = r
        frame[f"tv_{name}"] = tv
        frame[f"flip_{name}"] = flip

    frame["erd_specificity"] = frame["response_erd"] - frame["response_erd_control"]
    frame["cov_specificity"] = frame["response_cov"] - frame["response_cov_control"]
    frame["task_specificity"] = (frame["erd_specificity"] + frame["cov_specificity"]) / 2.0
    frame["artifact_specificity"] = (
        frame["response_artifact"] - frame["response_artifact_control"]
    )
    frame["nuisance_sensitivity"] = (
        frame["response_erd_control"]
        + frame["response_cov_control"]
        + frame["response_artifact_control"]
    ) / 3.0

    joint_similarity = 1.0 - frame["tv_joint"].to_numpy(float)
    joint_same_class = 1.0 - frame["flip_joint"].to_numpy(float)
    task_strength = frame["task_evidence_strength_z01"].to_numpy(float)
    frame["shortcut_risk"] = (
        (joint_similarity + joint_same_class) / 2.0 * (1.0 - task_strength)
    )
    frame["task_specificity_deficit"] = np.maximum(-frame["task_specificity"], 0.0)
    frame["artifact_specificity_burden"] = np.maximum(frame["artifact_specificity"], 0.0)
    frame["audit_risk_fixed"] = (
        frame["task_specificity_deficit"]
        + frame["artifact_specificity_burden"]
        + frame["shortcut_risk"]
        + frame["nuisance_sensitivity"]
    ) / 4.0
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--trial-file", default="trial_risk_scores.csv")
    parser.add_argument("--loso-file", default="model_loso.csv")
    parser.add_argument("--output-file", default="distributional_trial_audit.csv")
    parser.add_argument("--temperature-override", type=float, default=None)
    args = parser.parse_args()
    trial = pd.read_csv(args.run_dir / args.trial_file, encoding="utf-8-sig")
    loso = pd.read_csv(args.run_dir / args.loso_file, encoding="utf-8-sig")
    frame = recompute(trial, loso, temperature_override=args.temperature_override)
    frame.to_csv(args.run_dir / args.output_file, index=False, encoding="utf-8-sig")
    print(args.run_dir / args.output_file)


if __name__ == "__main__":
    main()
