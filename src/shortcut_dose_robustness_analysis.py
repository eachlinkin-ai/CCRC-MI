from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


METHODS = {
    "shift_loss": "shortcut_ba_gap",
    "CCRC_AR_M": "AR_muscle_prob",
    "matched_control": "matched_muscle_control_response_prob",
    "max_probability_change": "muscle_max_probability_change",
    "IG_target_abs": "IG_target_abs",
    "IG_target_plus_A": ("IG_target_abs", "IG_A_abs"),
}


def parse_levels(value: str) -> np.ndarray:
    levels = np.asarray([float(item) for item in value.split(",")], dtype=float)
    if len(levels) < 3:
        raise ValueError("Dose robustness requires at least three exact q levels.")
    return np.sort(levels)


def select_levels(frame: pd.DataFrame, levels: np.ndarray) -> pd.DataFrame:
    q = frame.shortcut_probability.to_numpy(float)
    mask = np.isclose(q[:, None], levels[None, :]).any(axis=1)
    return frame[mask].copy()


def method_values(part: pd.DataFrame, definition: str | tuple[str, ...]) -> np.ndarray:
    if isinstance(definition, tuple):
        return part.loc[:, list(definition)].sum(axis=1).to_numpy(float)
    return part[definition].to_numpy(float)


def block_results(frame: pd.DataFrame, levels: np.ndarray, encoding: str) -> pd.DataFrame:
    rows = []
    keys = ["model_id", "seed", "fold_id"]
    for key, part in frame.groupby(keys, sort=True):
        part = part.sort_values("shortcut_probability")
        q = part.shortcut_probability.to_numpy(float)
        if len(part) != len(levels) or not np.allclose(q, levels):
            continue
        for method, definition in METHODS.items():
            if isinstance(definition, tuple):
                if any(column not in part for column in definition):
                    continue
                source_values = part.loc[:, list(definition)].to_numpy(float)
                if not np.isfinite(source_values).all():
                    continue
            elif definition not in part:
                continue
            values = method_values(part, definition)
            if not np.isfinite(values).all():
                continue
            slope = float(np.polyfit(q, values, deg=1)[0])
            rho = float(spearmanr(q, values).statistic)
            rows.append(
                {
                    "encoding": encoding,
                    "model_id": key[0],
                    "seed": int(key[1]),
                    "fold_id": int(key[2]),
                    "method": method,
                    "slope": slope,
                    "spearman_q": rho,
                    "positive_slope": slope > 0,
                    "strictly_increasing": bool(np.all(np.diff(values) > 0)),
                    "nondecreasing": bool(np.all(np.diff(values) >= 0)),
                    "value_q_low": float(values[0]),
                    "value_q_mid": float(values[1]),
                    "value_q_high": float(values[-1]),
                }
            )
    return pd.DataFrame(rows)


def summarize(blocks: pd.DataFrame) -> pd.DataFrame:
    if blocks.empty:
        return pd.DataFrame()
    return (
        blocks.groupby(["encoding", "method"], as_index=False)
        .agg(
            n_blocks=("slope", "size"),
            positive_slope_fraction=("positive_slope", "mean"),
            strictly_increasing_fraction=("strictly_increasing", "mean"),
            nondecreasing_fraction=("nondecreasing", "mean"),
            median_slope=("slope", "median"),
            median_spearman_q=("spearman_q", "median"),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spectral", type=Path, required=True)
    parser.add_argument("--spatial", type=Path, required=True)
    parser.add_argument("--levels", default="0.25,0.375,0.50")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    levels = parse_levels(args.levels)
    frames = []
    for encoding, path in (("spectral", args.spectral), ("spatial", args.spatial)):
        frame = select_levels(pd.read_csv(path), levels)
        frames.append(block_results(frame, levels, encoding))
    blocks = pd.concat(frames, ignore_index=True)
    summary = summarize(blocks)
    blocks.to_csv(args.output_dir / "dose_robustness_blocks.csv", index=False)
    summary.to_csv(args.output_dir / "dose_robustness_summary.csv", index=False)
    payload = {
        "exact_levels": levels.tolist(),
        "results": summary.to_dict(orient="records"),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
