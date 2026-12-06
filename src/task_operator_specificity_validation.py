from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import CH_NAMES, MOTOR_IDX, load_bcic2a_ordered, loso_split_subjects
from audit_second_order_from_checkpoints import _load_model
from counterfactual_ops import bandpass_epochs
from frequency_aligned_artifact_validation import DEFAULT_RUNS
from risk_features import probs_from_logits
from spatial_nulls import coordinates
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    apply_train_zscore,
    collect_logits,
    preprocess_epochs,
    select_temperature,
)


DOSES = (0.25, 0.50, 0.75, 1.00)


def probability_distance(base: np.ndarray, view: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(base - view).sum(axis=1)


def common_response(base: np.ndarray, view: np.ndarray) -> np.ndarray:
    flip = base.argmax(axis=1) != view.argmax(axis=1)
    return 0.5 * (probability_distance(base, view) + flip.astype(float))


def source_view(
    x: np.ndarray,
    labels: np.ndarray,
    trial_order: np.ndarray,
    sfreq: float,
    dose: float,
    condition: str,
) -> np.ndarray:
    out = x.copy()
    start = int(round(2.0 * sfreq))
    n_times = x.shape[-1] - start
    time_axis = np.arange(n_times, dtype=float) / sfreq
    taper = np.sin(np.linspace(0.0, np.pi, n_times, dtype=float)) ** 2
    xyz = coordinates()
    sigma = 0.045
    if condition == "task_aligned":
        centers = {0: CH_NAMES.index("C4"), 1: CH_NAMES.index("C3")}
        frequencies = (10.0, 20.0)
    elif condition == "wrong_location":
        centers = {0: CH_NAMES.index("P2"), 1: CH_NAMES.index("P1")}
        frequencies = (10.0, 20.0)
    elif condition == "wrong_frequency":
        centers = {0: CH_NAMES.index("C4"), 1: CH_NAMES.index("C3")}
        frequencies = (5.0, 7.0)
    else:
        raise ValueError(condition)
    amplitude = np.sqrt(np.mean(x**2, axis=(1, 2)))
    for index in range(len(x)):
        center = centers[int(labels[index])]
        distance = np.linalg.norm(xyz - xyz[center], axis=1)
        spatial = np.exp(-(distance**2) / (2.0 * sigma**2))
        spatial /= spatial.max()
        phase = 2.0 * np.pi * ((int(trial_order[index]) * 0.61803398875) % 1.0)
        waveform = np.sin(2.0 * np.pi * frequencies[0] * time_axis + phase)
        waveform += 0.5 * np.sin(
            2.0 * np.pi * frequencies[1] * time_axis + 0.5 * phase
        )
        waveform *= taper
        waveform /= np.sqrt(np.mean(waveform**2)) + 1e-8
        out[index, :, start:] += (
            float(dose) * amplitude[index] * spatial[:, None] * waveform[None, :]
        )
    return out.astype(np.float32, copy=False)


def checkpoint_for(
    seed: int,
    model_id: str,
    fold_id: int,
    base_runs: dict[int, Path],
    overrides: dict[int, Path],
) -> Path:
    checkpoint = base_runs[seed] / "checkpoints" / model_id / f"fold_{fold_id}.pt"
    if seed in overrides:
        candidate = (
            overrides[seed] / "checkpoints" / model_id / f"fold_{fold_id}.pt"
        )
        if candidate.exists():
            checkpoint = candidate
    return checkpoint


def bootstrap_rho_difference(
    coordinate: np.ndarray,
    positive: np.ndarray,
    control: np.ndarray,
    *,
    seed: int,
    samples: int = 10000,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        index = rng.integers(0, len(coordinate), len(coordinate))
        left = spearmanr(coordinate[index], positive[index]).statistic
        right = spearmanr(coordinate[index], control[index]).statistic
        if np.isfinite(left) and np.isfinite(right):
            values.append(float(left - right))
    observed = float(
        spearmanr(coordinate, positive).statistic
        - spearmanr(coordinate, control).statistic
    )
    low, high = np.quantile(values, [0.025, 0.975])
    return observed, float(low), float(high)


def summarize(
    doses: pd.DataFrame,
    baselines: pd.DataFrame,
    coordinates_frame: pd.DataFrame,
    output_dir: Path,
) -> dict:
    units = []
    for keys, part in doses.groupby(["seed", "model_id", "fold_id", "condition"]):
        part = part.sort_values("dose")
        units.append(
            {
                "seed": keys[0],
                "model_id": keys[1],
                "fold_id": keys[2],
                "condition": keys[3],
                "probability_slope": float(
                    np.polyfit(part.dose, part.probability_distance, 1)[0]
                ),
                "common_slope": float(
                    np.polyfit(part.dose, part.common_response, 1)[0]
                ),
                "dose_rho": float(
                    spearmanr(part.dose, part.probability_distance).statistic
                ),
                "monotonic": bool(
                    np.all(np.diff(part.probability_distance.to_numpy()) >= -1e-10)
                ),
            }
        )
    units = pd.DataFrame(units)
    source_model = units.groupby(
        ["model_id", "condition"], as_index=False
    ).agg(
        probability_slope=("probability_slope", "mean"),
        common_slope=("common_slope", "mean"),
        monotonic_blocks=("monotonic", "sum"),
    )
    source_wide = source_model.pivot(
        index="model_id", columns="condition", values="probability_slope"
    )
    coordinate_model = coordinates_frame.groupby("model_id", as_index=True).agg(
        TD=("TD", "mean"), TD_prob=("TD_prob", "mean")
    )
    baseline_model = baselines.groupby("model_id", as_index=True).agg(
        global_band=("global_band_probability", "mean"),
        motor_channel=("motor_channel_probability", "mean"),
    )
    model = coordinate_model.join(baseline_model).join(source_wide)
    model.to_csv(output_dir / "task_specificity_model_summary.csv")

    association_rows = []
    for coordinate in ["TD_prob", "TD", "global_band", "motor_channel"]:
        for condition in ["task_aligned", "wrong_location", "wrong_frequency"]:
            result = spearmanr(model[coordinate], model[condition])
            association_rows.append(
                {
                    "coordinate": coordinate,
                    "source_condition": condition,
                    "n_models": len(model),
                    "rho": float(result.statistic),
                    "p_value": float(result.pvalue),
                }
            )
    association = pd.DataFrame(association_rows)
    association.to_csv(output_dir / "task_specificity_associations.csv", index=False)

    difference_rows = []
    for coordinate_index, coordinate in enumerate(
        ["TD_prob", "global_band", "motor_channel"]
    ):
        for control_index, condition in enumerate(
            ["wrong_location", "wrong_frequency"]
        ):
            observed, low, high = bootstrap_rho_difference(
                model[coordinate].to_numpy(float),
                model.task_aligned.to_numpy(float),
                model[condition].to_numpy(float),
                seed=20260714 + 10 * coordinate_index + control_index,
            )
            difference_rows.append(
                {
                    "coordinate": coordinate,
                    "control_condition": condition,
                    "rho_difference": observed,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    difference = pd.DataFrame(difference_rows)
    difference.to_csv(
        output_dir / "task_specificity_rho_differences.csv", index=False
    )
    units.to_csv(output_dir / "task_specificity_units.csv", index=False)
    summary = {
        "n_models": int(model.shape[0]),
        "n_seed_model_folds": int(
            units.groupby(["seed", "model_id", "fold_id"]).ngroups
        ),
        "doses": list(DOSES),
        "n_source_model_trial_evaluations": int(doses.n_trials.sum()),
        "n_baseline_model_trial_evaluations": int(2 * baselines.n_trials.sum()),
        "associations": association_rows,
        "rho_differences": difference_rows,
        "monotonic_blocks": {
            condition: int(part.monotonic.sum())
            for condition, part in units.groupby("condition")
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coordinates_frame = pd.read_csv(args.coordinate_folds)
    model_ids = sorted(coordinates_frame.model_id.unique())
    folds = [int(value) for value in args.folds.split(",")]
    seeds = [int(value) for value in args.seeds.split(",")]
    base_runs = dict(DEFAULT_RUNS)
    for item in args.checkpoint_runs:
        seed_text, path_text = item.split("=", 1)
        base_runs[int(seed_text)] = Path(path_text)
    overrides = {}
    for item in args.checkpoint_overrides:
        seed_text, path_text = item.split("=", 1)
        overrides[int(seed_text)] = Path(path_text)

    profile = PREPROCESSING_PROFILES["mi_sota_car_250"]
    bundle = load_bcic2a_ordered(
        LOCAL_MOABB_ROOT, tmin=profile["tmin"], tmax=profile["tmax"]
    )
    x_all, sfreq = preprocess_epochs(
        bundle.x,
        bundle.sfreq,
        target_sfreq=profile["sfreq"],
        low_cut=profile["low_cut"],
        high_cut=profile["high_cut"],
        apply_filter=False,
        rereference=profile["rereference"],
    )
    device = torch.device(args.device)
    dose_partial = args.output_dir / "task_specificity_doses.partial.csv"
    baseline_partial = args.output_dir / "task_specificity_baselines.partial.csv"
    if args.resume and dose_partial.exists() and baseline_partial.exists():
        rows = pd.read_csv(dose_partial).to_dict(orient="records")
        baseline_rows = pd.read_csv(baseline_partial).to_dict(orient="records")
    else:
        rows, baseline_rows = [], []
    completed = {
        (int(row["seed"]), str(row["model_id"]), int(row["fold_id"]))
        for row in baseline_rows
    }
    for seed in seeds:
        for fold_id in folds:
            split = loso_split_subjects(fold_id)
            train = np.isin(bundle.subject, split["train_subjects"])
            val = bundle.subject == split["val_subject"]
            test = bundle.subject == split["test_subject"]
            _, x_val, x_test = apply_train_zscore(
                x_all[train], x_all[val], x_all[test]
            )
            y_val, y_test = bundle.y[val], bundle.y[test]
            hand = np.isin(y_test, [0, 1])
            x_hand = x_test[hand]
            y_hand = y_test[hand]
            order = bundle.trial_order[test][hand]
            source_views = {
                (condition, dose): source_view(
                    x_hand, y_hand, order, sfreq, dose, condition
                )
                for condition in [
                    "task_aligned",
                    "wrong_location",
                    "wrong_frequency",
                ]
                for dose in DOSES
            }
            task_band = bandpass_epochs(x_hand, sfreq, 8.0, 30.0)
            global_view = (x_hand - task_band).astype(np.float32, copy=False)
            channel_view = x_hand.copy()
            channel_view[:, MOTOR_IDX, :] = 0.0
            for model_id in model_ids:
                key = (seed, model_id, fold_id)
                if key in completed:
                    print(f"[task-specificity] skip {key}", flush=True)
                    continue
                checkpoint = checkpoint_for(
                    seed, model_id, fold_id, base_runs, overrides
                )
                canonical, model, _ = _load_model(
                    model_id,
                    checkpoint,
                    x_test.shape[1],
                    x_test.shape[2],
                    device,
                )
                temperature = select_temperature(
                    collect_logits(model, x_val, device, batch_size=args.batch_size),
                    y_val,
                )
                base = probs_from_logits(
                    collect_logits(
                        model, x_hand, device, batch_size=args.batch_size
                    ),
                    temperature,
                )
                for (condition, dose), view in source_views.items():
                    probability = probs_from_logits(
                        collect_logits(
                            model, view, device, batch_size=args.batch_size
                        ),
                        temperature,
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "model_id": canonical,
                            "fold_id": fold_id,
                            "condition": condition,
                            "dose": dose,
                            "n_trials": int(len(x_hand)),
                            "probability_distance": float(
                                probability_distance(base, probability).mean()
                            ),
                            "common_response": float(
                                common_response(base, probability).mean()
                            ),
                        }
                    )
                p_global = probs_from_logits(
                    collect_logits(
                        model, global_view, device, batch_size=args.batch_size
                    ),
                    temperature,
                )
                p_channel = probs_from_logits(
                    collect_logits(
                        model, channel_view, device, batch_size=args.batch_size
                    ),
                    temperature,
                )
                baseline_rows.append(
                    {
                        "seed": seed,
                        "model_id": canonical,
                        "fold_id": fold_id,
                        "n_trials": int(len(x_hand)),
                        "global_band_probability": float(
                            probability_distance(base, p_global).mean()
                        ),
                        "motor_channel_probability": float(
                            probability_distance(base, p_channel).mean()
                        ),
                    }
                )
                completed.add((seed, canonical, fold_id))
                pd.DataFrame(rows).to_csv(dose_partial, index=False)
                pd.DataFrame(baseline_rows).to_csv(
                    baseline_partial, index=False
                )
                print(
                    f"[task-specificity] seed={seed} fold={fold_id} {canonical}",
                    flush=True,
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    doses = pd.DataFrame(rows)
    baselines = pd.DataFrame(baseline_rows)
    doses.to_csv(args.output_dir / "task_specificity_doses.csv", index=False)
    baselines.to_csv(args.output_dir / "task_specificity_baselines.csv", index=False)
    summarize(doses, baselines, coordinates_frame, args.output_dir)
    (args.output_dir / "protocol.json").write_text(
        json.dumps(
            {
                "dataset": "BCIC2a",
                "doses": list(DOSES),
                "task_aligned": "10/20 Hz over contralateral C4/C3",
                "wrong_location": "10/20 Hz over contralateral P2/P1",
                "wrong_frequency": "5/7 Hz over contralateral C4/C3",
                "response_for_construct_tests": "probability distance without hard prediction flip",
                "checkpoint_overrides": {
                    str(seed): str(path) for seed, path in overrides.items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return args.output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/task_operator_specificity_validation",
    )
    parser.add_argument(
        "--coordinate-folds",
        type=Path,
        default=ROOT
        / "outputs/frequency_aligned_artifact_validation/frequency_aligned_coordinate_folds.csv",
    )
    parser.add_argument("--checkpoint-runs", action="append", default=[])
    parser.add_argument("--checkpoint-overrides", action="append", default=[])
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    print(run(args))


if __name__ == "__main__":
    main()
