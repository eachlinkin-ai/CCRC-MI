from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

from audit_dataset import load_bcic2a_ordered, loso_split_subjects
from conditional_geometry_matching_analysis import control_views
from controlled_shortcut_validation import model_probabilities
from counterfactual_ops import remove_artifact_muscle_band
from explanation_audit_baselines import matched_integrated_gradients_coordinates
from shortcut_checkpoint_state_analysis import load_test_views
from train_audit_sota_loso import (
    ARCHITECTURE_MODEL_BUILDERS,
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    preprocess_epochs,
)


BASE = ["shortcut_probability", "consistent_ba", "temperature"]


def parse_ints(value: str) -> set[int]:
    return {int(item) for item in value.split(",") if item.strip()}


def parse_floats(value: str) -> np.ndarray:
    return np.asarray([float(item) for item in value.split(",") if item.strip()])


def exact_mask(values: pd.Series, levels: np.ndarray) -> np.ndarray:
    return np.isclose(values.to_numpy(float)[:, None], levels[None, :]).any(axis=1)


def compute_encoding(
    *,
    run_dir: Path,
    encoding: str,
    rows: pd.DataFrame,
    x_all: np.ndarray,
    bundle,
    sfreq: float,
    device: torch.device,
    steps: int,
    batch_size: int,
    eegdenoise_root: Path,
) -> pd.DataFrame:
    builders = {
        model_id: builder
        for _, (model_id, builder) in ARCHITECTURE_MODEL_BUILDERS.items()
    }
    cache: dict[tuple[int, int], np.ndarray] = {}
    output = []
    for record in rows.itertuples(index=False):
        checkpoint_path = Path(record.checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        key = (int(record.seed), int(record.fold_id))
        if key not in cache:
            split = loso_split_subjects(int(record.fold_id))
            test_mask = bundle.subject == split["test_subject"]
            cache[key] = load_test_views(
                checkpoint,
                encoding=encoding,
                clean_test=x_all[test_mask],
                y_test=bundle.y[test_mask],
                sfreq=sfreq,
                eegdenoise_root=eegdenoise_root,
            )
        x_test = cache[key]
        model = builders[str(record.model_id)](
            n_channels=x_test.shape[1], n_classes=4, n_times=x_test.shape[2]
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        target = remove_artifact_muscle_band(x_test, sfreq)
        controls = control_views(x_test, target)
        selected = np.load(
            run_dir
            / (
                f"geometry_selection_{encoding}_fullremoval_"
                f"seed_{int(record.seed)}_fold_{int(record.fold_id)}.npz"
            )
        )["muscle_selected"]
        matched = np.take_along_axis(controls, selected[:, :, None, None], axis=1)
        temperature = float(record.temperature)
        p_base = model_probabilities(model, x_test, device, temperature, batch_size)
        values = matched_integrated_gradients_coordinates(
            model,
            x_test,
            target,
            matched,
            p_base.argmax(axis=1),
            device=device,
            steps=steps,
            batch_size=batch_size,
            output_mode="probability",
            temperature=temperature,
        )
        output.append(
            {
                **record._asdict(),
                "encoding": encoding,
                "PIG_target_abs": values["IG_target_abs"],
                "PIG_A_abs": values["IG_A_abs"],
                "PIG_completeness_contrast": values[
                    "IG_logit_completeness_contrast"
                ],
                "PIG_seconds_per_trial": values["IG_seconds_per_trial"],
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return pd.DataFrame(output)


def loao_risk(frame: pd.DataFrame, additions: list[str]) -> float:
    prediction = np.zeros(len(frame), dtype=float)
    columns = BASE + additions
    for held_out in sorted(frame.model_id.unique()):
        test = frame.model_id.eq(held_out)
        train = ~test
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(frame.loc[train, columns], frame.loc[train, "shortcut_ba_gap"])
        prediction[test] = model.predict(frame.loc[test, columns])
    return float(np.sqrt(mean_squared_error(frame.shortcut_ba_gap, prediction)))


def loao_encoding(frame: pd.DataFrame, additions: list[str]) -> float:
    prediction = np.zeros(len(frame), dtype=float)
    columns = BASE + additions
    for held_out in sorted(frame.model_id.unique()):
        test = frame.model_id.eq(held_out)
        train = ~test
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
        )
        model.fit(frame.loc[train, columns], frame.loc[train, "spatial_encoding"])
        prediction[test] = model.predict_proba(frame.loc[test, columns])[:, 1]
    return float(roc_auc_score(frame.spatial_encoding, prediction))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spectral-dir", type=Path, required=True)
    parser.add_argument("--spatial-dir", type=Path, required=True)
    parser.add_argument("--seeds", default="2026")
    parser.add_argument("--folds", default="1,5,9")
    parser.add_argument("--levels", default="0.25,0.50")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--eegdenoise-root", type=Path, default=ROOT / "external/EEGdenoiseNet"
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds, folds, levels = parse_ints(args.seeds), parse_ints(args.folds), parse_floats(args.levels)
    profile = PREPROCESSING_PROFILES["mi_sota_car_250"]
    bundle = load_bcic2a_ordered(
        LOCAL_MOABB_ROOT, tmin=float(profile["tmin"]), tmax=float(profile["tmax"])
    )
    x_all, sfreq = preprocess_epochs(
        bundle.x,
        bundle.sfreq,
        target_sfreq=float(profile["sfreq"]),
        low_cut=float(profile["low_cut"]),
        high_cut=float(profile["high_cut"]),
        apply_filter=False,
        rereference=str(profile["rereference"]),
    )
    frames = []
    for encoding, run_dir in (("spectral", args.spectral_dir), ("spatial", args.spatial_dir)):
        rows = pd.read_csv(run_dir / "controlled_shortcut_runs.csv")
        rows = rows[
            rows.seed.isin(seeds)
            & rows.fold_id.isin(folds)
            & exact_mask(rows.shortcut_probability, levels)
        ].copy()
        frames.append(
            compute_encoding(
                run_dir=run_dir,
                encoding=encoding,
                rows=rows,
                x_all=x_all,
                bundle=bundle,
                sfreq=sfreq,
                device=torch.device(args.device),
                steps=args.steps,
                batch_size=args.batch_size,
                eegdenoise_root=args.eegdenoise_root,
            )
        )
    runs = pd.concat(frames, ignore_index=True)
    risk_rows = []
    for encoding, part in runs.groupby("encoding"):
        risk_rows.append(
            {
                "encoding": encoding,
                "ccrc_AR_M_rmse": loao_risk(part, ["AR_muscle_prob"]),
                "logit_IG_rmse": loao_risk(part, ["IG_target_abs", "IG_A_abs"]),
                "probability_IG_rmse": loao_risk(part, ["PIG_target_abs", "PIG_A_abs"]),
            }
        )
    encoding_frame = runs.assign(
        spatial_encoding=runs.encoding.eq("spatial").astype(int)
    )
    encoding_result = {
        "ccrc_joint_auroc": loao_encoding(
            encoding_frame, ["AR_muscle_prob", "A_muscle_prob"]
        ),
        "logit_IG_auroc": loao_encoding(
            encoding_frame, ["IG_target_abs", "IG_A_abs"]
        ),
        "probability_IG_auroc": loao_encoding(
            encoding_frame, ["PIG_target_abs", "PIG_A_abs"]
        ),
    }
    correlations = []
    for left, right in (
        ("IG_target_abs", "PIG_target_abs"),
        ("IG_A_abs", "PIG_A_abs"),
    ):
        correlations.append(
            {
                "logit_coordinate": left,
                "probability_coordinate": right,
                "spearman": float(spearmanr(runs[left], runs[right]).statistic),
            }
        )
    risk = pd.DataFrame(risk_rows)
    corr = pd.DataFrame(correlations)
    runs.to_csv(args.output_dir / "probability_ig_runs.csv", index=False)
    risk.to_csv(args.output_dir / "probability_ig_risk.csv", index=False)
    corr.to_csv(args.output_dir / "probability_ig_correlations.csv", index=False)
    payload = {
        "seeds": sorted(seeds),
        "folds": sorted(folds),
        "levels": levels.tolist(),
        "risk": risk.to_dict(orient="records"),
        "encoding": encoding_result,
        "coordinate_correlations": corr.to_dict(orient="records"),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
