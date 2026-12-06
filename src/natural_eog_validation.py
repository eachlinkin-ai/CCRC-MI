from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import CH_NAMES, load_bcic2a_ordered, loso_split_subjects
from audit_second_order_from_checkpoints import _load_model
from counterfactual_ops import bandpass_epochs, remove_artifact_low_frequency
from frequency_aligned_artifact_validation import DEFAULT_RUNS, model_probabilities
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    collect_logits,
    preprocess_epochs,
    select_temperature,
)


def robust_z(values: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float64)
    keys = np.column_stack(groups)
    for key in np.unique(keys, axis=0):
        mask = np.all(keys == key, axis=1)
        part = values[mask]
        median = float(np.median(part))
        scale = 1.4826 * float(np.median(np.abs(part - median)))
        out[mask] = (part - median) / max(scale, 1e-8)
    return out


def high_quantile_mask(
    values: np.ndarray,
    groups: list[np.ndarray],
    quantile: float,
) -> np.ndarray:
    out = np.zeros(len(values), dtype=bool)
    keys = np.column_stack(groups)
    for key in np.unique(keys, axis=0):
        mask = np.all(keys == key, axis=1)
        threshold = float(np.quantile(values[mask], quantile))
        out[mask] = values[mask] >= threshold
    return out


def load_natural_eog(
    data_root: Path,
    *,
    tmin: float,
    tmax: float,
) -> pd.DataFrame:
    mat_dir = data_root / "MNE-bnci-data" / "~bci" / "database" / "001-2014"
    rows: list[dict[str, object]] = []
    global_order = 0
    fs_seen: list[float] = []
    eog_epochs: list[np.ndarray] = []

    for subject in range(1, 10):
        subject_trial_order = 0
        for code in ("T", "E"):
            session = 0 if code == "T" else 1
            mat = loadmat(mat_dir / f"A{subject:02d}{code}.mat", squeeze_me=True)
            for run_id, run in enumerate(np.ravel(mat["data"])):
                x_raw = np.asarray(
                    run["X"].item() if run["X"].shape == () else run["X"]
                )
                y_raw = np.asarray(
                    run["y"].item() if run["y"].shape == () else run["y"]
                ).astype(int)
                trial_raw = np.asarray(
                    run["trial"].item()
                    if run["trial"].shape == ()
                    else run["trial"]
                ).astype(int)
                artifact_raw = np.asarray(
                    run["artifacts"].item()
                    if run["artifacts"].shape == ()
                    else run["artifacts"]
                ).astype(int)
                fs = float(run["fs"].item() if run["fs"].shape == () else run["fs"])
                fs_seen.append(fs)
                if y_raw.ndim == 0 or len(y_raw) == 0:
                    continue
                if x_raw.shape[1] < 25:
                    raise RuntimeError(
                        f"Expected 22 EEG + 3 EOG channels, got {x_raw.shape[1]}"
                    )
                start_offset = int(round(tmin * fs))
                end_offset = int(round(tmax * fs))
                n_samples = end_offset - start_offset
                for onset, label, artifact in zip(
                    trial_raw, y_raw, artifact_raw, strict=True
                ):
                    start = int(onset) + start_offset
                    end = int(onset) + end_offset
                    if start < 0 or end > len(x_raw):
                        continue
                    epoch = x_raw[start:end, 22:25].T.astype(
                        np.float32, copy=False
                    )
                    if epoch.shape[-1] != n_samples:
                        continue
                    eog_epochs.append(epoch)
                    rows.append(
                        {
                            "trial_order": global_order,
                            "subject_trial_order": subject_trial_order,
                            "subject": subject,
                            "session": session,
                            "run": run_id,
                            "onset": int(onset),
                            "label": int(label) - 1,
                            "official_artifact": int(artifact),
                        }
                    )
                    global_order += 1
                    subject_trial_order += 1

    fs_unique = sorted(set(round(value, 6) for value in fs_seen))
    if len(fs_unique) != 1:
        raise RuntimeError(f"Expected one sampling rate, got {fs_unique}")
    sfreq = float(fs_unique[0])
    eog = np.stack(eog_epochs)
    low = bandpass_epochs(eog, sfreq, 0.5, 4.0).astype(np.float64)
    bipolar = np.stack(
        [low[:, 0] - low[:, 1], low[:, 0] - low[:, 2], low[:, 1] - low[:, 2]],
        axis=1,
    )
    rms = np.sqrt(np.mean(bipolar**2, axis=(1, 2)))
    log_rms = np.log(rms + 1e-12)

    frame = pd.DataFrame(rows)
    frame["eog_low_rms"] = rms
    frame["eog_low_log_rms"] = log_rms
    groups = [frame.subject.to_numpy(), frame.session.to_numpy()]
    frame["eog_strength_z"] = robust_z(log_rms, groups)
    frame["high_eog"] = high_quantile_mask(log_rms, groups, 0.80).astype(int)
    return frame


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or np.unique(x[valid]).size < 2 or np.unique(y[valid]).size < 2:
        return float("nan")
    return float(spearmanr(x[valid], y[valid]).statistic)


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    valid = np.isfinite(y) & np.isfinite(score)
    if valid.sum() < 3 or np.unique(y[valid]).size < 2:
        return float("nan")
    return float(roc_auc_score(y[valid], score[valid]))


def standardized_eog_beta(
    part: pd.DataFrame,
    *,
    include_energy: bool,
) -> float:
    y = part.ar_low.to_numpy(float)
    eog = part.eog_strength_z.to_numpy(float)
    numeric = [
        part.margin_z.to_numpy(float),
        part.correct.to_numpy(float),
        part.session.to_numpy(float),
    ]
    if include_energy:
        numeric.append(part.low_delta_energy_z.to_numpy(float))
    labels = pd.get_dummies(part.label.astype(int), prefix="label", drop_first=True)
    columns = [np.ones(len(part)), eog, *numeric]
    if len(labels.columns):
        columns.extend(labels.to_numpy(float).T)
    x = np.column_stack(columns)
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
    if valid.sum() <= x.shape[1] + 2:
        return float("nan")
    y_valid = y[valid]
    y_scale = y_valid.std(ddof=0)
    if y_scale <= 1e-12:
        return float("nan")
    y_standard = (y_valid - y_valid.mean()) / y_scale
    coefficient = np.linalg.lstsq(x[valid], y_standard, rcond=None)[0]
    return float(coefficient[1])


def block_summary(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["seed", "fold_id", "test_subject", "model_id"]
    for key, part in trials.groupby(keys, sort=True):
        eog = part.eog_strength_z.to_numpy(float)
        response = part.ar_low.to_numpy(float)
        correct = part.correct.to_numpy(bool)
        high_confidence = part.max_probability.to_numpy(float) > 0.5
        high_eog = part.high_eog.to_numpy(int)
        artifact = part.official_artifact.to_numpy(int)
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n_trials": len(part),
                "eog_ar_rho": safe_spearman(eog, response),
                "eog_ar_rho_correct": safe_spearman(eog[correct], response[correct]),
                "eog_ar_rho_correct_highconf": safe_spearman(
                    eog[correct & high_confidence],
                    response[correct & high_confidence],
                ),
                "high_eog_auc": safe_auc(high_eog, response),
                "high_eog_ar_difference": float(
                    response[high_eog == 1].mean() - response[high_eog == 0].mean()
                ),
                "official_artifact_auc": safe_auc(artifact, response),
                "official_artifact_ar_difference": float(
                    response[artifact == 1].mean() - response[artifact == 0].mean()
                ),
                "eog_beta_adjusted": standardized_eog_beta(
                    part, include_energy=False
                ),
                "eog_beta_energy_adjusted": standardized_eog_beta(
                    part, include_energy=True
                ),
                "n_correct": int(correct.sum()),
                "n_correct_highconf": int((correct & high_confidence).sum()),
            }
        )
    return pd.DataFrame(rows)


def crossed_interval(
    frame: pd.DataFrame,
    metric: str,
    *,
    samples: int = 10000,
    seed: int = 20260716,
) -> tuple[float, float, float]:
    models = sorted(frame.model_id.unique())
    seeds = sorted(frame.seed.unique())
    folds = sorted(frame.fold_id.unique())
    cube = (
        frame.pivot(index="model_id", columns=["seed", "fold_id"], values=metric)
        .reindex(index=models, columns=pd.MultiIndex.from_product([seeds, folds]))
        .to_numpy(float)
        .reshape(len(models), len(seeds), len(folds))
    )
    if not np.isfinite(cube).any():
        raise ValueError(f"No finite crossed observations for {metric}")
    rng = np.random.default_rng(seed)
    model_index = rng.integers(0, len(models), size=(samples, len(models)))
    seed_index = rng.integers(0, len(seeds), size=(samples, len(seeds)))
    fold_index = rng.integers(0, len(folds), size=(samples, len(folds)))
    draws = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled = cube[model_index[index]][:, seed_index[index]][:, :, fold_index[index]]
        draws[index] = np.nanmean(sampled)
    draws = draws[np.isfinite(draws)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(np.nanmean(cube)), float(low), float(high)


def summarize(trials: pd.DataFrame, output_dir: Path) -> dict[str, object]:
    blocks = block_summary(trials)
    metrics = [
        "eog_ar_rho",
        "eog_ar_rho_correct",
        "eog_ar_rho_correct_highconf",
        "high_eog_auc",
        "high_eog_ar_difference",
        "official_artifact_auc",
        "official_artifact_ar_difference",
        "eog_beta_adjusted",
        "eog_beta_energy_adjusted",
    ]
    model = blocks.groupby("model_id", as_index=False)[metrics].mean()
    intervals = []
    for index, metric in enumerate(metrics):
        mean, low, high = crossed_interval(
            blocks, metric, seed=20260716 + index
        )
        intervals.append(
            {"metric": metric, "mean": mean, "ci_low": low, "ci_high": high}
        )

    subject = blocks.groupby("fold_id", as_index=False)[metrics].mean()
    tests = []
    nulls = {
        "eog_ar_rho": 0.0,
        "eog_ar_rho_correct": 0.0,
        "eog_ar_rho_correct_highconf": 0.0,
        "high_eog_auc": 0.5,
        "high_eog_ar_difference": 0.0,
        "official_artifact_auc": 0.5,
        "official_artifact_ar_difference": 0.0,
        "eog_beta_adjusted": 0.0,
        "eog_beta_energy_adjusted": 0.0,
    }
    for metric in metrics:
        values = subject[metric].to_numpy(float) - nulls[metric]
        test = wilcoxon(values, alternative="greater", zero_method="wilcox")
        tests.append(
            {
                "metric": metric,
                "n_subjects": len(values),
                "null": nulls[metric],
                "subject_wilcoxon_p": float(test.pvalue),
            }
        )

    label_manifest = trials.drop_duplicates("trial_order")[
        [
            "trial_order",
            "subject_trial_order",
            "subject",
            "session",
            "run",
            "onset",
            "label",
            "official_artifact",
            "eog_low_rms",
            "eog_low_log_rms",
            "eog_strength_z",
            "high_eog",
            "frontal_low_energy_z",
        ]
    ].sort_values("trial_order")
    high = label_manifest.high_eog.eq(1)
    label_quality = {
        "n_trials": int(len(label_manifest)),
        "n_high_eog": int(high.sum()),
        "high_eog_fraction": float(high.mean()),
        "official_artifact_rate_high_eog": float(
            label_manifest.loc[high, "official_artifact"].mean()
        ),
        "official_artifact_rate_other": float(
            label_manifest.loc[~high, "official_artifact"].mean()
        ),
        "eog_official_artifact_auc": safe_auc(
            label_manifest.official_artifact.to_numpy(float),
            label_manifest.eog_strength_z.to_numpy(float),
        ),
        "eog_frontal_low_rho": safe_spearman(
            label_manifest.eog_strength_z.to_numpy(float),
            label_manifest.frontal_low_energy_z.to_numpy(float),
        ),
    }

    interval_frame = pd.DataFrame(intervals)
    test_frame = pd.DataFrame(tests)
    blocks.to_csv(output_dir / "natural_eog_block_summary.csv", index=False)
    model.to_csv(output_dir / "natural_eog_model_summary.csv", index=False)
    interval_frame.to_csv(output_dir / "natural_eog_crossed_intervals.csv", index=False)
    test_frame.to_csv(output_dir / "natural_eog_subject_tests.csv", index=False)
    label_manifest.to_csv(output_dir / "natural_eog_label_manifest.csv", index=False)

    primary = interval_frame.set_index("metric")
    test_by_metric = test_frame.set_index("metric")
    summary = {
        "dataset": "BCIC2a",
        "n_models": int(model.model_id.nunique()),
        "n_seeds": int(blocks.seed.nunique()),
        "n_folds": int(blocks.fold_id.nunique()),
        "n_model_trial_evaluations": int(len(trials)),
        "eog_not_used_by_decoder": True,
        "label_quality": label_quality,
        "primary": {
            "mean_block_spearman": float(primary.loc["eog_ar_rho", "mean"]),
            "ci_low": float(primary.loc["eog_ar_rho", "ci_low"]),
            "ci_high": float(primary.loc["eog_ar_rho", "ci_high"]),
            "positive_models": int((model.eog_ar_rho > 0).sum()),
            "median_model_spearman": float(model.eog_ar_rho.median()),
            "subject_wilcoxon_p": float(
                test_by_metric.loc["eog_ar_rho", "subject_wilcoxon_p"]
            ),
        },
        "high_eog": {
            "mean_auc": float(primary.loc["high_eog_auc", "mean"]),
            "auc_ci_low": float(primary.loc["high_eog_auc", "ci_low"]),
            "auc_ci_high": float(primary.loc["high_eog_auc", "ci_high"]),
            "models_auc_above_chance": int((model.high_eog_auc > 0.5).sum()),
            "mean_ar_difference": float(
                primary.loc["high_eog_ar_difference", "mean"]
            ),
            "difference_ci_low": float(
                primary.loc["high_eog_ar_difference", "ci_low"]
            ),
            "difference_ci_high": float(
                primary.loc["high_eog_ar_difference", "ci_high"]
            ),
        },
        "robustness": {
            metric: {
                "mean": float(primary.loc[metric, "mean"]),
                "ci_low": float(primary.loc[metric, "ci_low"]),
                "ci_high": float(primary.loc[metric, "ci_high"]),
                "positive_models": int((model[metric] > nulls[metric]).sum()),
                "subject_wilcoxon_p": float(
                    test_by_metric.loc[metric, "subject_wilcoxon_p"]
                ),
            }
            for metric in [
                "eog_ar_rho_correct",
                "eog_ar_rho_correct_highconf",
                "eog_beta_adjusted",
                "eog_beta_energy_adjusted",
                "official_artifact_auc",
            ]
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile = PREPROCESSING_PROFILES["mi_sota_car_250"]
    bundle = load_bcic2a_ordered(
        LOCAL_MOABB_ROOT,
        tmin=float(profile["tmin"]),
        tmax=float(profile["tmax"]),
    )
    labels = load_natural_eog(
        LOCAL_MOABB_ROOT,
        tmin=float(profile["tmin"]),
        tmax=float(profile["tmax"]),
    )
    for column, values in {
        "trial_order": bundle.trial_order,
        "subject": bundle.subject,
        "session": bundle.session,
        "run": bundle.run,
        "onset": bundle.onset,
        "label": bundle.y,
    }.items():
        if not np.array_equal(labels[column].to_numpy(), values):
            raise RuntimeError(f"EOG/EEG trial alignment failed for {column}")

    x_all, sfreq = preprocess_epochs(
        bundle.x,
        bundle.sfreq,
        target_sfreq=float(profile["sfreq"]),
        low_cut=float(profile["low_cut"]),
        high_cut=float(profile["high_cut"]),
        apply_filter=False,
        rereference=str(profile["rereference"]),
    )
    frontal = np.array([CH_NAMES.index(name) for name in ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4"]])
    frontal_low = bandpass_epochs(x_all[:, frontal], sfreq, 0.5, 4.0)
    frontal_energy = np.log(
        np.sqrt(np.mean(frontal_low.astype(np.float64) ** 2, axis=(1, 2))) + 1e-12
    )
    labels["frontal_low_energy_z"] = robust_z(
        frontal_energy,
        [labels.subject.to_numpy(), labels.session.to_numpy()],
    )

    run_dirs = dict(DEFAULT_RUNS)
    for item in args.checkpoint_run:
        seed_text, path_text = item.split("=", 1)
        run_dirs[int(seed_text)] = Path(path_text)
    requested_seeds = (
        [int(value) for value in args.seeds.split(",") if value]
        if args.seeds
        else sorted(run_dirs)
    )
    requested_folds = [int(value) for value in args.folds.split(",") if value]
    if args.models:
        model_ids = [value.strip() for value in args.models.split(",") if value.strip()]
    else:
        first_run = run_dirs[requested_seeds[0]]
        model_ids = sorted(path.name for path in (first_run / "checkpoints").iterdir())

    block_dir = args.output_dir / "blocks"
    block_dir.mkdir(parents=True, exist_ok=True)

    def block_path(seed: int, fold_id: int, model_id: str) -> Path:
        safe_model_id = model_id.replace("/", "_").replace("\\", "_")
        return block_dir / f"seed_{seed}_fold_{fold_id}_{safe_model_id}.csv"

    device = torch.device(args.device)

    for seed in requested_seeds:
        run_dir = run_dirs[seed]
        for fold_id in requested_folds:
            split = loso_split_subjects(fold_id)
            train_mask = np.isin(bundle.subject, split["train_subjects"])
            val_mask = bundle.subject == split["val_subject"]
            test_mask = bundle.subject == split["test_subject"]
            clean_train = x_all[train_mask]
            clean_val = x_all[val_mask]
            clean_test = x_all[test_mask]
            y_val = bundle.y[val_mask]
            source_mean = clean_train.mean(axis=(0, 2), keepdims=True)
            source_std = np.maximum(clean_train.std(axis=(0, 2), keepdims=True), 1e-6)
            x_val = ((clean_val - source_mean) / source_std).astype(np.float32)
            x_test = ((clean_test - source_mean) / source_std).astype(np.float32)
            x_low = remove_artifact_low_frequency(x_test, sfreq)
            delta = x_test.astype(np.float64) - x_low.astype(np.float64)
            delta_energy = np.log(
                np.sqrt(np.mean(delta**2, axis=(1, 2))) + 1e-12
            )
            test_labels = labels.loc[test_mask].copy().reset_index(drop=True)
            test_labels["low_delta_energy_z"] = robust_z(
                delta_energy,
                [test_labels.session.to_numpy()],
            )

            for model_id in model_ids:
                output_block = block_path(seed, fold_id, model_id)
                if args.resume and output_block.exists():
                    print(
                        f"[natural-eog] skip seed={seed} fold={fold_id} "
                        f"{model_id}",
                        flush=True,
                    )
                    continue
                checkpoint = run_dir / "checkpoints" / model_id / f"fold_{fold_id}.pt"
                canonical_id, model, _ = _load_model(
                    model_id,
                    checkpoint,
                    n_channels=x_test.shape[1],
                    n_times=x_test.shape[2],
                    device=device,
                )
                val_logits = collect_logits(
                    model, x_val, device, batch_size=args.batch_size
                )
                temperature = select_temperature(val_logits, y_val)
                p_base = model_probabilities(
                    model, x_test, device, temperature, args.batch_size
                )
                p_low = model_probabilities(
                    model, x_low, device, temperature, args.batch_size
                )
                ar_low = 0.5 * np.abs(p_base - p_low).sum(axis=1)
                sorted_probability = np.sort(p_base, axis=1)
                margin = sorted_probability[:, -1] - sorted_probability[:, -2]
                margin_z = robust_z(
                    margin,
                    [test_labels.session.to_numpy()],
                )
                predictions = p_base.argmax(axis=1)
                part = test_labels.copy()
                part.insert(0, "model_id", canonical_id)
                part.insert(0, "test_subject", split["test_subject"])
                part.insert(0, "fold_id", fold_id)
                part.insert(0, "seed", seed)
                part["temperature"] = temperature
                part["ar_low"] = ar_low
                part["max_probability"] = p_base.max(axis=1)
                part["margin"] = margin
                part["margin_z"] = margin_z
                part["prediction"] = predictions
                part["correct"] = (predictions == part.label.to_numpy()).astype(int)
                part.to_csv(output_block, index=False)
                rho = safe_spearman(
                    part.eog_strength_z.to_numpy(float), ar_low
                )
                print(
                    f"[natural-eog] seed={seed} fold={fold_id} {canonical_id} "
                    f"rho={rho:.3f}",
                    flush=True,
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    expected_paths = [
        block_path(seed, fold_id, model_id)
        for seed in requested_seeds
        for fold_id in requested_folds
        for model_id in model_ids
    ]
    missing_paths = [path for path in expected_paths if not path.exists()]
    if missing_paths:
        raise RuntimeError(
            f"Incomplete natural EOG audit: missing {len(missing_paths)} blocks; "
            f"first missing block is {missing_paths[0]}"
        )
    trials = pd.concat(
        [pd.read_csv(path) for path in expected_paths],
        ignore_index=True,
    )
    expected_blocks = len(requested_seeds) * len(requested_folds) * len(model_ids)
    actual_blocks = trials[["seed", "fold_id", "model_id"]].drop_duplicates().shape[0]
    if actual_blocks != expected_blocks:
        raise RuntimeError(
            f"Incomplete natural EOG audit: {actual_blocks}/{expected_blocks} blocks"
        )
    trial_path = args.output_dir / "natural_eog_trial_ar_low.csv"
    trials.to_csv(trial_path, index=False)
    summary = summarize(trials, args.output_dir)
    protocol = {
        "dataset": "BCIC2a / BNCI2014_001",
        "eeg_channels_used_by_decoder": 22,
        "eog_channels_used_for_validation_only": 3,
        "eog_band_hz": [0.5, 4.0],
        "eog_metric": "log RMS over all three pairwise bipolar EOG derivations",
        "eog_standardization": "median/MAD within subject and session",
        "high_eog_definition": "top 20% within subject and session",
        "operator": "LowCF removes 0.5--4 Hz from the 22-channel decoder input",
        "primary_endpoint": "within-block Spearman association between EOG strength and AR_L probability distance",
        "secondary_endpoint": "AR_L AUROC for high-EOG trials",
        "checkpoint_runs": {str(seed): str(run_dirs[seed]) for seed in requested_seeds},
        "summary": summary,
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    return trial_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate BCIC2a AR_L against decoder-excluded natural EOG channels."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "natural_eog_validation",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=288)
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--models", default="")
    parser.add_argument("--checkpoint-run", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(run(parse_args()))
