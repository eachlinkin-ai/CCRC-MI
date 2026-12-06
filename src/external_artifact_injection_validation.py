from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample
from scipy.stats import ttest_ind

WORK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_BASE = WORK_ROOT / "outputs" / "full_mi_sota_car_250_80ep"
SRC_ROOT = WORK_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from audit_dataset import CH_NAMES, load_bcic2a_ordered, loso_split_subjects
from counterfactual_ops import artifact_strength_raw, bandpass_epochs, task_strength_raw
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    MODEL_BUILDERS,
    PREPROCESSING_PROFILES,
    apply_train_zscore,
    collect_logits,
    preprocess_epochs,
    set_seed,
)


MODEL_ID_TO_BUILDER = {model_id: builder for model_id, builder in MODEL_BUILDERS.values()}


def latest_run_dir() -> Path:
    runs = sorted(
        DEFAULT_RUN_BASE.glob("ccrc_sota_train_audit_mi_sota_car_250_*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return runs[0] if runs else DEFAULT_RUN_BASE


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.maximum(ez.sum(axis=1, keepdims=True), 1e-12)


def probs_from_model_output(output: np.ndarray, *, returns_log_probs: bool) -> np.ndarray:
    if returns_log_probs:
        p = np.exp(output)
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    return _softmax(output)


def normalized_rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(x))
    denom = max(len(x) - 1, 1)
    return order.astype(np.float32) / float(denom)


def choose_strict_qc_indices(x_test_pre_z: np.ndarray, sfreq: float, n: int) -> np.ndarray:
    """Select clean-ish MI trials without using labels.

    We prefer high task-band strength and low artifact-proxy strength. This is
    an analysis subset for stress testing, not a training/calibration decision.
    """
    task = task_strength_raw(x_test_pre_z, sfreq)
    artifact = artifact_strength_raw(x_test_pre_z, sfreq)
    score = normalized_rank(task) - normalized_rank(artifact)
    k = min(int(n), len(score))
    selected = np.argsort(-score)[:k]
    return np.sort(selected)


def load_wave_bank(data_root: Path, filename: str, n_times: int, sfreq: float, band: tuple[float, float]) -> np.ndarray:
    arr = np.load(data_root / filename, mmap_mode="r")
    waves = np.asarray(arr, dtype=np.float32)
    if waves.shape[1] != n_times:
        waves = resample(waves, n_times, axis=1).astype(np.float32, copy=False)
    waves = waves - waves.mean(axis=1, keepdims=True)
    waves = waves / np.maximum(waves.std(axis=1, keepdims=True), 1e-6)
    waves = bandpass_epochs(waves[:, None, :], sfreq, band[0], band[1])[:, 0, :]
    waves = waves - waves.mean(axis=1, keepdims=True)
    waves = waves / np.maximum(waves.std(axis=1, keepdims=True), 1e-6)
    return waves.astype(np.float32, copy=False)


def projection_weights(kind: str) -> np.ndarray:
    w = np.zeros(len(CH_NAMES), dtype=np.float32)
    if kind == "eog":
        for ch, val in {
            "Fz": 1.00,
            "FCz": 0.80,
            "FC1": 0.55,
            "FC2": 0.55,
            "FC3": 0.35,
            "FC4": 0.35,
            "Cz": 0.20,
        }.items():
            w[CH_NAMES.index(ch)] = val
    elif kind == "emg":
        for ch, val in {
            "FC3": 0.50,
            "FC4": 0.50,
            "C5": 1.00,
            "C6": 1.00,
            "CP3": 0.75,
            "CP4": 0.75,
            "P1": 0.45,
            "P2": 0.45,
            "POz": 0.35,
        }.items():
            w[CH_NAMES.index(ch)] = val
    elif kind == "clean_control":
        for ch in ["FC1", "FC2", "CP1", "CP2", "P1", "P2"]:
            w[CH_NAMES.index(ch)] = 1.0
    else:
        raise ValueError(f"Unknown projection kind: {kind}")
    norm = float(np.sqrt(np.sum(w**2)))
    return w / max(norm, 1e-6)


def make_projected_noise(waves: np.ndarray, kind: str) -> np.ndarray:
    w = projection_weights(kind)
    noise = waves[:, None, :] * w[None, :, None]
    noise = noise - noise.mean(axis=(1, 2), keepdims=True)
    noise = noise / np.maximum(np.sqrt(np.mean(noise**2, axis=(1, 2), keepdims=True)), 1e-6)
    return noise.astype(np.float32, copy=False)


def load_audit_preprocessing_profile(run_dir: Path) -> dict:
    """Use the exact preprocessing profile recorded by the checkpoint run."""
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        return PREPROCESSING_PROFILES["mi_sota_car_250"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    profile_name = str(summary.get("preproc_profile") or "mi_sota_car_250")
    profile = dict(PREPROCESSING_PROFILES.get(profile_name, PREPROCESSING_PROFILES["mi_sota_car_250"]))
    recorded = summary.get("preprocessing") or {}
    profile.update({k: recorded[k] for k in profile.keys() if k in recorded})
    return profile


def inject_at_snr(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    x_rms = np.sqrt(np.mean(x**2, axis=(1, 2), keepdims=True))
    n_rms = np.sqrt(np.mean(noise**2, axis=(1, 2), keepdims=True))
    scale = x_rms / (np.power(10.0, float(snr_db) / 20.0) * np.maximum(n_rms, 1e-6))
    return (x + scale * noise).astype(np.float32, copy=False)


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    eps = 1e-8
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    return np.sum(p * (np.log(p) - np.log(q)), axis=1)


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = (
        df.groupby(["model_id", "reliability_group", "artifact_type", "snr_db"], dropna=False)
        .agg(
            n=("trial_index", "count"),
            clean_accuracy=("clean_correct", "mean"),
            noisy_accuracy=("noisy_correct", "mean"),
            accuracy_drop=("accuracy_drop", "mean"),
            pred_flip_rate=("pred_flip", "mean"),
            prob_l1_mean=("prob_l1", "mean"),
            kl_mean=("kl_base_to_noisy", "mean"),
            true_class_conf_drop=("true_class_conf_drop", "mean"),
            confidence_abs_change=("confidence_abs_change", "mean"),
        )
        .reset_index()
    )
    group = (
        summary.groupby(["reliability_group", "artifact_type", "snr_db"], dropna=False)
        .agg(
            n_models=("model_id", "nunique"),
            pred_flip_rate_mean=("pred_flip_rate", "mean"),
            pred_flip_rate_sem=("pred_flip_rate", lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0),
            accuracy_drop_mean=("accuracy_drop", "mean"),
            accuracy_drop_sem=("accuracy_drop", lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0),
            prob_l1_mean=("prob_l1_mean", "mean"),
            true_class_conf_drop_mean=("true_class_conf_drop", "mean"),
            true_class_conf_drop_sem=("true_class_conf_drop", lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0),
        )
        .reset_index()
    )
    contrast_rows: list[dict] = []
    metrics = [
        "pred_flip_rate",
        "accuracy_drop",
        "prob_l1_mean",
        "true_class_conf_drop",
        "confidence_abs_change",
    ]
    for artifact_type in sorted(summary["artifact_type"].unique()):
        for snr_db in sorted(summary["snr_db"].unique()):
            sub = summary[(summary["artifact_type"] == artifact_type) & (summary["snr_db"] == snr_db)]
            high = sub[sub["reliability_group"] == "high-risk artifact-dependent"]
            low = sub[sub["reliability_group"] == "low-risk physiology-aligned"]
            for metric in metrics:
                high_v = high[metric].astype(float).to_numpy()
                low_v = low[metric].astype(float).to_numpy()
                if len(high_v) > 1 and len(low_v) > 1:
                    test = ttest_ind(high_v, low_v, equal_var=False, nan_policy="omit")
                    p_value = float(test.pvalue)
                    t_stat = float(test.statistic)
                else:
                    p_value = float("nan")
                    t_stat = float("nan")
                diff = float(np.nanmean(high_v) - np.nanmean(low_v))
                contrast_rows.append(
                    {
                        "artifact_type": artifact_type,
                        "snr_db": snr_db,
                        "metric": metric,
                        "high_risk_mean": float(np.nanmean(high_v)),
                        "low_risk_mean": float(np.nanmean(low_v)),
                        "high_minus_low": diff,
                        "welch_t": t_stat,
                        "welch_p": p_value,
                        "supports_high_risk_more_sensitive": bool(diff > 0),
                    }
                )
    return summary, group, pd.DataFrame(contrast_rows)


def plot_injection_validation(group: pd.DataFrame, out_dir: Path) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )
    colors = {
        "high-risk artifact-dependent": "#C44E52",
        "low-risk physiology-aligned": "#4C72B0",
    }
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.9), sharex=True)
    artifact_labels = {"eog": "EOG injection", "emg": "EMG injection"}
    row_metrics = [
        ("accuracy_drop_mean", "accuracy_drop_sem", "Accuracy drop"),
        ("true_class_conf_drop_mean", "true_class_conf_drop_sem", "True-class confidence drop"),
    ]
    for col, artifact_type in enumerate(["eog", "emg"]):
        sub = group[group["artifact_type"] == artifact_type]
        for row, (metric, sem_col, ylabel) in enumerate(row_metrics):
            ax = axes[row, col]
            for gname, gdf in sub.groupby("reliability_group"):
                gdf = gdf.sort_values("snr_db")
                yerr = gdf[sem_col] if sem_col else None
                ax.errorbar(
                    gdf["snr_db"],
                    gdf[metric],
                    yerr=yerr,
                    marker="o",
                    linewidth=1.4,
                    capsize=2,
                    color=colors.get(gname, "#777777"),
                    label=gname,
                )
            if row == 0:
                ax.set_title(artifact_labels[artifact_type])
            ax.set_xlabel("Injected artifact SNR (dB)")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", color="#E5E7EB", linewidth=0.6)
            ax.invert_xaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig_dir = out_dir / "figures_publication"
    fig_dir.mkdir(exist_ok=True)
    base = fig_dir / "fig5_artifact_injection_validation"
    fig.savefig(f"{base}.svg", bbox_inches="tight")
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    run_dir = args.audit_run
    checkpoint_run = args.checkpoint_run or run_dir
    out_dir = args.output_dir or run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    reliability = pd.read_csv(run_dir / "reliability_map.csv")
    reliability_group = dict(zip(reliability["model_id"], reliability["reliability_group"]))

    profile = load_audit_preprocessing_profile(run_dir)
    bundle = load_bcic2a_ordered(
        LOCAL_MOABB_ROOT,
        tmin=float(profile["tmin"]),
        tmax=float(profile["tmax"]),
    )
    x_all_pre_z, sfreq = preprocess_epochs(
        bundle.x,
        bundle.sfreq,
        target_sfreq=float(profile["sfreq"]),
        low_cut=float(profile["low_cut"]),
        high_cut=float(profile["high_cut"]),
        apply_filter=bool(profile["apply_filter"] or profile["profile_bandpass"]),
        rereference=str(profile["rereference"]),
    )
    n_times = x_all_pre_z.shape[-1]
    eegdenoise_data = args.eegdenoise_root / "data"
    banks = {
        "eog": load_wave_bank(eegdenoise_data, "EOG_all_epochs.npy", n_times, sfreq, (4.0, 12.0)),
        "emg": load_wave_bank(eegdenoise_data, "EMG_all_epochs.npy", n_times, sfreq, (20.0, 40.0)),
        "clean_control": load_wave_bank(eegdenoise_data, "EEG_all_epochs.npy", n_times, sfreq, (8.0, 30.0)),
    }

    selected_models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not selected_models:
        selected_models = sorted([p.name for p in (checkpoint_run / "checkpoints").iterdir() if p.is_dir()])
    selected_folds = [int(s.strip()) for s in args.folds.split(",") if s.strip()] if args.folds.strip() else list(range(1, 10))
    snrs = [float(s.strip()) for s in args.snrs.split(",") if s.strip()]
    device = torch.device(args.device)

    rows: list[dict] = []
    for fold_id in selected_folds:
        split = loso_split_subjects(fold_id)
        train_mask = np.isin(bundle.subject, split["train_subjects"])
        val_mask = bundle.subject == split["val_subject"]
        test_mask = bundle.subject == split["test_subject"]
        x_train = x_all_pre_z[train_mask]
        x_val = x_all_pre_z[val_mask]
        x_test_pre_z = x_all_pre_z[test_mask]
        y_test = bundle.y[test_mask]
        _, _, x_test = apply_train_zscore(x_train, x_val, x_test_pre_z)
        selected = choose_strict_qc_indices(x_test_pre_z, sfreq, args.trials_per_fold)
        x_sel = x_test[selected]
        y_sel = y_test[selected]
        trial_order = bundle.trial_order[test_mask][selected]

        for model_id in selected_models:
            builder = MODEL_ID_TO_BUILDER.get(model_id)
            if builder is None:
                raise ValueError(f"Unknown model_id {model_id}; known={sorted(MODEL_ID_TO_BUILDER)}")
            ckpt_path = checkpoint_run / "checkpoints" / model_id / f"fold_{fold_id}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(ckpt_path)
            ckpt = torch.load(ckpt_path, map_location="cpu")
            model = builder(n_channels=x_sel.shape[1], n_classes=4, n_times=x_sel.shape[2])
            model.load_state_dict(ckpt["state_dict"])
            model.to(device)
            returns_log_probs = bool(getattr(model, "returns_log_probs", False))

            base_output = collect_logits(model, x_sel, device, batch_size=args.batch_size)
            p_base = probs_from_model_output(base_output, returns_log_probs=returns_log_probs)
            pred_base = p_base.argmax(axis=1)
            clean_correct = (pred_base == y_sel).astype(np.float32)
            conf_base = p_base.max(axis=1)
            true_conf_base = p_base[np.arange(len(y_sel)), y_sel]

            for artifact_type in ["eog", "emg", "clean_control"]:
                bank = banks[artifact_type]
                proj_kind = artifact_type if artifact_type in {"eog", "emg"} else "clean_control"
                artifact_indices = rng.integers(0, len(bank), size=len(x_sel))
                noise = make_projected_noise(bank[artifact_indices], proj_kind)
                for snr in snrs:
                    x_noisy = inject_at_snr(x_sel, noise, snr)
                    noisy_output = collect_logits(model, x_noisy, device, batch_size=args.batch_size)
                    p_noisy = probs_from_model_output(noisy_output, returns_log_probs=returns_log_probs)
                    pred_noisy = p_noisy.argmax(axis=1)
                    noisy_correct = (pred_noisy == y_sel).astype(np.float32)
                    prob_l1 = np.abs(p_base - p_noisy).sum(axis=1)
                    kl = kl_divergence(p_base, p_noisy)
                    true_conf_noisy = p_noisy[np.arange(len(y_sel)), y_sel]
                    for i in range(len(x_sel)):
                        rows.append(
                            {
                                "model_id": model_id,
                                "fold_id": fold_id,
                                "test_subject": split["test_subject"],
                                "trial_index": int(selected[i]),
                                "trial_order": int(trial_order[i]),
                                "label": int(y_sel[i]),
                                "reliability_group": reliability_group.get(model_id, "unknown"),
                                "artifact_type": artifact_type,
                                "snr_db": float(snr),
                                "artifact_source_index": int(artifact_indices[i]),
                                "pred_clean": int(pred_base[i]),
                                "pred_noisy": int(pred_noisy[i]),
                                "clean_correct": float(clean_correct[i]),
                                "noisy_correct": float(noisy_correct[i]),
                                "accuracy_drop": float(clean_correct[i] - noisy_correct[i]),
                                "pred_flip": float(pred_base[i] != pred_noisy[i]),
                                "confidence_clean": float(conf_base[i]),
                                "confidence_noisy": float(p_noisy[i].max()),
                                "confidence_abs_change": float(abs(conf_base[i] - p_noisy[i].max())),
                                "true_class_conf_drop": float(true_conf_base[i] - true_conf_noisy[i]),
                                "prob_l1": float(prob_l1[i]),
                                "kl_base_to_noisy": float(kl[i]),
                                "selection_rule": "top task_strength rank minus artifact_strength rank; labels unused",
                            }
                        )

    trial = pd.DataFrame(rows)
    summary, group, contrast = summarize(trial)
    trial.to_csv(out_dir / "external_artifact_injection_trial.csv", index=False)
    summary.to_csv(out_dir / "external_artifact_injection_summary.csv", index=False)
    group.to_csv(out_dir / "external_artifact_injection_group_stats.csv", index=False)
    contrast.to_csv(out_dir / "external_artifact_injection_contrasts.csv", index=False)

    provenance = pd.DataFrame(
        [
            {
                "dataset": "EEGdenoiseNet",
                "local_path": str(args.eegdenoise_root),
                "source_url": "https://github.com/ncclabsustech/EEGdenoiseNet",
                "commit": args.eegdenoise_commit,
                "license": "MIT",
                "clean_eeg_epochs": int(np.load(eegdenoise_data / "EEG_all_epochs.npy", mmap_mode="r").shape[0]),
                "eog_epochs": int(np.load(eegdenoise_data / "EOG_all_epochs.npy", mmap_mode="r").shape[0]),
                "emg_epochs": int(np.load(eegdenoise_data / "EMG_all_epochs.npy", mmap_mode="r").shape[0]),
                "validation_role": "known-source artifact injection stress test; not a pure MI label dataset",
                "checkpoint_run": str(checkpoint_run),
            }
        ]
    )
    provenance.to_csv(out_dir / "external_data_provenance.csv", index=False)
    plot_injection_validation(group, out_dir)
    summary_json = {
        "trial_rows": int(len(trial)),
        "model_rows": int(summary["model_id"].nunique()),
        "folds": selected_folds,
        "snrs": snrs,
        "artifact_types": ["eog", "emg", "clean_control"],
        "output_dir": str(out_dir),
    }
    (out_dir / "external_artifact_injection_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--audit-run",
        type=Path,
        default=latest_run_dir(),
    )
    parser.add_argument("--eegdenoise-root", type=Path, default=WORK_ROOT / "external" / "EEGdenoiseNet")
    parser.add_argument("--checkpoint-run", type=Path, default=None)
    parser.add_argument("--eegdenoise-commit", type=str, default="8d290661146c7189c98cc04812d37371d4b9426c")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--models", type=str, default="")
    parser.add_argument("--folds", type=str, default="")
    parser.add_argument("--snrs", type=str, default="6,0,-6")
    parser.add_argument("--trials-per-fold", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    print(run(args))


if __name__ == "__main__":
    main()
