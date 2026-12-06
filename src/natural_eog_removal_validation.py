from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.signal import resample_poly
from scipy.stats import spearmanr, wilcoxon


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import CH_NAMES, load_bcic2a_ordered, loso_split_subjects
from audit_second_order_from_checkpoints import _load_model
from counterfactual_ops import bandpass_epochs
from frequency_aligned_artifact_validation import DEFAULT_RUNS, model_probabilities
from natural_eog_validation import (
    crossed_interval,
    high_quantile_mask,
    load_natural_eog,
    robust_z,
    safe_spearman,
)
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    collect_logits,
    preprocess_epochs,
    select_temperature,
)


DEFAULT_SHIFTS_SECONDS = tuple(round(value, 2) for value in np.arange(0.10, 4.00, 0.10))


def load_eog_epochs(
    data_root: Path,
    *,
    tmin: float,
    tmax: float,
) -> tuple[np.ndarray, float]:
    mat_dir = data_root / "MNE-bnci-data" / "~bci" / "database" / "001-2014"
    epochs: list[np.ndarray] = []
    fs_seen: list[float] = []
    for subject in range(1, 10):
        for code in ("T", "E"):
            mat = loadmat(mat_dir / f"A{subject:02d}{code}.mat", squeeze_me=True)
            for run in np.ravel(mat["data"]):
                x_raw = np.asarray(run["X"].item() if run["X"].shape == () else run["X"])
                y_raw = np.asarray(run["y"].item() if run["y"].shape == () else run["y"]).astype(int)
                trial_raw = np.asarray(
                    run["trial"].item() if run["trial"].shape == () else run["trial"]
                ).astype(int)
                fs = float(run["fs"].item() if run["fs"].shape == () else run["fs"])
                fs_seen.append(fs)
                if y_raw.ndim == 0 or len(y_raw) == 0:
                    continue
                if x_raw.shape[1] < 25:
                    raise RuntimeError(f"Expected 22 EEG + 3 EOG channels, got {x_raw.shape[1]}")
                start_offset = int(round(tmin * fs))
                end_offset = int(round(tmax * fs))
                n_times = end_offset - start_offset
                for onset, label in zip(trial_raw, y_raw, strict=True):
                    if not 1 <= int(label) <= 4:
                        continue
                    start = int(onset) + start_offset
                    end = int(onset) + end_offset
                    if start < 0 or end > len(x_raw):
                        continue
                    epoch = x_raw[start:end, 22:25].T.astype(np.float32, copy=False)
                    if epoch.shape[-1] == n_times:
                        epochs.append(epoch)
    unique_fs = sorted(set(round(value, 6) for value in fs_seen))
    if len(unique_fs) != 1:
        raise RuntimeError(f"Expected one EOG sampling rate, got {unique_fs}")
    return np.stack(epochs).astype(np.float32, copy=False), float(unique_fs[0])


def prepare_bipolar_eog(eog: np.ndarray, source_sfreq: float, target_sfreq: float) -> np.ndarray:
    if abs(source_sfreq - target_sfreq) > 1e-6:
        ratio = source_sfreq / target_sfreq
        if abs(ratio - 2.0) < 1e-6:
            eog = resample_poly(eog, up=1, down=2, axis=-1).astype(np.float32, copy=False)
        elif abs(1.0 / ratio - 2.0) < 1e-6:
            eog = resample_poly(eog, up=2, down=1, axis=-1).astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unsupported EOG resample {source_sfreq} -> {target_sfreq}")
    low = bandpass_epochs(eog, target_sfreq, 0.5, 4.0).astype(np.float64)
    bipolar = np.stack([low[:, 0] - low[:, 1], low[:, 0] - low[:, 2]], axis=1)
    bipolar -= bipolar.mean(axis=-1, keepdims=True)
    scale = np.sqrt(np.mean(bipolar**2, axis=-1, keepdims=True))
    return (bipolar / np.maximum(scale, 1e-12)).astype(np.float32, copy=False)


def regression_component(
    low_eeg: np.ndarray,
    eog_basis: np.ndarray,
    *,
    ridge: float,
) -> np.ndarray:
    """Return the per-trial low-frequency EEG component predicted by EOG."""
    y = low_eeg.astype(np.float64, copy=False)
    y = y - y.mean(axis=-1, keepdims=True)
    e = eog_basis.astype(np.float64, copy=False)
    e = e - e.mean(axis=-1, keepdims=True)
    n_times = y.shape[-1]
    gram = np.einsum("npt,nqt->npq", e, e) / n_times
    ridge_scale = float(ridge) * np.maximum(
        np.trace(gram, axis1=1, axis2=2) / gram.shape[1], 1e-8
    )
    gram = gram + ridge_scale[:, None, None] * np.eye(gram.shape[1])[None]
    cross = np.einsum("nct,npt->ncp", y, e) / n_times
    beta = np.einsum("ncp,npq->ncq", cross, np.linalg.inv(gram))
    component = np.einsum("ncp,npt->nct", beta, e)
    return component.astype(np.float32, copy=False)


def trial_norm(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x.astype(np.float64).reshape(len(x), -1), axis=1)


def explained_fraction(signal: np.ndarray, component: np.ndarray) -> np.ndarray:
    numerator = np.sum(component.astype(np.float64) ** 2, axis=(1, 2))
    denominator = np.sum(signal.astype(np.float64) ** 2, axis=(1, 2))
    return numerator / np.maximum(denominator, 1e-12)


def construct_views(
    x: np.ndarray,
    eog_basis: np.ndarray,
    sfreq: float,
    *,
    shifts_seconds: tuple[float, ...],
    n_controls: int,
    ridge: float,
) -> tuple[np.ndarray, list[np.ndarray], pd.DataFrame]:
    low_eeg = bandpass_epochs(x, sfreq, 0.5, 4.0)
    target_component = regression_component(low_eeg, eog_basis, ridge=ridge)
    target_norm = trial_norm(target_component)

    shifts = [int(round(value * sfreq)) for value in shifts_seconds]
    best_score = np.full((len(x), n_controls), np.inf, dtype=np.float64)
    best_component = np.zeros(
        (len(x), n_controls, x.shape[1], x.shape[2]), dtype=np.float32
    )
    best_shift = np.zeros((len(x), n_controls), dtype=np.float64)
    for shift in shifts:
        shifted_eog = np.roll(eog_basis, shift=shift, axis=-1)
        component = regression_component(low_eeg, shifted_eog, ridge=ridge)
        component_norm = trial_norm(component)
        score = np.abs(
            np.log(np.maximum(component_norm, 1e-12) / np.maximum(target_norm, 1e-12))
        )
        worst_slot = np.argmax(best_score, axis=1)
        worst_score = best_score[np.arange(len(x)), worst_slot]
        improve = score < worst_score
        rows = np.flatnonzero(improve)
        slots = worst_slot[improve]
        best_score[rows, slots] = score[improve]
        best_component[rows, slots] = component[improve]
        best_shift[rows, slots] = shift / sfreq

    controls: list[np.ndarray] = []
    selected_shift_seconds = []
    selected_scale = []
    selected_prescale_ratio = []
    residual_control_fraction = []
    for control_index in range(n_controls):
        component = best_component[:, control_index]
        prescale_ratio = trial_norm(component) / np.maximum(target_norm, 1e-12)
        scale = 1.0 / np.maximum(prescale_ratio, 1e-12)
        component = component * scale[:, None, None]
        controls.append((x - component).astype(np.float32, copy=False))
        selected_shift_seconds.append(best_shift[:, control_index])
        selected_scale.append(scale)
        selected_prescale_ratio.append(prescale_ratio)
        residual = low_eeg - component
        residual_actual_component = regression_component(residual, eog_basis, ridge=ridge)
        residual_control_fraction.append(explained_fraction(residual, residual_actual_component))

    target_view = (x - target_component).astype(np.float32, copy=False)
    target_residual = low_eeg - target_component
    target_residual_component = regression_component(target_residual, eog_basis, ridge=ridge)
    target_fraction = explained_fraction(low_eeg, target_component)
    target_residual_fraction = explained_fraction(target_residual, target_residual_component)
    control_residual_fraction = np.mean(np.stack(residual_control_fraction), axis=0)
    frontal_idx = np.array(
        [CH_NAMES.index(name) for name in ("Fz", "FC3", "FC1", "FCz", "FC2", "FC4")],
        dtype=int,
    )
    frontal_fraction = (
        np.sum(target_component[:, frontal_idx].astype(np.float64) ** 2, axis=(1, 2))
        / np.maximum(np.sum(target_component.astype(np.float64) ** 2, axis=(1, 2)), 1e-12)
    )
    smr_base = bandpass_epochs(x, sfreq, 8.0, 30.0)
    smr_change = trial_norm(bandpass_epochs(target_component, sfreq, 8.0, 30.0)) / np.maximum(
        trial_norm(smr_base), 1e-12
    )
    prescale_ratio_stack = np.stack(selected_prescale_ratio)
    strict_energy_match = np.all(
        (prescale_ratio_stack >= 0.75) & (prescale_ratio_stack <= 1.25), axis=0
    )
    diagnostics = pd.DataFrame(
        {
            "target_component_fraction_low": target_fraction,
            "target_residual_eog_fraction": target_residual_fraction,
            "control_residual_eog_fraction": control_residual_fraction,
            "residual_fraction_improvement": control_residual_fraction - target_residual_fraction,
            "frontal_component_fraction": frontal_fraction,
            "smr_relative_change": smr_change,
            "mean_control_energy_ratio": np.mean(
                np.stack([trial_norm(x - view) / np.maximum(target_norm, 1e-12) for view in controls]),
                axis=0,
            ),
            "mean_control_prescale_energy_ratio": np.mean(prescale_ratio_stack, axis=0),
            "strict_energy_match": strict_energy_match.astype(int),
            "mean_control_scale": np.mean(np.stack(selected_scale), axis=0),
        }
    )
    for index in range(n_controls):
        diagnostics[f"control_{index + 1}_shift_seconds"] = selected_shift_seconds[index]
        diagnostics[f"control_{index + 1}_scale"] = selected_scale[index]
    return target_view, controls, diagnostics


def response(p_base: np.ndarray, p_view: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probability_distance = 0.5 * np.abs(p_base - p_view).sum(axis=1)
    flip = (p_base.argmax(axis=1) != p_view.argmax(axis=1)).astype(float)
    common = 0.5 * (probability_distance + flip)
    return common, probability_distance, flip


def safe_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def block_summary(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["seed", "fold_id", "test_subject", "model_id"]
    for key, part in trials.groupby(keys, sort=True):
        high = part.high_eog.to_numpy(bool)
        high_component = part.high_ocular_component.to_numpy(bool)
        matched = part.strict_energy_match.to_numpy(bool)
        correct = part.correct.to_numpy(bool)
        high_conf = part.max_probability.to_numpy(float) > 0.5
        contrast_prob = part.contrast_probability_distance.to_numpy(float)
        contrast_common = part.contrast_common.to_numpy(float)
        contrast_flip = part.contrast_flip.to_numpy(float)
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n_trials": len(part),
                "n_high_eog": int(high.sum()),
                "n_strict_energy_match": int(matched.sum()),
                "n_strict_high_eog": int((matched & high).sum()),
                "n_strict_high_ocular_component": int((matched & high_component).sum()),
                "target_probability_distance": float(part.target_probability_distance.mean()),
                "control_probability_distance": float(part.control_probability_distance.mean()),
                "contrast_probability_distance": safe_mean(contrast_prob),
                "high_eog_target_probability_distance": float(part.loc[high, "target_probability_distance"].mean()),
                "high_eog_control_probability_distance": float(part.loc[high, "control_probability_distance"].mean()),
                "high_eog_contrast_probability_distance": safe_mean(contrast_prob[high]),
                "strict_contrast_probability_distance": safe_mean(contrast_prob[matched]),
                "strict_high_eog_contrast_probability_distance": safe_mean(
                    contrast_prob[matched & high]
                ),
                "strict_high_ocular_component_contrast_probability_distance": safe_mean(
                    contrast_prob[matched & high_component]
                ),
                "high_eog_contrast_common": safe_mean(contrast_common[high]),
                "high_eog_contrast_flip": safe_mean(contrast_flip[high]),
                "correct_highconf_high_eog_contrast_probability_distance": safe_mean(
                    contrast_prob[high & correct & high_conf]
                ),
                "eog_contrast_rho": safe_spearman(
                    part.eog_strength_z.to_numpy(float), contrast_prob
                ),
                "high_minus_other_contrast_probability_distance": safe_mean(
                    contrast_prob[high]
                )
                - safe_mean(contrast_prob[~high]),
                "predicted_class_drop_contrast": float(part.predicted_class_drop_contrast.mean()),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_spearman(
    x: np.ndarray,
    y: np.ndarray,
    *,
    samples: int = 5000,
    seed: int = 20260716,
) -> tuple[float, float, float, float, float, float]:
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return (float("nan"),) * 6
    estimate = float(spearmanr(x, y).statistic)
    pvalue = float(spearmanr(x, y).pvalue)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        index = rng.integers(0, len(x), len(x))
        if np.unique(x[index]).size > 1 and np.unique(y[index]).size > 1:
            draws.append(float(spearmanr(x[index], y[index]).statistic))
    if not draws:
        return estimate, pvalue, float("nan"), float("nan"), float("nan"), float("nan")
    low, high = np.quantile(draws, [0.025, 0.975])
    loo = [
        float(spearmanr(np.delete(x, index), np.delete(y, index)).statistic)
        for index in range(len(x))
    ]
    return estimate, pvalue, float(low), float(high), float(np.min(loo)), float(np.max(loo))


def summarize(
    trials: pd.DataFrame,
    signal_diagnostics: pd.DataFrame,
    output_dir: Path,
) -> dict[str, object]:
    blocks = block_summary(trials)
    metrics = [
        "contrast_probability_distance",
        "high_eog_contrast_probability_distance",
        "strict_contrast_probability_distance",
        "strict_high_eog_contrast_probability_distance",
        "strict_high_ocular_component_contrast_probability_distance",
        "high_eog_contrast_common",
        "high_eog_contrast_flip",
        "correct_highconf_high_eog_contrast_probability_distance",
        "eog_contrast_rho",
        "high_minus_other_contrast_probability_distance",
        "predicted_class_drop_contrast",
    ]
    intervals = []
    for index, metric in enumerate(metrics):
        mean, low, high = crossed_interval(blocks, metric, seed=20260716 + index)
        intervals.append({"metric": metric, "mean": mean, "ci_low": low, "ci_high": high})
    interval_frame = pd.DataFrame(intervals)

    subject_rows = []
    for metric in metrics:
        values = blocks.groupby("fold_id")[metric].mean().to_numpy(float)
        values = values[np.isfinite(values)]
        if len(values) >= 2 and np.any(values != 0):
            test = wilcoxon(values, alternative="greater", zero_method="wilcox")
            pvalue = float(test.pvalue)
        else:
            pvalue = float("nan")
        subject_rows.append(
            {"metric": metric, "n_subjects": len(values), "subject_wilcoxon_p": pvalue}
        )
    subject_tests = pd.DataFrame(subject_rows)

    model = blocks.groupby("model_id", as_index=False)[metrics].mean()
    audit = pd.read_csv(
        ROOT / "outputs/frequency_aligned_artifact_validation/frequency_aligned_model_summary.csv"
    )[["model_id", "balanced_accuracy", "AR_low", "AR_low_prob", "A_low", "A_low_prob"]]
    model = model.merge(audit, on="model_id", how="left", validate="one_to_one")
    associations = []
    for coordinate in ("AR_low_prob", "AR_low", "A_low_prob", "balanced_accuracy"):
        for endpoint in (
            "strict_contrast_probability_distance",
            "strict_high_eog_contrast_probability_distance",
            "strict_high_ocular_component_contrast_probability_distance",
            "high_eog_contrast_probability_distance",
            "contrast_probability_distance",
            "high_eog_contrast_common",
        ):
            valid = np.isfinite(model[coordinate]) & np.isfinite(model[endpoint])
            rho, pvalue, low, high, loo_low, loo_high = bootstrap_spearman(
                model.loc[valid, coordinate].to_numpy(float),
                model.loc[valid, endpoint].to_numpy(float),
                seed=20260716 + len(associations),
            )
            associations.append(
                {
                    "coordinate": coordinate,
                    "endpoint": endpoint,
                    "n_models": int(valid.sum()),
                    "spearman_rho": rho,
                    "pvalue": pvalue,
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "loo_rho_min": loo_low,
                    "loo_rho_max": loo_high,
                }
            )
    association_frame = pd.DataFrame(associations)

    blocks.to_csv(output_dir / "natural_eog_removal_block_summary.csv", index=False)
    model.to_csv(output_dir / "natural_eog_removal_model_summary.csv", index=False)
    interval_frame.to_csv(output_dir / "natural_eog_removal_crossed_intervals.csv", index=False)
    subject_tests.to_csv(output_dir / "natural_eog_removal_subject_tests.csv", index=False)
    association_frame.to_csv(output_dir / "natural_eog_removal_associations.csv", index=False)
    signal_diagnostics.to_csv(output_dir / "natural_eog_removal_signal_diagnostics.csv", index=False)

    by_metric = interval_frame.set_index("metric")
    by_test = subject_tests.set_index("metric")
    primary_assoc = association_frame[
        (association_frame.coordinate == "AR_low_prob")
        & (association_frame.endpoint == "strict_contrast_probability_distance")
    ].iloc[0]
    primary_metric = "strict_contrast_probability_distance"
    summary = {
        "dataset": "BCIC2a / BNCI2014_001",
        "n_model_trial_evaluations": int(len(trials)),
        "n_blocks": int(len(blocks)),
        "n_models": int(model.model_id.nunique()),
        "strict_energy_match_fraction": float(signal_diagnostics.strict_energy_match.mean()),
        "primary_target_minus_control": {
            "metric": primary_metric,
            "mean": float(by_metric.loc[primary_metric, "mean"]),
            "ci_low": float(by_metric.loc[primary_metric, "ci_low"]),
            "ci_high": float(by_metric.loc[primary_metric, "ci_high"]),
            "positive_models": int((model[primary_metric] > 0).sum()),
            "subject_wilcoxon_p": float(by_test.loc[primary_metric, "subject_wilcoxon_p"]),
        },
        "ar_low_prob_association": {
            "spearman_rho": float(primary_assoc.spearman_rho),
            "pvalue": float(primary_assoc.pvalue),
            "bootstrap_ci_low": float(primary_assoc.bootstrap_ci_low),
            "bootstrap_ci_high": float(primary_assoc.bootstrap_ci_high),
            "loo_rho_min": float(primary_assoc.loo_rho_min),
            "loo_rho_max": float(primary_assoc.loo_rho_max),
        },
        "signal_diagnostics": {
            column: float(signal_diagnostics[column].mean())
            for column in (
                "target_component_fraction_low",
                "target_residual_eog_fraction",
                "control_residual_eog_fraction",
                "residual_fraction_improvement",
                "frontal_component_fraction",
                "smr_relative_change",
                "mean_control_energy_ratio",
                "mean_control_prescale_energy_ratio",
                "mean_control_scale",
            )
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile = PREPROCESSING_PROFILES["mi_sota_car_250"]
    bundle = load_bcic2a_ordered(
        LOCAL_MOABB_ROOT, tmin=float(profile["tmin"]), tmax=float(profile["tmax"])
    )
    labels = load_natural_eog(
        LOCAL_MOABB_ROOT, tmin=float(profile["tmin"]), tmax=float(profile["tmax"])
    )
    eog_raw, eog_sfreq = load_eog_epochs(
        LOCAL_MOABB_ROOT, tmin=float(profile["tmin"]), tmax=float(profile["tmax"])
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
    if len(eog_raw) != len(bundle.x):
        raise RuntimeError(f"EOG/EEG epoch count mismatch: {len(eog_raw)} != {len(bundle.x)}")

    x_all, sfreq = preprocess_epochs(
        bundle.x,
        bundle.sfreq,
        target_sfreq=float(profile["sfreq"]),
        low_cut=float(profile["low_cut"]),
        high_cut=float(profile["high_cut"]),
        apply_filter=False,
        rereference=str(profile["rereference"]),
    )
    eog_basis = prepare_bipolar_eog(eog_raw, eog_sfreq, sfreq)
    if x_all.shape[-1] != eog_basis.shape[-1]:
        raise RuntimeError(f"EOG/EEG sample mismatch: {eog_basis.shape[-1]} != {x_all.shape[-1]}")

    run_dirs = dict(DEFAULT_RUNS)
    for item in args.checkpoint_run:
        seed_text, path_text = item.split("=", 1)
        run_dirs[int(seed_text)] = Path(path_text)
    seeds = [int(value) for value in args.seeds.split(",") if value]
    folds = [int(value) for value in args.folds.split(",") if value]
    first_run = run_dirs[seeds[0]]
    model_ids = (
        [value.strip() for value in args.models.split(",") if value.strip()]
        if args.models
        else sorted(path.name for path in (first_run / "checkpoints").iterdir() if path.is_dir())
    )
    temperature_frame = pd.read_csv(
        ROOT / "outputs/frequency_aligned_artifact_validation/frequency_aligned_coordinate_folds.csv"
    )
    temperature_lookup = {
        (int(row.seed), int(row.fold_id), str(row.model_id)): float(row.temperature)
        for row in temperature_frame.itertuples(index=False)
    }
    shifts_seconds = tuple(float(value) for value in args.control_shifts.split(",") if value)
    if len(shifts_seconds) < args.n_controls:
        raise ValueError("control-shifts must provide at least n-controls candidates")

    block_dir = args.output_dir / "blocks"
    block_dir.mkdir(parents=True, exist_ok=True)
    signal_rows = []
    device = torch.device(args.device)

    def block_path(seed: int, fold_id: int, model_id: str) -> Path:
        safe = model_id.replace("/", "_").replace("\\", "_")
        return block_dir / f"seed_{seed}_fold_{fold_id}_{safe}.csv"

    for fold_id in folds:
        split = loso_split_subjects(fold_id)
        train_mask = np.isin(bundle.subject, split["train_subjects"])
        test_mask = bundle.subject == split["test_subject"]
        source_mean = x_all[train_mask].mean(axis=(0, 2), keepdims=True)
        source_std = np.maximum(x_all[train_mask].std(axis=(0, 2), keepdims=True), 1e-6)
        x_test = ((x_all[test_mask] - source_mean) / source_std).astype(np.float32)
        test_labels = labels.loc[test_mask].copy().reset_index(drop=True)
        target_view, control_views, diagnostics = construct_views(
            x_test,
            eog_basis[test_mask],
            sfreq,
            shifts_seconds=shifts_seconds,
            n_controls=args.n_controls,
            ridge=args.ridge,
        )
        component_log = np.log(
            diagnostics.target_component_fraction_low.to_numpy(float) + 1e-12
        )
        diagnostics["ocular_component_strength_z"] = robust_z(
            component_log, [test_labels.session.to_numpy()]
        )
        diagnostics["high_ocular_component"] = high_quantile_mask(
            component_log, [test_labels.session.to_numpy()], 0.80
        ).astype(int)
        diagnostics.insert(0, "trial_order", test_labels.trial_order.to_numpy())
        diagnostics.insert(0, "test_subject", split["test_subject"])
        diagnostics.insert(0, "fold_id", fold_id)
        signal_rows.append(diagnostics)
        print(
            f"[natural-eog-removal] fold={fold_id} "
            f"component_low={diagnostics.target_component_fraction_low.mean():.3f} "
            f"residual_gain={diagnostics.residual_fraction_improvement.mean():.3f} "
            f"energy_ratio={diagnostics.mean_control_energy_ratio.mean():.3f}",
            flush=True,
        )

        for seed in seeds:
            run_dir = run_dirs[seed]
            for model_id in model_ids:
                output_block = block_path(seed, fold_id, model_id)
                if args.resume and output_block.exists():
                    print(f"[natural-eog-removal] skip seed={seed} fold={fold_id} {model_id}", flush=True)
                    continue
                checkpoint = run_dir / "checkpoints" / model_id / f"fold_{fold_id}.pt"
                canonical_id, model, _ = _load_model(
                    model_id,
                    checkpoint,
                    n_channels=x_test.shape[1],
                    n_times=x_test.shape[2],
                    device=device,
                )
                temperature = temperature_lookup.get((seed, fold_id, canonical_id))
                if temperature is None:
                    val_mask = bundle.subject == split["val_subject"]
                    x_val = ((x_all[val_mask] - source_mean) / source_std).astype(np.float32)
                    val_logits = collect_logits(model, x_val, device, batch_size=args.batch_size)
                    temperature = select_temperature(val_logits, bundle.y[val_mask])
                p_base = model_probabilities(model, x_test, device, temperature, args.batch_size)
                combined_views = np.concatenate([target_view, *control_views], axis=0)
                combined_probabilities = model_probabilities(
                    model, combined_views, device, temperature, args.batch_size
                )
                n_test = len(x_test)
                p_target = combined_probabilities[:n_test]
                target_common, target_prob, target_flip = response(p_base, p_target)
                control_common = []
                control_prob = []
                control_flip = []
                control_predictions = []
                for control_index in range(len(control_views)):
                    start = (control_index + 1) * n_test
                    p_control = combined_probabilities[start : start + n_test]
                    common, probability, flip = response(p_base, p_control)
                    control_common.append(common)
                    control_prob.append(probability)
                    control_flip.append(flip)
                    control_predictions.append(p_control)
                mean_control_common = np.mean(np.stack(control_common), axis=0)
                mean_control_prob = np.mean(np.stack(control_prob), axis=0)
                mean_control_flip = np.mean(np.stack(control_flip), axis=0)
                mean_control_p = np.mean(np.stack(control_predictions), axis=0)
                prediction = p_base.argmax(axis=1)
                row_index = np.arange(len(p_base))
                part = test_labels.copy()
                part.insert(0, "model_id", canonical_id)
                part.insert(0, "test_subject", split["test_subject"])
                part.insert(0, "fold_id", fold_id)
                part.insert(0, "seed", seed)
                part["temperature"] = temperature
                part["strict_energy_match"] = diagnostics.strict_energy_match.to_numpy(int)
                part["ocular_component_strength_z"] = diagnostics.ocular_component_strength_z.to_numpy(float)
                part["high_ocular_component"] = diagnostics.high_ocular_component.to_numpy(int)
                part["mean_control_prescale_energy_ratio"] = diagnostics.mean_control_prescale_energy_ratio.to_numpy(float)
                part["mean_control_scale"] = diagnostics.mean_control_scale.to_numpy(float)
                part["max_probability"] = p_base.max(axis=1)
                part["prediction"] = prediction
                part["correct"] = (prediction == part.label.to_numpy()).astype(int)
                part["target_probability_distance"] = target_prob
                part["control_probability_distance"] = mean_control_prob
                part["contrast_probability_distance"] = target_prob - mean_control_prob
                part["target_common"] = target_common
                part["control_common"] = mean_control_common
                part["contrast_common"] = target_common - mean_control_common
                part["target_flip"] = target_flip
                part["control_flip"] = mean_control_flip
                part["contrast_flip"] = target_flip - mean_control_flip
                part["predicted_class_drop_target"] = p_base[row_index, prediction] - p_target[row_index, prediction]
                part["predicted_class_drop_control"] = p_base[row_index, prediction] - mean_control_p[row_index, prediction]
                part["predicted_class_drop_contrast"] = (
                    part.predicted_class_drop_target - part.predicted_class_drop_control
                )
                part.to_csv(output_block, index=False)
                high = part.high_eog.to_numpy(bool)
                print(
                    f"[natural-eog-removal] seed={seed} fold={fold_id} {canonical_id} "
                    f"strict_delta={part.loc[part.strict_energy_match.eq(1), 'contrast_probability_distance'].mean():.4f} "
                    f"high_delta={part.loc[high, 'contrast_probability_distance'].mean():.4f}",
                    flush=True,
                )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    expected = [
        block_path(seed, fold_id, model_id)
        for seed in seeds
        for fold_id in folds
        for model_id in model_ids
    ]
    missing = [path for path in expected if not path.exists()]
    if missing:
        raise RuntimeError(f"Incomplete run: {len(missing)} missing blocks; first={missing[0]}")
    trials = pd.concat([pd.read_csv(path) for path in expected], ignore_index=True)
    trial_path = args.output_dir / "natural_eog_removal_trial_results.csv"
    trials.to_csv(trial_path, index=False)
    signal_diagnostics = pd.concat(signal_rows, ignore_index=True).drop_duplicates(
        ["fold_id", "trial_order"]
    )
    signal_diagnostics.to_csv(
        args.output_dir / "natural_eog_removal_signal_diagnostics.csv", index=False
    )
    summary = summarize(trials, signal_diagnostics, args.output_dir)
    protocol = {
        "dataset": "BCIC2a / BNCI2014_001",
        "decoder_input": "22 EEG channels; EOG excluded",
        "validation_signal": "three decoder-excluded EOG channels",
        "eog_basis": "two trial-wise bipolar EOG derivations, 0.5--4 Hz",
        "operator": "per-trial ridge regression removal of synchronous EOG-predicted low-frequency EEG",
        "control": "three nearest-energy controls selected from 39 circularly shifted EOG regressions and scaled to the target perturbation norm",
        "strict_energy_match": "primary analysis retains trials whose three pre-scaling control norms are each 0.75--1.25 times the target norm",
        "control_shift_seconds": list(shifts_seconds),
        "n_controls": args.n_controls,
        "ridge": args.ridge,
        "primary_endpoint": "all strict-energy-matched trials: synchronous EOG removal minus shifted-EOG control probability distance",
        "secondary_endpoint": "model-level association between AR_low_prob and the natural removal contrast",
        "checkpoint_runs": {str(seed): str(run_dirs[seed]) for seed in seeds},
        "summary": summary,
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return trial_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate AR_L using natural EOG-component removal and matched shifted-EOG controls."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "natural_eog_removal_validation",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=288)
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--models", default="")
    parser.add_argument("--checkpoint-run", action="append", default=[])
    parser.add_argument(
        "--control-shifts",
        default=",".join(str(value) for value in DEFAULT_SHIFTS_SECONDS),
    )
    parser.add_argument("--n-controls", type=int, default=3)
    parser.add_argument("--ridge", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(run(parse_args()))
