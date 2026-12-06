from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


WORK_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = WORK_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from audit_dataset import MOTOR_IDX, NON_MOTOR_IDX, load_bcic2a_ordered, loso_split_subjects
from counterfactual_ops import (
    artifact_matched_control,
    bandpass_epochs,
    covariance_negative_control,
    covariance_task_counterfactual,
    fit_covariance_task_model,
    negative_nonmotor_attenuation,
    negative_random_band_control,
    remove_artifact_proxy,
    remove_first_second_order_task_evidence,
    remove_task_erd_ers,
)
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    apply_train_zscore,
    preprocess_epochs,
)


EPS = 1e-8


def trace_normalized_cov(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=-1, keepdims=True)
    cov = centered @ np.swapaxes(centered, -1, -2)
    cov = cov / max(centered.shape[-1] - 1, 1)
    trace = np.trace(cov, axis1=-2, axis2=-1)
    return cov / np.maximum(trace[:, None, None], EPS)


def perturbation_pair_metrics(
    x: np.ndarray,
    target: np.ndarray,
    control: np.ndarray,
) -> dict[str, float]:
    dt = target.astype(np.float64) - x.astype(np.float64)
    dc = control.astype(np.float64) - x.astype(np.float64)
    et = np.sum(dt**2, axis=(1, 2))
    ec = np.sum(dc**2, axis=(1, 2))
    pt = np.sum(np.abs(np.fft.rfft(dt, axis=-1)) ** 2, axis=1)
    pc = np.sum(np.abs(np.fft.rfft(dc, axis=-1)) ** 2, axis=1)
    pt = pt / np.maximum(pt.sum(axis=1, keepdims=True), EPS)
    pc = pc / np.maximum(pc.sum(axis=1, keepdims=True), EPS)
    ct = trace_normalized_cov(dt)
    cc = trace_normalized_cov(dc)
    eig_t = np.linalg.eigvalsh(ct)
    eig_c = np.linalg.eigvalsh(cc)
    flat_t = dt.reshape(len(dt), -1)
    flat_c = dc.reshape(len(dc), -1)
    cosine = np.sum(flat_t * flat_c, axis=1) / np.maximum(
        np.linalg.norm(flat_t, axis=1) * np.linalg.norm(flat_c, axis=1), EPS
    )
    return {
        "energy_relative_gap_max": float(np.max(np.abs(et - ec) / np.maximum(et, EPS))),
        "frequency_profile_l2_gap_mean": float(np.mean(np.linalg.norm(pt - pc, axis=1))),
        "covariance_eigenspectrum_gap_mean": float(np.mean(np.linalg.norm(eig_t - eig_c, axis=1))),
        "target_control_perturbation_cosine_mean": float(np.mean(cosine)),
    }


def complete_view_features(x: np.ndarray, sfreq: float) -> np.ndarray:
    """Compact generic features used only to diagnose target/control matching."""
    energy = np.log(np.mean(x.astype(np.float64) ** 2, axis=(1, 2)) + EPS)[:, None]
    band_features = []
    for low, high in ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 40.0)):
        band = bandpass_epochs(x, sfreq, low, high)
        band_features.append(np.log(np.var(band, axis=2) + EPS))
    cov = trace_normalized_cov(x.astype(np.float64))
    upper = np.triu_indices(cov.shape[1])
    cov_features = cov[:, upper[0], upper[1]]
    return np.concatenate([energy, *band_features, cov_features], axis=1)


def complete_view_pair_metrics(
    x: np.ndarray,
    target: np.ndarray,
    control: np.ndarray,
    source_features: np.ndarray,
    sfreq: float,
    *,
    random_seed: int,
) -> dict[str, float]:
    """Compare the complete decoder inputs, including base--perturbation cross terms."""
    x64 = x.astype(np.float64)
    target64 = target.astype(np.float64)
    control64 = control.astype(np.float64)
    dt = target64 - x64
    dc = control64 - x64

    target_energy = np.sum(target64**2, axis=(1, 2))
    control_energy = np.sum(control64**2, axis=(1, 2))
    target_cross = 2.0 * np.sum(x64 * dt, axis=(1, 2))
    control_cross = 2.0 * np.sum(x64 * dc, axis=(1, 2))

    target_psd = np.abs(np.fft.rfft(target64, axis=-1)) ** 2
    control_psd = np.abs(np.fft.rfft(control64, axis=-1)) ** 2
    target_psd /= np.maximum(target_psd.sum(axis=-1, keepdims=True), EPS)
    control_psd /= np.maximum(control_psd.sum(axis=-1, keepdims=True), EPS)

    target_cov = trace_normalized_cov(target64)
    control_cov = trace_normalized_cov(control64)
    target_features = complete_view_features(target, sfreq)
    control_features = complete_view_features(control, sfreq)

    source_fit = LedoitWolf().fit(source_features)
    target_ood = source_fit.mahalanobis(target_features)
    control_ood = source_fit.mahalanobis(control_features)

    features = np.concatenate([target_features, control_features], axis=0)
    labels = np.concatenate([np.ones(len(target_features)), np.zeros(len(control_features))])
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=0.1, random_state=random_seed),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)
    probabilities = cross_val_predict(classifier, features, labels, cv=cv, method="predict_proba")[:, 1]

    return {
        "complete_energy_relative_gap_mean": float(
            np.mean(np.abs(target_energy - control_energy) / np.maximum(target_energy, EPS))
        ),
        "base_perturbation_cross_term_gap_mean": float(np.mean(np.abs(target_cross - control_cross))),
        "channelwise_psd_l2_gap_mean": float(
            np.mean(np.linalg.norm(target_psd - control_psd, axis=(1, 2)))
        ),
        "full_covariance_frobenius_gap_mean": float(
            np.mean(np.linalg.norm(target_cov - control_cov, axis=(1, 2)))
        ),
        "source_mahalanobis_target_mean": float(np.mean(target_ood)),
        "source_mahalanobis_control_mean": float(np.mean(control_ood)),
        "source_mahalanobis_abs_gap_mean": float(np.mean(np.abs(target_ood - control_ood))),
        "generic_feature_discriminator_auc": float(roc_auc_score(labels, probabilities)),
    }


def band_log_power(x: np.ndarray, sfreq: float, channels: np.ndarray) -> np.ndarray:
    band = bandpass_epochs(x[:, channels, :], sfreq, 8.0, 30.0)
    return np.log(np.var(band, axis=(1, 2)) + EPS)


def subspace_log_power(x: np.ndarray, sfreq: float, directions: np.ndarray) -> np.ndarray:
    band = bandpass_epochs(x, sfreq, 8.0, 30.0)
    projected = np.einsum("cr,nct->nrt", directions, band)
    return np.log(np.var(projected, axis=(1, 2)) + EPS)


def artifact_proxy_strength(x: np.ndarray, sfreq: float) -> np.ndarray:
    low = bandpass_epochs(x, sfreq, 0.5, 4.0)
    high = bandpass_epochs(x, sfreq, 30.0, 40.0)
    return (
        np.log(np.var(low, axis=(1, 2)) + EPS)
        + np.log(np.var(high, axis=(1, 2)) + EPS)
        + 0.1 * np.max(np.abs(x), axis=(1, 2))
    )


def signal_metrics(
    x: np.ndarray,
    sfreq: float,
    task_directions: np.ndarray,
    random_directions: np.ndarray,
) -> dict[str, float]:
    return {
        "motor_mu_beta_log_power": float(band_log_power(x, sfreq, MOTOR_IDX).mean()),
        "nonmotor_mu_beta_log_power": float(band_log_power(x, sfreq, NON_MOTOR_IDX).mean()),
        "source_covariance_log_power": float(subspace_log_power(x, sfreq, task_directions).mean()),
        "random_covariance_log_power": float(subspace_log_power(x, sfreq, random_directions).mean()),
        "artifact_proxy_strength": float(artifact_proxy_strength(x, sfreq).mean()),
    }


def validate_operators(profile_name: str) -> tuple[pd.DataFrame, dict[str, object]]:
    profile = PREPROCESSING_PROFILES[profile_name]
    bundle = load_bcic2a_ordered(
        LOCAL_MOABB_ROOT,
        tmin=float(profile["tmin"]),
        tmax=float(profile["tmax"]),
    )
    x_all, sfreq = preprocess_epochs(
        bundle.x,
        bundle.sfreq,
        target_sfreq=float(profile["sfreq"]),
        low_cut=float(profile["low_cut"]),
        high_cut=float(profile["high_cut"]),
        apply_filter=bool(profile["apply_filter"] or profile["profile_bandpass"]),
        rereference=str(profile["rereference"]),
    )
    rows: list[dict[str, float | int | str]] = []
    matching_rows: list[dict[str, float | int | str]] = []
    complete_matching_rows: list[dict[str, float | int | str]] = []
    for fold_id in range(1, 10):
        split = loso_split_subjects(fold_id)
        train_mask = np.isin(bundle.subject, split["train_subjects"])
        val_mask = bundle.subject == split["val_subject"]
        test_mask = bundle.subject == split["test_subject"]
        x_train, x_val, x_test = apply_train_zscore(
            x_all[train_mask],
            x_all[val_mask],
            x_all[test_mask],
        )
        y_source = np.concatenate([bundle.y[train_mask], bundle.y[val_mask]])
        x_source = np.concatenate([x_train, x_val])
        cov_model = fit_covariance_task_model(x_source, y_source, sfreq)
        source_features = complete_view_features(x_source, sfreq)
        views = {
            "TaskCF": remove_task_erd_ers(x_test, sfreq),
            "CovTaskCF": covariance_task_counterfactual(x_test, sfreq, cov_model),
            "TaskAllCF": remove_first_second_order_task_evidence(x_test, sfreq, cov_model),
            "ArtifactCF": remove_artifact_proxy(x_test, sfreq),
            "ArtifactControl": artifact_matched_control(x_test, sfreq),
            "NegBand": negative_random_band_control(x_test, sfreq),
            "NegNonmotor": negative_nonmotor_attenuation(x_test, sfreq),
            "NegCov": covariance_negative_control(x_test, sfreq, cov_model),
        }
        for pair_name, target_name, control_name in [
            ("ERD", "TaskCF", "NegBand"),
            ("Covariance", "CovTaskCF", "NegCov"),
            ("Artifact", "ArtifactCF", "ArtifactControl"),
        ]:
            matching_rows.append({
                "fold_id": fold_id,
                "pair": pair_name,
                **perturbation_pair_metrics(x_test, views[target_name], views[control_name]),
            })
            complete_matching_rows.append({
                "fold_id": fold_id,
                "pair": pair_name,
                **complete_view_pair_metrics(
                    x_test,
                    views[target_name],
                    views[control_name],
                    source_features,
                    sfreq,
                    random_seed=20260712 + fold_id,
                ),
            })
        base = signal_metrics(x_test, sfreq, cov_model.directions, cov_model.random_directions)
        base_energy = np.sum(x_test.astype(np.float64) ** 2, axis=(1, 2)) + EPS
        base_cov = trace_normalized_cov(x_test.astype(np.float64))
        base_psd = np.abs(np.fft.rfft(x_test.astype(np.float64), axis=-1)) ** 2
        base_psd = base_psd / np.maximum(base_psd.sum(axis=-1, keepdims=True), EPS)
        artifact_component = (
            0.8 * bandpass_epochs(x_test, sfreq, 0.5, 4.0)
            + 0.8 * bandpass_epochs(x_test, sfreq, 30.0, 40.0)
        ).astype(np.float64)
        artifact_component_norm = np.linalg.norm(artifact_component.reshape(len(x_test), -1), axis=1)
        for view_name, x_view in views.items():
            current = signal_metrics(x_view, sfreq, cov_model.directions, cov_model.random_directions)
            delta_energy = np.sum((x_view - x_test).astype(np.float64) ** 2, axis=(1, 2))
            view_cov = trace_normalized_cov(x_view.astype(np.float64))
            view_psd = np.abs(np.fft.rfft(x_view.astype(np.float64), axis=-1)) ** 2
            view_psd = view_psd / np.maximum(view_psd.sum(axis=-1, keepdims=True), EPS)
            removed = x_test.astype(np.float64) - x_view.astype(np.float64)
            removed_norm = np.linalg.norm(removed.reshape(len(x_test), -1), axis=1)
            artifact_alignment = np.sum(
                removed.reshape(len(x_test), -1) * artifact_component.reshape(len(x_test), -1), axis=1
            ) / np.maximum(removed_norm * artifact_component_norm, EPS)
            row: dict[str, float | int | str] = {
                "fold_id": fold_id,
                "test_subject": int(split["test_subject"]),
                "view": view_name,
                "n_trials": int(len(x_test)),
                "relative_signal_energy_change": float(np.mean(delta_energy / base_energy)),
                "relative_l2_change": float(np.mean(np.sqrt(delta_energy / base_energy))),
                "normalized_psd_distance": float(np.mean(np.linalg.norm(view_psd - base_psd, axis=-1))),
                "trace_normalized_cov_distance": float(
                    np.mean(np.linalg.norm(view_cov - base_cov, axis=(1, 2)))
                ),
                "artifact_component_alignment": float(np.mean(artifact_alignment)),
            }
            for metric, base_value in base.items():
                row[f"{metric}_reduction"] = float(base_value - current[metric])
            rows.append(row)
    frame = pd.DataFrame(rows)
    pivot = frame.pivot(index="fold_id", columns="view")
    checks = {
        "task_motor_selectivity": (
            pivot["motor_mu_beta_log_power_reduction"]["TaskCF"]
            - pivot["motor_mu_beta_log_power_reduction"][["NegBand", "NegNonmotor"]].mean(axis=1)
        ),
        "covariance_selectivity": (
            pivot["source_covariance_log_power_reduction"]["CovTaskCF"]
            - pivot["source_covariance_log_power_reduction"]["NegCov"]
        ),
        "joint_task_motor_selectivity": (
            pivot["motor_mu_beta_log_power_reduction"]["TaskAllCF"]
            - pivot["motor_mu_beta_log_power_reduction"][["NegBand", "NegNonmotor"]].mean(axis=1)
        ),
        "artifact_proxy_selectivity": (
            pivot["artifact_component_alignment"]["ArtifactCF"]
            - pivot["artifact_component_alignment"]["ArtifactControl"]
        ),
    }
    check_rows = []
    for name, values in checks.items():
        check_rows.append(
            {
                "name": name,
                "mean": float(values.mean()),
                "min": float(values.min()),
                "positive_folds": int((values > 0).sum()),
                "n_folds": int(len(values)),
            }
        )
    summary = {
        "profile": profile_name,
        "n_folds": 9,
        "n_test_trials": int(frame.groupby("fold_id")["n_trials"].first().sum()),
        "operator_checks": check_rows,
        "matching_checks": {
            "erd_energy_max_abs_gap": float(
                np.max(np.abs(pivot["relative_signal_energy_change"]["TaskCF"] - pivot["relative_signal_energy_change"]["NegBand"]))
            ),
            "cov_energy_max_abs_gap": float(
                np.max(np.abs(pivot["relative_signal_energy_change"]["CovTaskCF"] - pivot["relative_signal_energy_change"]["NegCov"]))
            ),
            "artifact_energy_max_abs_gap": float(
                np.max(np.abs(pivot["relative_signal_energy_change"]["ArtifactCF"] - pivot["relative_signal_energy_change"]["ArtifactControl"]))
            ),
        },
        "perturbation_pair_matching": pd.DataFrame(matching_rows).groupby("pair").agg(
            energy_relative_gap_max=("energy_relative_gap_max", "max"),
            frequency_profile_l2_gap_mean=("frequency_profile_l2_gap_mean", "mean"),
            covariance_eigenspectrum_gap_mean=("covariance_eigenspectrum_gap_mean", "mean"),
            target_control_perturbation_cosine_mean=("target_control_perturbation_cosine_mean", "mean"),
        ).reset_index().to_dict("records"),
        "complete_view_matching": pd.DataFrame(complete_matching_rows).groupby("pair").agg(
            complete_energy_relative_gap_mean=("complete_energy_relative_gap_mean", "mean"),
            base_perturbation_cross_term_gap_mean=("base_perturbation_cross_term_gap_mean", "mean"),
            channelwise_psd_l2_gap_mean=("channelwise_psd_l2_gap_mean", "mean"),
            full_covariance_frobenius_gap_mean=("full_covariance_frobenius_gap_mean", "mean"),
            source_mahalanobis_target_mean=("source_mahalanobis_target_mean", "mean"),
            source_mahalanobis_control_mean=("source_mahalanobis_control_mean", "mean"),
            source_mahalanobis_abs_gap_mean=("source_mahalanobis_abs_gap_mean", "mean"),
            generic_feature_discriminator_auc=("generic_feature_discriminator_auc", "mean"),
        ).reset_index().to_dict("records"),
        "description": (
            "Signal-space validation only: each held-out target subject is transformed "
            "with source-derived counterfactual operators; no decoder logits, risk scores, "
            "PCS/ADS values, or risk groups are read."
        ),
    }
    return frame, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preproc-profile", default="mi_sota_car_250")
    args = parser.parse_args()
    frame, summary = validate_operators(args.preproc_profile)
    frame.to_csv(args.run_dir / "counterfactual_operator_fidelity.csv", index=False, encoding="utf-8-sig")
    # Complete-view diagnostics are kept separate from the established operator table.
    (args.run_dir / "counterfactual_operator_fidelity_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
