from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from audit_dataset import MOTOR_IDX, NON_MOTOR_IDX


@dataclass(frozen=True)
class CovarianceTaskModel:
    """Source-derived second-order task-evidence directions.

    The directions are learned from train/validation subjects only. They are
    later applied to each target trial independently, without target labels or
    target-batch statistics.
    """

    directions: np.ndarray
    random_directions: np.ndarray
    alpha: float = 0.65
    task_low: float = 8.0
    task_high: float = 30.0
    filter_order: int = 5


def bandpass_epochs(
    x: np.ndarray,
    sfreq: float,
    low: float,
    high: float,
    *,
    order: int = 5,
) -> np.ndarray:
    sos = butter(
        int(order),
        [low / (sfreq / 2.0), high / (sfreq / 2.0)],
        btype="band",
        output="sos",
    )
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32, copy=False)


def _resolve_motor_idx(motor_idx: np.ndarray | None) -> np.ndarray:
    return MOTOR_IDX if motor_idx is None else np.asarray(motor_idx, dtype=int)


def remove_task_erd_ers(
    x: np.ndarray,
    sfreq: float,
    *,
    motor_idx: np.ndarray | None = None,
    low: float = 8.0,
    high: float = 30.0,
    filter_order: int = 5,
) -> np.ndarray:
    out = x.copy()
    idx = _resolve_motor_idx(motor_idx)
    motor = out[:, idx, :]
    out[:, idx, :] = motor - bandpass_epochs(
        motor, sfreq, low, high, order=filter_order
    )
    return out.astype(np.float32, copy=False)


def _match_trial_delta_norm(
    x: np.ndarray,
    candidate: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Scale a control perturbation to the target perturbation norm per trial."""
    candidate_delta = candidate.astype(np.float64) - x.astype(np.float64)
    target_delta = target.astype(np.float64) - x.astype(np.float64)
    candidate_norm = np.linalg.norm(candidate_delta.reshape(len(x), -1), axis=1)
    target_norm = np.linalg.norm(target_delta.reshape(len(x), -1), axis=1)
    scale = target_norm / np.maximum(candidate_norm, 1e-12)
    matched = x.astype(np.float64) + candidate_delta * scale[:, None, None]
    return matched.astype(np.float32, copy=False)


def _spatial_permutation_control(
    x: np.ndarray,
    target: np.ndarray,
    *,
    shift: int,
) -> np.ndarray:
    """Permute only the spatial placement of a target perturbation.

    Channel permutation preserves trial-wise perturbation energy, temporal
    spectrum, and the eigenvalues of the perturbation covariance matrix.
    """
    target_delta = target.astype(np.float64) - x.astype(np.float64)
    control_delta = np.roll(target_delta, shift=shift, axis=1)
    return (x.astype(np.float64) + control_delta).astype(np.float32, copy=False)


def remove_artifact_low_frequency(
    x: np.ndarray,
    sfreq: float,
    *,
    strength: float = 1.0,
    low: float = 0.5,
    high: float = 4.0,
    filter_order: int = 5,
) -> np.ndarray:
    out = x.copy()
    component = bandpass_epochs(out, sfreq, low, high, order=filter_order)
    out = out - float(strength) * component
    return out.astype(np.float32, copy=False)


def remove_artifact_muscle_band(
    x: np.ndarray,
    sfreq: float,
    *,
    strength: float = 1.0,
    low: float = 30.0,
    high: float = 40.0,
    filter_order: int = 5,
) -> np.ndarray:
    out = x.copy()
    component = bandpass_epochs(out, sfreq, low, high, order=filter_order)
    out = out - float(strength) * component
    return out.astype(np.float32, copy=False)


def remove_artifact_proxy(x: np.ndarray, sfreq: float) -> np.ndarray:
    out = remove_artifact_low_frequency(x, sfreq)
    high = bandpass_epochs(x, sfreq, 30.0, 40.0)
    out = out - high
    return out.astype(np.float32, copy=False)


def artifact_matched_control(x: np.ndarray, sfreq: float) -> np.ndarray:
    """Frequency- and energy-matched artifact control with permuted spatial pattern."""
    target = remove_artifact_proxy(x, sfreq)
    return _spatial_permutation_control(x, target, shift=1)


def negative_random_band_control(
    x: np.ndarray,
    sfreq: float,
    *,
    motor_idx: np.ndarray | None = None,
) -> np.ndarray:
    target = remove_task_erd_ers(x, sfreq, motor_idx=motor_idx)
    return _spatial_permutation_control(x, target, shift=5)


def negative_nonmotor_attenuation(
    x: np.ndarray,
    sfreq: float,
    *,
    nonmotor_idx: np.ndarray | None = None,
) -> np.ndarray:
    del sfreq
    out = x.copy()
    idx = NON_MOTOR_IDX if nonmotor_idx is None else np.asarray(nonmotor_idx, dtype=int)
    if len(idx):
        out[:, idx, :] *= 0.95
    return out.astype(np.float32, copy=False)


def _trace_normalized_cov(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=-1, keepdims=True)
    cov = centered @ np.swapaxes(centered, -1, -2)
    cov = cov / max(centered.shape[-1] - 1, 1)
    trace = np.trace(cov, axis1=-2, axis2=-1)
    return cov / (trace[:, None, None] + 1e-6)


def _orthonormalize(mat: np.ndarray, rank: int) -> np.ndarray:
    if mat.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    q, _ = np.linalg.qr(mat)
    return q[:, :rank].astype(np.float32, copy=False)


def fit_covariance_task_model(
    x_source: np.ndarray,
    y_source: np.ndarray,
    sfreq: float,
    *,
    rank: int = 4,
    alpha: float = 0.65,
    task_low: float = 8.0,
    task_high: float = 30.0,
    filter_order: int = 5,
    random_seed: int = 20260706,
) -> CovarianceTaskModel:
    """Learn source-only task covariance directions for CovarianceTaskCF.

    The model summarizes class-conditioned band-limited covariance contrasts.
    It intentionally uses labels only from source train/validation subjects.
    """
    band = bandpass_epochs(
        x_source, sfreq, task_low, task_high, order=filter_order
    )
    cov = _trace_normalized_cov(band)
    mean_cov = cov.mean(axis=0)
    scatter = np.zeros_like(mean_cov)
    for cls in np.unique(y_source):
        cls_cov = cov[y_source == cls]
        if len(cls_cov) == 0:
            continue
        delta = cls_cov.mean(axis=0) - mean_cov
        scatter += delta @ delta.T
    scatter = 0.5 * (scatter + scatter.T)
    _, eigvecs = np.linalg.eigh(scatter)
    directions = eigvecs[:, ::-1][:, :rank].astype(np.float32, copy=False)

    rng = np.random.default_rng(random_seed)
    random_raw = rng.normal(size=(directions.shape[0], rank)).astype(np.float32)
    if directions.shape[0] > 0:
        # Make the control less aligned with the task directions before QR.
        random_raw = random_raw - directions @ (directions.T @ random_raw)
    random_directions = _orthonormalize(random_raw, rank)
    if random_directions.shape != directions.shape:
        random_directions = eigvecs[:, :rank].astype(np.float32, copy=False)
    return CovarianceTaskModel(
        directions=directions,
        random_directions=random_directions,
        alpha=float(alpha),
        task_low=float(task_low),
        task_high=float(task_high),
        filter_order=int(filter_order),
    )


def _attenuate_band_subspace(
    x: np.ndarray,
    sfreq: float,
    directions: np.ndarray,
    alpha: float,
    *,
    low: float = 8.0,
    high: float = 30.0,
    filter_order: int = 5,
) -> np.ndarray:
    if directions.size == 0:
        return x.astype(np.float32, copy=True)
    band = bandpass_epochs(x, sfreq, low, high, order=filter_order)
    projected = np.einsum("cr,nrt->nct", directions, np.einsum("cr,nct->nrt", directions, band))
    out = x - float(alpha) * projected
    return out.astype(np.float32, copy=False)


def covariance_task_counterfactual(x: np.ndarray, sfreq: float, model: CovarianceTaskModel) -> np.ndarray:
    return _attenuate_band_subspace(
        x,
        sfreq,
        model.directions,
        model.alpha,
        low=model.task_low,
        high=model.task_high,
        filter_order=model.filter_order,
    )


def covariance_negative_control(x: np.ndarray, sfreq: float, model: CovarianceTaskModel) -> np.ndarray:
    target = covariance_task_counterfactual(x, sfreq, model)
    return _spatial_permutation_control(x, target, shift=7)


def remove_first_second_order_task_evidence(
    x: np.ndarray,
    sfreq: float,
    model: CovarianceTaskModel,
    *,
    motor_idx: np.ndarray | None = None,
) -> np.ndarray:
    return covariance_task_counterfactual(
        remove_task_erd_ers(
            x,
            sfreq,
            motor_idx=motor_idx,
            low=model.task_low,
            high=model.task_high,
            filter_order=model.filter_order,
        ),
        sfreq,
        model,
    )


def covariance_task_strength_raw(
    x: np.ndarray,
    sfreq: float,
    model: CovarianceTaskModel,
) -> np.ndarray:
    if model.directions.size == 0:
        return np.zeros(len(x), dtype=np.float32)
    band = bandpass_epochs(
        x,
        sfreq,
        model.task_low,
        model.task_high,
        order=model.filter_order,
    )
    projected = np.einsum("cr,nct->nrt", model.directions, band)
    return np.log(np.var(projected, axis=2) + 1e-8).mean(axis=1).astype(np.float32)


def _safe_z01(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    z = (values - float(mean)) / (float(std) + 1e-8)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def task_strength_raw(
    x: np.ndarray,
    sfreq: float,
    *,
    motor_idx: np.ndarray | None = None,
) -> np.ndarray:
    motor = x[:, _resolve_motor_idx(motor_idx), :]
    band = bandpass_epochs(motor, sfreq, 8.0, 30.0)
    return np.log(np.var(band, axis=2) + 1e-8).mean(axis=1).astype(np.float32)


def artifact_strength_raw(x: np.ndarray, sfreq: float) -> np.ndarray:
    low = bandpass_epochs(x, sfreq, 0.5, 4.0)
    high = bandpass_epochs(x, sfreq, 30.0, 40.0)
    amp = np.max(np.abs(x), axis=(1, 2))
    score = (
        np.log(np.var(low, axis=2) + 1e-8).mean(axis=1)
        + np.log(np.var(high, axis=2) + 1e-8).mean(axis=1)
        + 0.1 * amp
    )
    return score.astype(np.float32)


def normalize_strength_with_validation(test_values: np.ndarray, val_values: np.ndarray) -> np.ndarray:
    return _safe_z01(test_values, float(np.mean(val_values)), float(np.std(val_values)))
