from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("_MNE_FAKE_HOME_DIR", str(ROOT / ".mne_local"))

from conditional_geometry_matching_analysis import (  # noqa: E402
    base_view_context,
    fit_source_reference,
    matching_scale,
    scalar_view_metrics,
)
from counterfactual_operator_validation import complete_view_features  # noqa: E402
from counterfactual_ops import (  # noqa: E402
    CovarianceTaskModel,
    bandpass_epochs,
    covariance_task_counterfactual,
    remove_artifact_low_frequency,
    remove_artifact_muscle_band,
    remove_task_erd_ers,
)
from openbmi_dataset import cache_path  # noqa: E402
from train_audit_sota_loso import (  # noqa: E402
    ARCHITECTURE_MODEL_BUILDERS,
    collect_logits,
    probs_from_logits,
    select_temperature,
    set_seed,
    train_model,
)


MODELS = ("eegnet", "fbcnet", "eegconformer", "agtcnet")
SEEDS = (2026, 2027, 2028)
SPLIT_SEED = 20270718
METRIC_NAMES = (
    "energy",
    "spectrum",
    "covariance",
    "spatial_laplacian",
    "low_phase",
    "muscle_phase",
    "source_distance",
)


def file_sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class FixedSubjectSplit:
    train_subjects: tuple[int, ...]
    val_subjects: tuple[int, ...]
    test_subjects: tuple[int, ...]
    split_seed: int


def fixed_subject_split(seed: int = SPLIT_SEED) -> FixedSubjectSplit:
    permutation = np.random.default_rng(seed).permutation(np.arange(1, 55))
    return FixedSubjectSplit(
        train_subjects=tuple(sorted(int(v) for v in permutation[:34])),
        val_subjects=tuple(sorted(int(v) for v in permutation[34:44])),
        test_subjects=tuple(sorted(int(v) for v in permutation[44:])),
        split_seed=seed,
    )


def montage_coordinates(ch_names: tuple[str, ...]) -> np.ndarray:
    import mne

    montage = mne.channels.make_standard_montage("standard_1005")
    positions = montage.get_positions()["ch_pos"]
    aliases = {name.upper(): name for name in positions}
    missing = [name for name in ch_names if name.upper() not in aliases]
    if missing:
        raise ValueError(f"OpenBMI channels missing from standard_1005: {missing}")
    return np.asarray([positions[aliases[name.upper()]] for name in ch_names], dtype=float)


def _source_to_output_to_index(source_to_output: np.ndarray) -> np.ndarray:
    permutation = np.empty_like(source_to_output)
    permutation[source_to_output] = np.arange(len(source_to_output))
    return permutation


def geometry_permutations(xyz: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    centered = xyz - xyz.mean(axis=0, keepdims=True)
    transforms: list[tuple[str, np.ndarray]] = []
    lr = centered.copy()
    lr[:, 0] *= -1
    ap = centered.copy()
    ap[:, 1] *= -1
    transforms.extend((("geom_lr_reflect", lr), ("geom_ap_reflect", ap)))
    for degrees in (-60, -30, 30, 60, 180):
        angle = np.deg2rad(degrees)
        rotation = np.asarray(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        transforms.append((f"geom_rot_{degrees:+d}", centered @ rotation.T))

    permutations = []
    names = []
    for name, transformed in transforms:
        moved = transformed + xyz.mean(axis=0, keepdims=True)
        cost = np.linalg.norm(moved[:, None, :] - xyz[None, :, :], axis=2)
        source, output = linear_sum_assignment(cost)
        source_to_output = np.empty(len(xyz), dtype=int)
        source_to_output[source] = output
        permutation = _source_to_output_to_index(source_to_output)
        if sorted(permutation.tolist()) != list(range(len(xyz))):
            raise ValueError(f"Invalid geometry permutation {name}")
        permutations.append(permutation)
        names.append(name)
    return np.stack(permutations), tuple(names)


def graph_laplacian(xyz: np.ndarray) -> np.ndarray:
    distance = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    positive = distance[distance > 0]
    sigma = float(np.median(positive))
    weight = np.exp(-(distance**2) / (2.0 * sigma**2))
    np.fill_diagonal(weight, 0.0)
    nearest = np.argsort(distance, axis=1)[:, 1:6]
    mask = np.zeros_like(weight, dtype=bool)
    mask[np.arange(len(xyz))[:, None], nearest] = True
    mask |= mask.T
    weight *= mask
    return np.diag(weight.sum(axis=1)) - weight


def control_views(
    base: np.ndarray, target: np.ndarray, permutations: np.ndarray
) -> np.ndarray:
    delta = target.astype(np.float32, copy=False) - base.astype(np.float32, copy=False)
    return np.stack([base + delta[:, permutation, :] for permutation in permutations], axis=1)


def probability_distance(p_base: np.ndarray, p_view: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(p_base - p_view).sum(axis=1)


def natural_emg_strength(emg: np.ndarray, sfreq: float, batch_size: int = 64) -> np.ndarray:
    values = []
    for start in range(0, len(emg), batch_size):
        band = bandpass_epochs(
            np.asarray(emg[start : start + batch_size]), sfreq, 30.0, 40.0
        )
        values.append(np.log(np.var(band, axis=2) + 1e-8).mean(axis=1))
    return np.concatenate(values).astype(np.float32, copy=False)


def natural_eeg_muscle_band_strength(
    x: np.ndarray, sfreq: float, batch_size: int = 64
) -> np.ndarray:
    values = []
    for start in range(0, len(x), batch_size):
        band = bandpass_epochs(
            np.asarray(x[start : start + batch_size]), sfreq, 30.0, 40.0
        )
        values.append(np.log(np.var(band, axis=2) + 1e-8).mean(axis=1))
    return np.concatenate(values).astype(np.float32, copy=False)


def natural_task_lateralization(
    x: np.ndarray,
    y: np.ndarray,
    *,
    c3_index: int,
    c4_index: int,
    sfreq: float,
    batch_size: int = 64,
) -> np.ndarray:
    values = []
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        motor = np.asarray(x[start:stop])[:, [c3_index, c4_index], :]
        band = bandpass_epochs(motor, sfreq, 8.0, 30.0)
        log_power = np.log(np.var(band, axis=2) + 1e-8)
        labels = np.asarray(y[start:stop])
        # y=0 is right hand: contralateral C3 attenuation yields C4-C3 > 0.
        # y=1 is left hand: contralateral C4 attenuation yields C3-C4 > 0.
        right = log_power[:, 1] - log_power[:, 0]
        left = log_power[:, 0] - log_power[:, 1]
        values.append(np.where(labels == 0, right, left))
    return np.concatenate(values).astype(np.float32, copy=False)


def within_subject_session_zscore(
    values: np.ndarray, subjects: np.ndarray, sessions: np.ndarray
) -> np.ndarray:
    result = np.empty_like(values, dtype=np.float32)
    for subject in np.unique(subjects):
        for session in np.unique(sessions):
            mask = (subjects == subject) & (sessions == session)
            if not np.any(mask):
                continue
            part = values[mask]
            result[mask] = (part - part.mean()) / max(float(part.std()), 1e-8)
    return result


def _normalize_in_place(
    x_train: np.ndarray, x_val: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    std = x_train.std(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-6)
    for array in (x_train, x_val, x_test):
        array -= mean
        array /= std
    return mean, std


def materialize_split_arrays(
    cache_root: Path, work_root: Path, split: FixedSubjectSplit
) -> tuple[dict[str, np.ndarray], tuple[str, ...], float, np.ndarray, np.ndarray]:
    """Build disk-backed split arrays and source-only normalization statistics."""
    work_root.mkdir(parents=True, exist_ok=True)
    split_subjects = {
        "train": set(split.train_subjects),
        "val": set(split.val_subjects),
        "test": set(split.test_subjects),
    }
    counts = {name: len(subjects) * 2 * 100 for name, subjects in split_subjects.items()}
    arrays: dict[str, np.ndarray] = {}
    for name, count in counts.items():
        arrays[f"x_{name}"] = np.lib.format.open_memmap(
            work_root / f"x_{name}.npy", mode="w+", dtype=np.float32, shape=(count, 62, 1000)
        )
        for field in ("y", "subject", "session", "order"):
            arrays[f"{field}_{name}"] = np.lib.format.open_memmap(
                work_root / f"{field}_{name}.npy", mode="w+", dtype=np.int64, shape=(count,)
            )
    for field in (
        "natural_emg",
        "natural_eeg_muscle",
        "natural_task_lateralization",
    ):
        arrays[f"{field}_test"] = np.lib.format.open_memmap(
            work_root / f"{field}_test.npy",
            mode="w+",
            dtype=np.float32,
            shape=(counts["test"],),
        )

    offsets = {name: 0 for name in counts}
    channel_reference: tuple[str, ...] | None = None
    sfreq_reference: float | None = None
    channel_sum = np.zeros(62, dtype=np.float64)
    channel_sumsq = np.zeros(62, dtype=np.float64)
    train_values = 0
    global_order = 0
    for session in (1, 2):
        for subject in range(1, 55):
            split_name = next(
                name for name, subjects in split_subjects.items() if subject in subjects
            )
            path = cache_path(cache_root, subject, session)
            if not path.exists():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as data:
                x = data["x"].astype(np.float32, copy=True)
                emg = data["emg"].astype(np.float32, copy=True)
                y = data["y"].astype(np.int64, copy=True)
                channels = tuple(data["ch_names"].tolist())
                sfreq = float(data["sfreq"])
            if channel_reference is None:
                channel_reference = channels
                sfreq_reference = sfreq
            if channels != channel_reference or sfreq != sfreq_reference:
                raise ValueError(f"Inconsistent OpenBMI cache metadata in {path}")
            start = offsets[split_name]
            stop = start + len(y)
            arrays[f"x_{split_name}"][start:stop] = x
            arrays[f"y_{split_name}"][start:stop] = y
            arrays[f"subject_{split_name}"][start:stop] = subject
            arrays[f"session_{split_name}"][start:stop] = session
            arrays[f"order_{split_name}"][start:stop] = np.arange(
                global_order, global_order + len(y), dtype=np.int64
            )
            if split_name == "test":
                c3_index = next(
                    index for index, name in enumerate(channels) if name.upper() == "C3"
                )
                c4_index = next(
                    index for index, name in enumerate(channels) if name.upper() == "C4"
                )
                arrays["natural_emg_test"][start:stop] = natural_emg_strength(
                    emg, sfreq
                )
                arrays["natural_eeg_muscle_test"][start:stop] = (
                    natural_eeg_muscle_band_strength(x, sfreq)
                )
                arrays["natural_task_lateralization_test"][start:stop] = (
                    natural_task_lateralization(
                        x,
                        y,
                        c3_index=c3_index,
                        c4_index=c4_index,
                        sfreq=sfreq,
                    )
                )
            offsets[split_name] = stop
            global_order += len(y)
            if split_name == "train":
                channel_sum += x.sum(axis=(0, 2), dtype=np.float64)
                channel_sumsq += np.square(x, dtype=np.float64).sum(axis=(0, 2))
                train_values += x.shape[0] * x.shape[2]
    if offsets != counts:
        raise ValueError(f"Incomplete split materialization: {offsets} != {counts}")
    assert channel_reference is not None and sfreq_reference is not None
    mean = (channel_sum / train_values).astype(np.float32)[None, :, None]
    variance = channel_sumsq / train_values - np.square(mean.squeeze(), dtype=np.float64)
    std = np.sqrt(np.maximum(variance, 1e-12)).astype(np.float32)[None, :, None]
    for split_name in counts:
        x = arrays[f"x_{split_name}"]
        for start in range(0, len(x), 32):
            stop = min(start + 32, len(x))
            x[start:stop] = (x[start:stop] - mean) / np.maximum(std, 1e-6)
        x.flush()
    return arrays, channel_reference, sfreq_reference, mean, std


def fit_covariance_task_model_streaming(
    arrays: tuple[tuple[np.ndarray, np.ndarray], ...],
    sfreq: float,
    *,
    rank: int = 4,
    alpha: float = 0.65,
    random_seed: int = 20260706,
    batch_size: int = 32,
) -> CovarianceTaskModel:
    """Exact class-mean covariance construction with bounded filter memory."""
    class_sums: dict[int, np.ndarray] = {}
    class_counts: dict[int, int] = {}
    total_sum: np.ndarray | None = None
    total_count = 0
    for x, y in arrays:
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            band = bandpass_epochs(np.asarray(x[start:stop]), sfreq, 8.0, 30.0)
            centered = band - band.mean(axis=-1, keepdims=True)
            covariance = centered @ np.swapaxes(centered, -1, -2)
            covariance /= max(centered.shape[-1] - 1, 1)
            trace = np.trace(covariance, axis1=-2, axis2=-1)
            covariance /= trace[:, None, None] + 1e-6
            if total_sum is None:
                total_sum = np.zeros_like(covariance[0], dtype=np.float64)
            total_sum += covariance.sum(axis=0, dtype=np.float64)
            total_count += len(covariance)
            labels = np.asarray(y[start:stop])
            for label in np.unique(labels):
                selected = covariance[labels == label]
                label_int = int(label)
                class_sums.setdefault(
                    label_int, np.zeros_like(covariance[0], dtype=np.float64)
                )
                class_sums[label_int] += selected.sum(axis=0, dtype=np.float64)
                class_counts[label_int] = class_counts.get(label_int, 0) + len(selected)
    if total_sum is None or total_count == 0:
        raise ValueError("No source trials for covariance task model")
    mean_covariance = total_sum / total_count
    scatter = np.zeros_like(mean_covariance)
    for label, covariance_sum in class_sums.items():
        delta = covariance_sum / class_counts[label] - mean_covariance
        scatter += delta @ delta.T
    scatter = 0.5 * (scatter + scatter.T)
    _, eigenvectors = np.linalg.eigh(scatter)
    directions = eigenvectors[:, ::-1][:, :rank].astype(np.float32, copy=False)
    rng = np.random.default_rng(random_seed)
    random_raw = rng.normal(size=directions.shape).astype(np.float32)
    random_raw -= directions @ (directions.T @ random_raw)
    random_directions, _ = np.linalg.qr(random_raw)
    random_directions = random_directions[:, :rank].astype(np.float32, copy=False)
    return CovarianceTaskModel(
        directions=directions,
        random_directions=random_directions,
        alpha=alpha,
    )


def remove_materialized_arrays(work_root: Path, output_root: Path) -> None:
    resolved = work_root.resolve()
    output_resolved = output_root.resolve()
    if resolved.parent != output_resolved or resolved.name != "materialized_normalized_arrays":
        raise ValueError(f"Refusing to clean unexpected materialized path: {resolved}")
    for path in resolved.iterdir():
        if path.is_file() and path.suffix == ".npy":
            path.unlink()
        else:
            raise ValueError(f"Unexpected materialized artifact: {path}")
    resolved.rmdir()


def _metrics_for_views(
    base: np.ndarray,
    target: np.ndarray,
    controls: np.ndarray,
    *,
    sfreq: float,
    laplacian: np.ndarray,
    source_reference: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    context = base_view_context(base, sfreq, laplacian)
    target_metrics = scalar_view_metrics(
        base, target, sfreq, laplacian, source_reference, context
    )
    control_metrics = np.stack(
        [
            scalar_view_metrics(
                base,
                controls[:, index],
                sfreq,
                laplacian,
                source_reference,
                context,
            )
            for index in range(controls.shape[1])
        ],
        axis=1,
    )
    return target_metrics, control_metrics


def fit_matching_scales(
    x_val: np.ndarray,
    *,
    sfreq: float,
    permutations: np.ndarray,
    laplacian: np.ndarray,
    source_reference: tuple[np.ndarray, np.ndarray],
    max_trials: int = 256,
) -> dict[str, np.ndarray]:
    index = np.linspace(0, len(x_val) - 1, min(max_trials, len(x_val)), dtype=int)
    base = x_val[index]
    scales = {}
    for band, operator in (
        ("low", remove_artifact_low_frequency),
        ("muscle", remove_artifact_muscle_band),
    ):
        target = operator(base, sfreq)
        controls = control_views(base, target, permutations)
        target_metrics, control_metrics = _metrics_for_views(
            base,
            target,
            controls,
            sfreq=sfreq,
            laplacian=laplacian,
            source_reference=source_reference,
        )
        scales[band] = matching_scale(target_metrics, control_metrics)
    return scales


def select_controls_and_diagnostics(
    base: np.ndarray,
    *,
    sfreq: float,
    permutations: np.ndarray,
    laplacian: np.ndarray,
    source_reference: tuple[np.ndarray, np.ndarray],
    scales: dict[str, np.ndarray],
    top_k: int,
    batch_size: int = 16,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    selected = {"low": [], "muscle": []}
    diagnostics: list[dict] = []
    for start in range(0, len(base), batch_size):
        batch = base[start : start + batch_size]
        for band, operator in (
            ("low", remove_artifact_low_frequency),
            ("muscle", remove_artifact_muscle_band),
        ):
            target = operator(batch, sfreq)
            controls = control_views(batch, target, permutations)
            target_metrics, control_metrics = _metrics_for_views(
                batch,
                target,
                controls,
                sfreq=sfreq,
                laplacian=laplacian,
                source_reference=source_reference,
            )
            standardized = (control_metrics - target_metrics[:, None, :]) / scales[
                band
            ][None, None, :]
            distance = np.sqrt(np.mean(standardized**2, axis=2))
            chosen = np.argsort(distance, axis=1)[:, :top_k]
            selected[band].append(chosen)
            selected_metrics = np.take_along_axis(
                control_metrics, chosen[:, :, None], axis=1
            ).mean(axis=1)
            all_metrics = control_metrics.mean(axis=1)
            for metric_index, metric in enumerate(METRIC_NAMES):
                target_value = target_metrics[:, metric_index]
                selected_gap = np.abs(
                    selected_metrics[:, metric_index] - target_value
                )
                all_gap = np.abs(all_metrics[:, metric_index] - target_value)
                for local_index in range(len(batch)):
                    diagnostics.append(
                        {
                            "trial_index": start + local_index,
                            "band": band,
                            "metric": metric,
                            "selected_gap": float(selected_gap[local_index]),
                            "all_gap": float(all_gap[local_index]),
                        }
                    )
    return (
        {name: np.concatenate(parts) for name, parts in selected.items()},
        pd.DataFrame(diagnostics),
    )


def audit_session(
    model: torch.nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    trial_order: np.ndarray,
    emg_strength_z: np.ndarray,
    eeg_muscle_strength_z: np.ndarray,
    task_lateralization_z: np.ndarray,
    *,
    session: int,
    model_id: str,
    seed: int,
    temperature: float,
    cov_task_model: object,
    motor_idx: np.ndarray,
    permutations: np.ndarray,
    selected: dict[str, np.ndarray],
    sfreq: float,
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    rows = []
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        base = x[start:stop]
        base_logits = collect_logits(model, base, device, batch_size=batch_size)
        p_base = probs_from_logits(base_logits, temperature)

        erd = remove_task_erd_ers(base, sfreq, motor_idx=motor_idx)
        cov = covariance_task_counterfactual(base, sfreq, cov_task_model)
        p_erd = probs_from_logits(
            collect_logits(model, erd, device, batch_size=batch_size), temperature
        )
        p_cov = probs_from_logits(
            collect_logits(model, cov, device, batch_size=batch_size), temperature
        )
        td = 0.5 * (
            probability_distance(p_base, p_erd)
            + probability_distance(p_base, p_cov)
        )

        band_values: dict[str, np.ndarray] = {}
        for band, operator in (
            ("low", remove_artifact_low_frequency),
            ("muscle", remove_artifact_muscle_band),
        ):
            target = operator(base, sfreq)
            controls = control_views(base, target, permutations)
            p_target = probs_from_logits(
                collect_logits(model, target, device, batch_size=batch_size),
                temperature,
            )
            ar = probability_distance(p_base, p_target)
            responses = []
            for control_index in range(controls.shape[1]):
                p_control = probs_from_logits(
                    collect_logits(
                        model,
                        controls[:, control_index],
                        device,
                        batch_size=batch_size,
                    ),
                    temperature,
                )
                responses.append(probability_distance(p_base, p_control))
            responses_array = np.stack(responses, axis=1)
            chosen = selected[band][start:stop]
            matched = np.take_along_axis(responses_array, chosen, axis=1).mean(axis=1)
            signed = ar - matched
            band_values[f"AR_{band}"] = ar
            band_values[f"control_{band}"] = matched
            band_values[f"A_{band}_signed"] = signed
            band_values[f"A_{band}"] = np.abs(signed)

        predictions = p_base.argmax(axis=1)
        for local_index in range(len(base)):
            rows.append(
                {
                    "model_id": model_id,
                    "seed": seed,
                    "session": session,
                    "trial_order": int(trial_order[start + local_index]),
                    "subject": int(subjects[start + local_index]),
                    "y_true": int(y[start + local_index]),
                    "y_pred": int(predictions[local_index]),
                    "max_probability": float(p_base[local_index].max()),
                    "natural_emg_strength_z": float(
                        emg_strength_z[start + local_index]
                    ),
                    "natural_eeg_muscle_strength_z": float(
                        eeg_muscle_strength_z[start + local_index]
                    ),
                    "natural_task_lateralization_z": float(
                        task_lateralization_z[start + local_index]
                    ),
                    "TD": float(td[local_index]),
                    "AR_low": float(band_values["AR_low"][local_index]),
                    "AR_muscle": float(band_values["AR_muscle"][local_index]),
                    "control_low": float(band_values["control_low"][local_index]),
                    "control_muscle": float(
                        band_values["control_muscle"][local_index]
                    ),
                    "A_low_signed": float(
                        band_values["A_low_signed"][local_index]
                    ),
                    "A_muscle_signed": float(
                        band_values["A_muscle_signed"][local_index]
                    ),
                    "A_low": float(band_values["A_low"][local_index]),
                    "A_muscle": float(band_values["A_muscle"][local_index]),
                }
            )
    return pd.DataFrame(rows)


def summarize_trials(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    coordinate_columns = ["TD", "AR_low", "AR_muscle", "A_low", "A_muscle"]
    for (model_id, seed, session), part in trials.groupby(
        ["model_id", "seed", "session"]
    ):
        row = {
            "model_id": model_id,
            "seed": int(seed),
            "session": int(session),
            "n_trials": int(len(part)),
            "accuracy": float(accuracy_score(part.y_true, part.y_pred)),
            "balanced_accuracy": float(
                balanced_accuracy_score(part.y_true, part.y_pred)
            ),
            "kappa": float(cohen_kappa_score(part.y_true, part.y_pred)),
        }
        row.update({column: float(part[column].mean()) for column in coordinate_columns})
        rows.append(row)
    return pd.DataFrame(rows)


def natural_construct_analysis(trials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    endpoints = (
        ("AR_muscle", "natural_emg_strength_z"),
        ("control_muscle", "natural_emg_strength_z"),
        ("A_muscle", "natural_emg_strength_z"),
        ("AR_muscle", "natural_eeg_muscle_strength_z"),
        ("control_muscle", "natural_eeg_muscle_strength_z"),
        ("A_muscle", "natural_eeg_muscle_strength_z"),
        ("TD", "natural_task_lateralization_z"),
    )
    for keys, part in trials.groupby(["model_id", "seed", "session", "subject"]):
        model_id, seed, session, subject = keys
        for coordinate, construct in endpoints:
            pooled = spearmanr(part[coordinate], part[construct])
            common = {
                "model_id": model_id,
                "seed": int(seed),
                "session": int(session),
                "subject": int(subject),
                "coordinate": coordinate,
                "construct": construct,
                "n_trials": int(len(part)),
            }
            rows.append(
                {
                    **common,
                    "analysis_mode": "pooled_trials",
                    "spearman_rho": float(pooled.statistic),
                    "p_value": float(pooled.pvalue),
                }
            )
            class_rhos = []
            class_weights = []
            for label, class_part in part.groupby("y_true"):
                result = spearmanr(class_part[coordinate], class_part[construct])
                if np.isfinite(result.statistic):
                    class_rhos.append(float(result.statistic))
                    class_weights.append(max(int(len(class_part)) - 3, 1))
            if class_rhos:
                clipped = np.clip(np.asarray(class_rhos), -0.999999, 0.999999)
                stratified = float(
                    np.tanh(np.average(np.arctanh(clipped), weights=class_weights))
                )
            else:
                stratified = float("nan")
            rows.append(
                {
                    **common,
                    "analysis_mode": "class_stratified",
                    "spearman_rho": stratified,
                    "p_value": float("nan"),
                }
            )
    subject = pd.DataFrame(rows)
    summary = subject.groupby(
        ["model_id", "coordinate", "construct", "analysis_mode"], as_index=False
    ).agg(
        n_seed_session_subject_blocks=("spearman_rho", "size"),
        mean_rho=("spearman_rho", "mean"),
        median_rho=("spearman_rho", "median"),
        positive_fraction=("spearman_rho", lambda values: float(np.mean(values > 0))),
    )
    return subject, summary


def natural_signal_coupling_analysis(
    trials: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique_trials = trials.drop_duplicates("trial_order")
    rows = []
    for (session, subject), part in unique_trials.groupby(["session", "subject"]):
        result = spearmanr(
            part["natural_emg_strength_z"], part["natural_eeg_muscle_strength_z"]
        )
        rows.append(
            {
                "session": int(session),
                "subject": int(subject),
                "n_trials": int(len(part)),
                "emg_vs_eeg_muscle_band_rho": float(result.statistic),
                "p_value": float(result.pvalue),
            }
        )
    subject = pd.DataFrame(rows)
    summary = pd.DataFrame(
        [
            {
                "n_session_subject_blocks": int(len(subject)),
                "mean_rho": float(subject["emg_vs_eeg_muscle_band_rho"].mean()),
                "median_rho": float(subject["emg_vs_eeg_muscle_band_rho"].median()),
                "positive_fraction": float(
                    np.mean(subject["emg_vs_eeg_muscle_band_rho"] > 0)
                ),
            }
        ]
    )
    return subject, summary


def analyze_stability(
    summary: pd.DataFrame, bcic2a_summary: Path | None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    coordinates = ["TD", "AR_low", "AR_muscle", "A_low", "A_muscle"]
    wide = summary.pivot(index=["model_id", "seed"], columns="session")
    stability_rows = []
    for coordinate in coordinates:
        left = wide[(coordinate, 1)].to_numpy(float)
        right = wide[(coordinate, 2)].to_numpy(float)
        rho = spearmanr(left, right)
        stability_rows.append(
            {
                "analysis": "OpenBMI session1_vs_session2",
                "coordinate": coordinate,
                "n_checkpoints": len(left),
                "spearman_rho": float(rho.statistic),
                "p_value": float(rho.pvalue),
                "mean_absolute_change": float(np.mean(np.abs(right - left))),
            }
        )
    stability = pd.DataFrame(stability_rows)

    shift_rows = []
    ba_loss = wide[("balanced_accuracy", 1)].to_numpy(float) - wide[
        ("balanced_accuracy", 2)
    ].to_numpy(float)
    for coordinate in coordinates:
        rho = spearmanr(wide[(coordinate, 1)].to_numpy(float), ba_loss)
        shift_rows.append(
            {
                "coordinate": coordinate,
                "n_checkpoints": len(ba_loss),
                "session1_coordinate_vs_ba_loss_rho": float(rho.statistic),
                "p_value": float(rho.pvalue),
                "mean_ba_loss": float(np.mean(ba_loss)),
            }
        )
    shift = pd.DataFrame(shift_rows)

    cross_rows = []
    if bcic2a_summary is not None and bcic2a_summary.exists():
        bcic = pd.read_csv(bcic2a_summary)
        openbmi = summary.groupby("model_id", as_index=False)[coordinates].mean()
        merged = openbmi.merge(
            bcic[
                [
                    "model_id",
                    "TD_prob",
                    "AR_low_prob",
                    "AR_muscle_prob",
                    "A_low_prob",
                    "A_muscle_prob",
                ]
            ],
            on="model_id",
            validate="one_to_one",
        )
        source_columns = {
            "TD": "TD_prob",
            "AR_low": "AR_low_prob",
            "AR_muscle": "AR_muscle_prob",
            "A_low": "A_low_prob",
            "A_muscle": "A_muscle_prob",
        }
        for coordinate, source in source_columns.items():
            rho = spearmanr(merged[coordinate], merged[source])
            cross_rows.append(
                {
                    "coordinate": coordinate,
                    "n_models": int(len(merged)),
                    "bcic2a_vs_openbmi_rho": float(rho.statistic),
                    "p_value": float(rho.pvalue),
                }
            )
    return stability, shift, pd.DataFrame(cross_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache-root", type=Path, default=Path("data/openbmi/processed_250hz_car")
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--audit-batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-materialized", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or Path("outputs/openbmi_external_validation") / time.strftime(
        "openbmi_ccrc_%Y%m%d_%H%M%S"
    )
    output.mkdir(parents=True, exist_ok=True)
    split = fixed_subject_split()
    (output / "subject_split.json").write_text(
        json.dumps(asdict(split), indent=2), encoding="utf-8"
    )
    implementation_files = (
        Path(__file__).resolve(),
        ROOT / "src" / "openbmi_dataset.py",
        ROOT / "src" / "counterfactual_ops.py",
        ROOT / "src" / "conditional_geometry_matching_analysis.py",
        ROOT / "src" / "train_audit_sota_loso.py",
        ROOT / "src" / "analyze_openbmi_external_validation.py",
    )
    cache_manifest = args.cache_root / "manifest.json"
    (output / "run_protocol.json").write_text(
        json.dumps(
            {
                "dataset": "OpenBMI / Lee2019_MI",
                "data_doi": "10.5524/100542",
                "subject_split": asdict(split),
                "models": [value.strip().lower() for value in args.models.split(",") if value],
                "seeds": [int(value) for value in args.seeds.split(",") if value],
                "epochs": args.epochs,
                "patience": args.patience,
                "batch_size": args.batch_size,
                "audit_batch_size": args.audit_batch_size,
                "top_k": args.top_k,
                "device": args.device,
                "implementation_sha256": {
                    str(path.relative_to(ROOT)): file_sha256(path)
                    for path in implementation_files
                },
                "cache_manifest": str(cache_manifest.resolve()),
                "cache_manifest_sha256": (
                    file_sha256(cache_manifest) if cache_manifest.exists() else None
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    materialized_root = output / "materialized_normalized_arrays"
    arrays, ch_names, sfreq, source_mean, source_std = materialize_split_arrays(
        args.cache_root, materialized_root, split
    )
    x_train, y_train = arrays["x_train"], arrays["y_train"]
    x_val, y_val = arrays["x_val"], arrays["y_val"]
    x_test, y_test = arrays["x_test"], arrays["y_test"]
    natural_emg_test = arrays["natural_emg_test"]
    natural_eeg_muscle_test = arrays["natural_eeg_muscle_test"]
    natural_task_lateralization_test = arrays["natural_task_lateralization_test"]
    test_subject = arrays["subject_test"]
    test_session = arrays["session_test"]
    test_order = arrays["order_test"]

    xyz = montage_coordinates(ch_names)
    permutations, permutation_names = geometry_permutations(xyz)
    laplacian = graph_laplacian(xyz)
    motor_idx = np.asarray(
        [next(i for i, name in enumerate(ch_names) if name.upper() == target) for target in ("C3", "CZ", "C4")],
        dtype=int,
    )
    emg_strength_z = within_subject_session_zscore(
        natural_emg_test, test_subject, test_session
    )
    eeg_muscle_strength_z = within_subject_session_zscore(
        natural_eeg_muscle_test, test_subject, test_session
    )
    task_lateralization_z = within_subject_session_zscore(
        natural_task_lateralization_test,
        test_subject,
        test_session,
    )
    source_index = np.linspace(0, len(x_train) - 1, min(512, len(x_train)), dtype=int)
    source_reference = fit_source_reference(
        complete_view_features(x_train[source_index], sfreq)
    )
    scales = fit_matching_scales(
        x_val,
        sfreq=sfreq,
        permutations=permutations,
        laplacian=laplacian,
        source_reference=source_reference,
    )
    cov_task_model = fit_covariance_task_model_streaming(
        ((x_train, y_train), (x_val, y_val)),
        sfreq,
        random_seed=20260706,
    )

    selections = {}
    diagnostic_frames = []
    selection_frames = []
    for session in (1, 2):
        mask = test_session == session
        selected, diagnostic = select_controls_and_diagnostics(
            x_test[mask],
            sfreq=sfreq,
            permutations=permutations,
            laplacian=laplacian,
            source_reference=source_reference,
            scales=scales,
            top_k=args.top_k,
        )
        selections[session] = selected
        local_index = diagnostic["trial_index"].to_numpy(dtype=int)
        diagnostic.insert(0, "session", session)
        diagnostic.insert(1, "subject", test_subject[mask][local_index])
        diagnostic.insert(2, "trial_order", test_order[mask][local_index])
        diagnostic_frames.append(diagnostic)
        for band, chosen in selected.items():
            selected_frame = pd.DataFrame(
                {
                    "session": session,
                    "subject": test_subject[mask],
                    "trial_order": test_order[mask],
                    "trial_index": np.arange(np.sum(mask), dtype=int),
                    "band": band,
                }
            )
            for rank in range(chosen.shape[1]):
                selected_frame[f"control_rank_{rank + 1}"] = chosen[:, rank]
            selection_frames.append(selected_frame)
    diagnostics = pd.concat(diagnostic_frames, ignore_index=True)
    diagnostics.to_csv(output / "geometry_final_view_diagnostics.csv", index=False)
    pd.concat(selection_frames, ignore_index=True).to_csv(
        output / "geometry_selected_controls.csv", index=False
    )
    diagnostic_summary = diagnostics.groupby(
        ["session", "band", "metric"], as_index=False
    ).agg(selected_gap=("selected_gap", "mean"), all_gap=("all_gap", "mean"))
    diagnostic_summary["relative_improvement"] = 1.0 - (
        diagnostic_summary.selected_gap / np.maximum(diagnostic_summary.all_gap, 1e-12)
    )
    diagnostic_summary.to_csv(
        output / "geometry_final_view_diagnostic_summary.csv", index=False
    )

    model_keys = tuple(value.strip().lower() for value in args.models.split(",") if value)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    unknown = sorted(set(model_keys) - set(ARCHITECTURE_MODEL_BUILDERS))
    if unknown:
        raise ValueError(f"Unknown architecture builders: {unknown}")
    device = torch.device(args.device)
    trial_frames = []
    training_rows = []
    trial_path = output / "openbmi_trial_audit.csv"
    training_path = output / "openbmi_training_summary.csv"
    if args.resume and trial_path.exists():
        trial_frames.append(pd.read_csv(trial_path))
    if args.resume and training_path.exists():
        training_rows = pd.read_csv(training_path).to_dict(orient="records")
    complete = {(row["model_id"], int(row["seed"])) for row in training_rows}

    for model_key in model_keys:
        model_id, builder = ARCHITECTURE_MODEL_BUILDERS[model_key]
        for seed in seeds:
            if (model_id, seed) in complete:
                print(f"[OpenBMI] skip {model_id} seed={seed}", flush=True)
                continue
            set_seed(seed)
            checkpoint = output / "checkpoints" / model_id / f"seed_{seed}.pt"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            model = builder(
                n_channels=x_train.shape[1], n_classes=2, n_times=x_train.shape[2]
            )
            if checkpoint.exists():
                payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
                model.load_state_dict(payload["state_dict"])
                train_info = payload["train_info"]
                model = model.to(device)
            else:
                print(f"[OpenBMI] train {model_id} seed={seed}", flush=True)
                model, train_info = train_model(
                    model,
                    x_train,
                    y_train,
                    x_val,
                    y_val,
                    device=device,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                    lr=9e-4,
                    weight_decay=1e-3,
                    optimizer_name="adam",
                    gradient_clip_val=3.0,
                    num_workers=0,
                    prefetch_factor=2,
                    scheduler_name="linear_warmup_cosine",
                    warmup_epochs=5,
                    t_max=args.epochs,
                    eta_min=1e-6,
                )
                torch.save(
                    {
                        "dataset": "OpenBMI / Lee2019_MI",
                        "model_id": model_id,
                        "model_key": model_key,
                        "builder": builder.__name__,
                        "architecture_specific_builder": True,
                        "seed": seed,
                        "state_dict": model.state_dict(),
                        "train_info": train_info,
                        "subject_split": asdict(split),
                        "source_mean": source_mean,
                        "source_std": source_std,
                        "channels": ch_names,
                        "sfreq": sfreq,
                    },
                    checkpoint,
                )
            temperature = select_temperature(collect_logits(model, x_val, device), y_val)
            for session in (1, 2):
                mask = test_session == session
                frame = audit_session(
                    model,
                    x_test[mask],
                    y_test[mask],
                    test_subject[mask],
                    test_order[mask],
                    emg_strength_z[mask],
                    eeg_muscle_strength_z[mask],
                    task_lateralization_z[mask],
                    session=session,
                    model_id=model_id,
                    seed=seed,
                    temperature=temperature,
                    cov_task_model=cov_task_model,
                    motor_idx=motor_idx,
                    permutations=permutations,
                    selected=selections[session],
                    sfreq=sfreq,
                    device=device,
                    batch_size=args.audit_batch_size,
                )
                trial_frames.append(frame)
            training_rows.append(
                {
                    "model_id": model_id,
                    "model_key": model_key,
                    "builder": builder.__name__,
                    "seed": seed,
                    "temperature": temperature,
                    "parameter_count": int(sum(p.numel() for p in model.parameters())),
                    "checkpoint": str(checkpoint),
                    "epochs_ran": train_info["epochs_ran"],
                    "best_val_loss": train_info["best_val_loss"],
                    "best_val_accuracy": train_info["best_val_accuracy"],
                }
            )
            pd.concat(trial_frames, ignore_index=True).to_csv(trial_path, index=False)
            pd.DataFrame(training_rows).to_csv(training_path, index=False)
            print(f"[OpenBMI] completed {model_id} seed={seed}", flush=True)

    trials = pd.concat(trial_frames, ignore_index=True)
    summary = summarize_trials(trials)
    summary.to_csv(output / "openbmi_checkpoint_session_summary.csv", index=False)
    model_summary = summary.groupby(["model_id", "session"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std"),
        TD=("TD", "mean"),
        AR_low=("AR_low", "mean"),
        AR_muscle=("AR_muscle", "mean"),
        A_low=("A_low", "mean"),
        A_muscle=("A_muscle", "mean"),
    )
    model_summary.to_csv(output / "openbmi_model_session_summary.csv", index=False)
    natural_subject, natural_summary = natural_construct_analysis(trials)
    natural_subject.to_csv(output / "openbmi_natural_construct_subject.csv", index=False)
    natural_summary.to_csv(output / "openbmi_natural_construct_summary.csv", index=False)
    coupling_subject, coupling_summary = natural_signal_coupling_analysis(trials)
    coupling_subject.to_csv(output / "openbmi_natural_signal_coupling_subject.csv", index=False)
    coupling_summary.to_csv(output / "openbmi_natural_signal_coupling_summary.csv", index=False)
    stability, shift, cross = analyze_stability(
        summary,
        ROOT
        / "outputs"
        / "frequency_aligned_artifact_validation"
        / "frequency_aligned_model_summary.csv",
    )
    stability.to_csv(output / "openbmi_session_coordinate_stability.csv", index=False)
    shift.to_csv(output / "openbmi_session_shift_analysis.csv", index=False)
    cross.to_csv(output / "bcic2a_openbmi_coordinate_comparison.csv", index=False)
    (output / "run_summary.json").write_text(
        json.dumps(
            {
                "dataset": "OpenBMI / Lee2019_MI",
                "data_doi": "10.5524/100542",
                "protocol": "fixed 34/10/10 subject split; both labeled offline sessions; no target adaptation",
                "subject_split": asdict(split),
                "models": [ARCHITECTURE_MODEL_BUILDERS[key][0] for key in model_keys],
                "seeds": seeds,
                "n_trials": {
                    "train": int(len(y_train)),
                    "validation": int(len(y_val)),
                    "test": int(len(y_test)),
                },
                "channels": ch_names,
                "sfreq": sfreq,
                "motor_channels": [ch_names[index] for index in motor_idx],
                "geometry_permutations": permutation_names,
                "top_k": args.top_k,
                "operators": {
                    "task_band": "8-30 Hz at C3/Cz/C4",
                    "covariance_rank": 4,
                    "low_band": "0.5-4 Hz",
                    "muscle_band": "30-40 Hz",
                },
                "preprocessing": "offline labeled phase; CAR; 250 Hz; source-train channel z-score",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not args.keep_materialized:
        for array in arrays.values():
            if hasattr(array, "flush"):
                array.flush()
        del (
            arrays,
            x_train,
            y_train,
            x_val,
            y_val,
            x_test,
            y_test,
            natural_emg_test,
            natural_eeg_muscle_test,
            natural_task_lateralization_test,
            test_subject,
            test_session,
            test_order,
        )
        gc.collect()
        remove_materialized_arrays(materialized_root, output)
    print(output)


if __name__ == "__main__":
    main()
