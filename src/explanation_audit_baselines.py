from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch


@dataclass(frozen=True)
class IntegratedGradientsScores:
    absolute: np.ndarray
    signed: np.ndarray
    normalized_absolute: np.ndarray
    elapsed_seconds: float


def integrated_gradients_path_scores(
    model: torch.nn.Module,
    inputs: np.ndarray,
    baselines: np.ndarray,
    target_classes: np.ndarray,
    *,
    device: torch.device,
    steps: int = 16,
    batch_size: int = 16,
    output_mode: str = "logit",
    temperature: float = 1.0,
) -> IntegratedGradientsScores:
    """Compute predicted-logit IG scores along paired counterfactual paths.

    The absolute score is the L1 attribution mass. The signed score is the
    completeness sum, and the normalized score divides L1 attribution by the
    L1 path length to expose local sensitivity independently of perturbation
    magnitude.
    """
    if inputs.shape != baselines.shape:
        raise ValueError(
            f"inputs and baselines must have identical shapes, got "
            f"{inputs.shape} and {baselines.shape}"
        )
    if len(inputs) != len(target_classes):
        raise ValueError("target_classes must provide one class per input")
    if steps < 1:
        raise ValueError("steps must be positive")
    if output_mode not in {"logit", "probability"}:
        raise ValueError("output_mode must be 'logit' or 'probability'")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    model.eval()
    absolute_parts: list[np.ndarray] = []
    signed_parts: list[np.ndarray] = []
    normalized_parts: list[np.ndarray] = []
    start = perf_counter()
    midpoint_alphas = (np.arange(steps, dtype=np.float32) + 0.5) / steps

    for offset in range(0, len(inputs), batch_size):
        stop = min(offset + batch_size, len(inputs))
        x = torch.as_tensor(inputs[offset:stop], dtype=torch.float32, device=device)
        baseline = torch.as_tensor(
            baselines[offset:stop], dtype=torch.float32, device=device
        )
        targets = torch.as_tensor(
            target_classes[offset:stop], dtype=torch.long, device=device
        )
        delta = x - baseline
        accumulated_gradient = torch.zeros_like(x)

        for alpha in midpoint_alphas:
            interpolated = (baseline + float(alpha) * delta).detach()
            interpolated.requires_grad_(True)
            logits = model(interpolated)
            outputs = (
                logits
                if output_mode == "logit"
                else torch.softmax(logits / float(temperature), dim=1)
            )
            selected = outputs.gather(1, targets[:, None]).sum()
            gradient = torch.autograd.grad(
                selected,
                interpolated,
                retain_graph=False,
                create_graph=False,
            )[0]
            accumulated_gradient.add_(gradient.detach())

        attribution = delta * (accumulated_gradient / float(steps))
        flat_attribution = attribution.flatten(start_dim=1)
        flat_delta = delta.flatten(start_dim=1)
        absolute = flat_attribution.abs().sum(dim=1)
        signed = flat_attribution.sum(dim=1)
        path_length = flat_delta.abs().sum(dim=1).clamp_min(1e-8)

        absolute_parts.append(absolute.detach().cpu().numpy())
        signed_parts.append(signed.detach().cpu().numpy())
        normalized_parts.append((absolute / path_length).detach().cpu().numpy())

    return IntegratedGradientsScores(
        absolute=np.concatenate(absolute_parts),
        signed=np.concatenate(signed_parts),
        normalized_absolute=np.concatenate(normalized_parts),
        elapsed_seconds=perf_counter() - start,
    )


def matched_integrated_gradients_coordinates(
    model: torch.nn.Module,
    original: np.ndarray,
    target_view: np.ndarray,
    matched_control_views: np.ndarray,
    target_classes: np.ndarray,
    *,
    device: torch.device,
    steps: int = 16,
    batch_size: int = 16,
    output_mode: str = "logit",
    temperature: float = 1.0,
) -> dict[str, float]:
    """Aggregate IG target and target-minus-control coordinates per model run."""
    if matched_control_views.ndim != original.ndim + 1:
        raise ValueError(
            "matched_control_views must have shape "
            "(trials, controls, channels, time)"
        )
    if matched_control_views.shape[0] != original.shape[0]:
        raise ValueError("control views and original trials must align")

    target = integrated_gradients_path_scores(
        model,
        original,
        target_view,
        target_classes,
        device=device,
        steps=steps,
        batch_size=batch_size,
        output_mode=output_mode,
        temperature=temperature,
    )
    control_absolute = []
    control_signed = []
    control_normalized = []
    elapsed = target.elapsed_seconds
    for control_index in range(matched_control_views.shape[1]):
        control = integrated_gradients_path_scores(
            model,
            original,
            matched_control_views[:, control_index],
            target_classes,
            device=device,
            steps=steps,
            batch_size=batch_size,
            output_mode=output_mode,
            temperature=temperature,
        )
        control_absolute.append(control.absolute)
        control_signed.append(control.signed)
        control_normalized.append(control.normalized_absolute)
        elapsed += control.elapsed_seconds

    mean_control_absolute = np.stack(control_absolute, axis=1).mean(axis=1)
    mean_control_signed = np.stack(control_signed, axis=1).mean(axis=1)
    mean_control_normalized = np.stack(control_normalized, axis=1).mean(axis=1)
    n_trials = len(original)

    return {
        "IG_target_abs": float(target.absolute.mean()),
        "IG_target_signed": float(target.signed.mean()),
        "IG_target_norm": float(target.normalized_absolute.mean()),
        "IG_matched_control_abs": float(mean_control_absolute.mean()),
        "IG_matched_control_signed": float(mean_control_signed.mean()),
        "IG_matched_control_norm": float(mean_control_normalized.mean()),
        "IG_A_abs": float(np.abs(target.absolute - mean_control_absolute).mean()),
        "IG_A_signed": float((target.absolute - mean_control_absolute).mean()),
        "IG_A_norm_abs": float(
            np.abs(target.normalized_absolute - mean_control_normalized).mean()
        ),
        "IG_A_norm_signed": float(
            (target.normalized_absolute - mean_control_normalized).mean()
        ),
        "IG_logit_completeness_contrast": float(
            np.abs(target.signed - mean_control_signed).mean()
        ),
        "IG_seconds": float(elapsed),
        "IG_seconds_per_trial": float(elapsed / max(n_trials, 1)),
        "IG_steps": int(steps),
        "IG_paths_per_trial": int(1 + matched_control_views.shape[1]),
        "IG_output_mode": output_mode,
    }
