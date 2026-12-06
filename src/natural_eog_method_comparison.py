from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import CH_NAMES, load_bcic2a_ordered, loso_split_subjects
from audit_second_order_from_checkpoints import _load_model
from frequency_aligned_artifact_validation import DEFAULT_RUNS, model_probabilities
from natural_eog_removal_validation import (
    construct_views,
    load_eog_epochs,
    prepare_bipolar_eog,
)
from natural_eog_validation import crossed_interval, load_natural_eog
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    collect_logits,
    preprocess_epochs,
    select_temperature,
)


EPS = 1e-12
DEFAULT_SHIFTS_SECONDS = tuple(round(value, 2) for value in np.arange(0.10, 4.00, 0.10))


def probability_distance(p_base: np.ndarray, p_view: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(p_base - p_view).sum(axis=1)


def candidate_gradient_scores(
    model: torch.nn.Module,
    x: np.ndarray,
    components: list[np.ndarray],
    *,
    temperature: float,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Score candidate removals with local predicted-probability gradients."""
    directional_parts: list[np.ndarray] = []
    mass_parts: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        xb = torch.from_numpy(x[start:stop]).float().to(device).requires_grad_(True)
        logits = model(xb)
        probabilities = torch.softmax(logits / max(float(temperature), 1e-6), dim=1)
        prediction = probabilities.detach().argmax(dim=1)
        selected = probabilities.gather(1, prediction[:, None]).sum()
        gradient = torch.autograd.grad(selected, xb, retain_graph=False, create_graph=False)[0]
        directional = []
        mass = []
        for component in components:
            cb = torch.from_numpy(component[start:stop]).float().to(device)
            product = gradient * cb
            directional.append(product.sum(dim=(1, 2)).abs())
            mass.append(product.abs().sum(dim=(1, 2)))
        directional_parts.append(torch.stack(directional, dim=1).detach().cpu().numpy())
        mass_parts.append(torch.stack(mass, dim=1).detach().cpu().numpy())
    return (
        np.concatenate(directional_parts, axis=0).astype(np.float64, copy=False),
        np.concatenate(mass_parts, axis=0).astype(np.float64, copy=False),
    )


def component_scores(
    components: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    energy = []
    frontal_fraction = []
    frontal_idx = np.array(
        [CH_NAMES.index(name) for name in ("Fz", "FC3", "FC1", "FCz", "FC2", "FC4")],
        dtype=int,
    )
    for component in components:
        squared = component.astype(np.float64) ** 2
        total = squared.sum(axis=(1, 2))
        energy.append(np.sqrt(total))
        frontal_fraction.append(
            squared[:, frontal_idx].sum(axis=(1, 2)) / np.maximum(total, EPS)
        )
    return np.column_stack(energy), np.column_stack(frontal_fraction)


def summarize_candidates(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = scores[:, 0]
    controls = scores[:, 1:]
    gap = target - controls.mean(axis=1)
    tied_controls = np.isclose(target[:, None], controls, rtol=1e-7, atol=1e-12)
    wins = ((target[:, None] > controls) & ~tied_controls).mean(axis=1)
    ties = tied_controls.mean(axis=1)
    pairwise_accuracy = wins + 0.5 * ties
    maximum = scores.max(axis=1)
    tied_maximum = np.isclose(scores, maximum[:, None], rtol=1e-7, atol=1e-12)
    top1_accuracy = np.where(
        tied_maximum[:, 0], 1.0 / tied_maximum.sum(axis=1), 0.0
    )
    return gap, pairwise_accuracy, top1_accuracy


def block_summary(trial: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    keys = ["seed", "fold_id", "test_subject", "model_id"]
    for key, part in trial.groupby(keys, sort=True):
        strict = part.strict_energy_match.to_numpy(bool)
        row: dict[str, float | int | str] = {
            **dict(zip(keys, key, strict=True)),
            "n_trials": len(part),
            "n_strict": int(strict.sum()),
        }
        for method in methods:
            for metric in ("gap", "pairwise_accuracy", "top1_accuracy"):
                values = part[f"{method}_{metric}"].to_numpy(float)
                row[f"{method}_{metric}"] = float(np.mean(values))
                row[f"strict_{method}_{metric}"] = float(np.mean(values[strict]))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(
    trial: pd.DataFrame,
    timing: pd.DataFrame,
    methods: list[str],
    output_dir: Path,
) -> dict[str, object]:
    blocks = block_summary(trial, methods)
    rows = []
    for method_index, method in enumerate(methods):
        for metric, null in (("gap", 0.0), ("pairwise_accuracy", 0.5), ("top1_accuracy", 0.25)):
            column = f"strict_{method}_{metric}"
            mean, low, high = crossed_interval(
                blocks, column, seed=20260716 + 100 * method_index + len(rows)
            )
            subject_values = blocks.groupby("fold_id")[column].mean().to_numpy(float)
            centered = subject_values - null
            pvalue = (
                float(wilcoxon(centered, alternative="greater", zero_method="wilcox").pvalue)
                if np.any(centered != 0)
                else 1.0
            )
            model_values = blocks.groupby("model_id")[column].mean()
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "null": null,
                    "mean": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "subject_wilcoxon_p": pvalue,
                    "models_above_null": int((model_values > null).sum()),
                    "n_models": int(len(model_values)),
                }
            )
    intervals = pd.DataFrame(rows)
    delta_rows = []
    for baseline_index, baseline in enumerate(method for method in methods if method != "ccrc"):
        for metric in ("gap", "pairwise_accuracy", "top1_accuracy"):
            ccrc_column = f"strict_ccrc_{metric}"
            baseline_column = f"strict_{baseline}_{metric}"
            delta_column = f"ccrc_minus_{baseline}_{metric}"
            blocks[delta_column] = blocks[ccrc_column] - blocks[baseline_column]
            mean, low, high = crossed_interval(
                blocks,
                delta_column,
                seed=20261716 + 100 * baseline_index + len(delta_rows),
            )
            subject_values = blocks.groupby("fold_id")[delta_column].mean().to_numpy(float)
            pvalue = (
                float(wilcoxon(subject_values, alternative="greater", zero_method="wilcox").pvalue)
                if np.any(subject_values != 0)
                else 1.0
            )
            model_values = blocks.groupby("model_id")[delta_column].mean()
            delta_rows.append(
                {
                    "comparison": f"ccrc minus {baseline}",
                    "metric": metric,
                    "mean_delta": mean,
                    "ci95_low": low,
                    "ci95_high": high,
                    "subject_wilcoxon_p": pvalue,
                    "models_positive": int((model_values > 0).sum()),
                    "n_models": int(len(model_values)),
                    "blocks_positive": int((blocks[delta_column] > 0).sum()),
                    "n_blocks": int(blocks[delta_column].notna().sum()),
                }
            )
    deltas = pd.DataFrame(delta_rows)
    model = blocks.groupby("model_id", as_index=False).mean(numeric_only=True)
    intervals.to_csv(output_dir / "method_comparison_intervals.csv", index=False)
    deltas.to_csv(output_dir / "method_comparison_deltas.csv", index=False)
    blocks.to_csv(output_dir / "method_comparison_blocks.csv", index=False)
    model.to_csv(output_dir / "method_comparison_models.csv", index=False)
    timing.to_csv(output_dir / "method_comparison_timing.csv", index=False)

    pairwise = intervals[intervals.metric.eq("pairwise_accuracy")].set_index("method")
    summary = {
        "dataset": "BCIC2a / BNCI2014_001",
        "n_model_trial_evaluations": int(len(trial)),
        "n_models": int(trial.model_id.nunique()),
        "n_seeds": int(trial.seed.nunique()),
        "n_folds": int(trial.fold_id.nunique()),
        "strict_energy_match_fraction": float(trial.strict_energy_match.mean()),
        "methods": methods,
        "primary_pairwise_accuracy": {
            method: {
                "mean": float(pairwise.loc[method, "mean"]),
                "ci95_low": float(pairwise.loc[method, "ci95_low"]),
                "ci95_high": float(pairwise.loc[method, "ci95_high"]),
                "subject_wilcoxon_p": float(pairwise.loc[method, "subject_wilcoxon_p"]),
                "models_above_chance": int(pairwise.loc[method, "models_above_null"]),
            }
            for method in methods
        },
        "ccrc_pairwise_advantage": {
            row.comparison.removeprefix("ccrc minus "): {
                "mean_delta": float(row.mean_delta),
                "ci95_low": float(row.ci95_low),
                "ci95_high": float(row.ci95_high),
                "subject_wilcoxon_p": float(row.subject_wilcoxon_p),
                "models_positive": int(row.models_positive),
                "blocks_positive": int(row.blocks_positive),
                "n_blocks": int(row.n_blocks),
            }
            for row in deltas[deltas.metric.eq("pairwise_accuracy")].itertuples(index=False)
        },
        "timing_seconds": {
            column: float(timing[column].sum())
            for column in ("counterfactual_forward_seconds", "gradient_seconds")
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
    if len(labels) != len(bundle.x) or x_all.shape[-1] != eog_basis.shape[-1]:
        raise RuntimeError("EEG/EOG alignment failed")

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
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    block_dir = args.output_dir / "blocks"
    block_dir.mkdir(parents=True, exist_ok=True)
    timing_rows: list[dict[str, float | int | str]] = []

    def block_path(seed: int, fold_id: int, model_id: str) -> Path:
        return block_dir / f"seed_{seed}_fold_{fold_id}_{model_id}.csv"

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
        views = [target_view, *control_views]
        components = [(x_test - view).astype(np.float32, copy=False) for view in views]
        component_energy, frontal_fraction = component_scores(components)

        for seed in seeds:
            run_dir = run_dirs[seed]
            for model_id in model_ids:
                output_block = block_path(seed, fold_id, model_id)
                if args.resume and output_block.exists():
                    print(f"[natural-eog-compare] skip seed={seed} fold={fold_id} {model_id}", flush=True)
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

                forward_start = time.perf_counter()
                p_base = model_probabilities(model, x_test, device, temperature, args.batch_size)
                combined = np.concatenate(views, axis=0)
                p_views = model_probabilities(model, combined, device, temperature, args.batch_size)
                n_test = len(x_test)
                exact_scores = np.column_stack(
                    [
                        probability_distance(p_base, p_views[index * n_test : (index + 1) * n_test])
                        for index in range(len(views))
                    ]
                )
                forward_seconds = time.perf_counter() - forward_start

                gradient_start = time.perf_counter()
                gradient_directional, gradient_mass = candidate_gradient_scores(
                    model,
                    x_test,
                    components,
                    temperature=temperature,
                    device=device,
                    batch_size=args.batch_size,
                )
                gradient_seconds = time.perf_counter() - gradient_start

                score_map = {
                    "ccrc": exact_scores,
                    "gradient_directional": gradient_directional,
                    "gradient_mass": gradient_mass,
                    "component_energy": component_energy,
                    "frontal_fraction": frontal_fraction,
                }
                part = test_labels[["trial_order", "subject", "session", "run", "label"]].copy()
                part.insert(0, "model_id", canonical_id)
                part.insert(0, "test_subject", split["test_subject"])
                part.insert(0, "fold_id", fold_id)
                part.insert(0, "seed", seed)
                part["strict_energy_match"] = diagnostics.strict_energy_match.to_numpy(int)
                for method, scores in score_map.items():
                    gap, pairwise, top1 = summarize_candidates(scores)
                    part[f"{method}_gap"] = gap
                    part[f"{method}_pairwise_accuracy"] = pairwise
                    part[f"{method}_top1_accuracy"] = top1
                part.to_csv(output_block, index=False)
                timing_rows.append(
                    {
                        "seed": seed,
                        "fold_id": fold_id,
                        "model_id": canonical_id,
                        "n_trials": n_test,
                        "counterfactual_forward_seconds": forward_seconds,
                        "gradient_seconds": gradient_seconds,
                        "temperature": temperature,
                    }
                )
                strict = part.strict_energy_match.eq(1)
                print(
                    f"[natural-eog-compare] seed={seed} fold={fold_id} {canonical_id} "
                    f"CCRC={part.loc[strict, 'ccrc_pairwise_accuracy'].mean():.3f} "
                    f"grad={part.loc[strict, 'gradient_directional_pairwise_accuracy'].mean():.3f}",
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
    trial = pd.concat([pd.read_csv(path) for path in expected], ignore_index=True)
    trial_path = args.output_dir / "method_comparison_trials.csv"
    trial.to_csv(trial_path, index=False)
    timing = pd.DataFrame(timing_rows)
    if args.resume and (args.output_dir / "method_comparison_timing.csv").exists():
        previous = pd.read_csv(args.output_dir / "method_comparison_timing.csv")
        timing = pd.concat([previous, timing], ignore_index=True).drop_duplicates(
            ["seed", "fold_id", "model_id"], keep="last"
        )
    methods = [
        "ccrc",
        "gradient_directional",
        "gradient_mass",
        "component_energy",
        "frontal_fraction",
    ]
    summary = summarize(trial, timing, methods, args.output_dir)
    protocol = {
        "dataset": "BCIC2a / BNCI2014_001",
        "benchmark": "identify the synchronous natural EOG-predicted EEG component against three energy-matched circular-shift controls",
        "primary_subset": "all trials whose three pre-scaling control norms are within 0.75--1.25 of the synchronous component norm",
        "methods": {
            "ccrc": "black-box probability-distance response to exact candidate removal",
            "gradient_directional": "absolute first-order predicted-probability directional derivative along candidate removal",
            "gradient_mass": "absolute gradient-times-candidate attribution mass",
            "component_energy": "model-free candidate L2 norm",
            "frontal_fraction": "model-free fraction of candidate energy at Fz/FC electrodes",
        },
        "metrics": {
            "gap": "target score minus the mean of three control scores",
            "pairwise_accuracy": "fraction of the three controls scored below the synchronous target; ties receive 0.5",
            "top1_accuracy": "whether the synchronous target is the highest of four candidates; chance is 0.25",
        },
        "control_shifts_seconds": list(shifts_seconds),
        "n_controls": args.n_controls,
        "ridge": args.ridge,
        "checkpoint_runs": {str(seed): str(run_dirs[seed]) for seed in seeds},
        "summary": summary,
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return trial_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare CCRC-MI with attribution and input-only baselines on natural EOG source identification."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "natural_eog_method_comparison",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=96)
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
