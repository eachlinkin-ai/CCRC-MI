from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import load_bcic2a_ordered, loso_split_subjects
from audit_second_order_from_checkpoints import _load_model
from counterfactual_ops import (
    covariance_task_counterfactual,
    fit_covariance_task_model,
    remove_artifact_low_frequency,
    remove_artifact_muscle_band,
    remove_task_erd_ers,
)
from conditional_geometry_matching_analysis import (
    base_view_context,
    control_views,
    fit_source_reference,
    graph_laplacian,
    matching_scale,
    scalar_view_metrics,
)
from counterfactual_operator_validation import complete_view_features
from frequency_aligned_artifact_validation import (
    DEFAULT_RUNS,
    model_probabilities,
    normalize,
)
from train_audit_sota_loso import (
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    collect_logits,
    preprocess_epochs,
    select_temperature,
)


COORDINATES = (
    "TD_prob",
    "AR_low_prob",
    "AR_muscle_prob",
    "A_low_prob",
    "A_muscle_prob",
)


@dataclass(frozen=True)
class OperatorVariant:
    name: str
    factor: str
    filter_order: int = 5
    task_low: float = 8.0
    task_high: float = 30.0
    low_low: float = 0.5
    low_high: float = 4.0
    muscle_low: float = 30.0
    muscle_high: float = 40.0
    cov_alpha: float = 0.65


@dataclass(frozen=True)
class MatchingContext:
    laplacian: np.ndarray
    source_reference: tuple[np.ndarray, np.ndarray]
    val_context: dict[str, np.ndarray]
    test_context: dict[str, np.ndarray]


VARIANTS = (
    OperatorVariant("default", "reference"),
    OperatorVariant("order_3", "filter_order", filter_order=3),
    OperatorVariant("order_7", "filter_order", filter_order=7),
    OperatorVariant("task_wide", "task_band", task_low=7.0, task_high=31.0),
    OperatorVariant("task_narrow", "task_band", task_low=9.0, task_high=29.0),
    OperatorVariant("low_wide", "low_band", low_low=0.5, low_high=4.5),
    OperatorVariant("low_narrow", "low_band", low_low=0.75, low_high=3.5),
    OperatorVariant(
        "muscle_wide", "muscle_band", muscle_low=29.0, muscle_high=41.0
    ),
    OperatorVariant(
        "muscle_narrow", "muscle_band", muscle_low=31.0, muscle_high=39.0
    ),
    OperatorVariant("cov_alpha_050", "cov_alpha", cov_alpha=0.50),
    OperatorVariant("cov_alpha_080", "cov_alpha", cov_alpha=0.80),
)


AFFECTED = {
    "reference": COORDINATES,
    "filter_order": COORDINATES,
    "task_band": ("TD_prob",),
    "low_band": ("AR_low_prob", "A_low_prob"),
    "muscle_band": ("AR_muscle_prob", "A_muscle_prob"),
    "cov_alpha": ("TD_prob",),
}


def total_variation(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(left - right).sum(axis=1)


def parse_mapping(values: list[str], defaults: dict[int, Path]) -> dict[int, Path]:
    if not values:
        return dict(defaults)
    parsed: dict[int, Path] = {}
    for value in values:
        seed, path = value.split("=", 1)
        parsed[int(seed)] = Path(path)
    return parsed


def checkpoint_for(
    model_id: str,
    seed: int,
    fold_id: int,
    runs: dict[int, Path],
    overrides: dict[int, Path],
) -> Path:
    checkpoint = runs[seed] / "checkpoints" / model_id / f"fold_{fold_id}.pt"
    override_root = overrides.get(seed)
    if override_root is not None:
        candidate = (
            override_root / "checkpoints" / model_id / f"fold_{fold_id}.pt"
        )
        if candidate.exists():
            checkpoint = candidate
    return checkpoint


def build_matching_context(
    source: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    sfreq: float,
) -> MatchingContext:
    laplacian = graph_laplacian()
    source_sample = source
    if len(source_sample) > 1536:
        source_sample = source_sample[
            np.linspace(0, len(source_sample) - 1, 1536, dtype=int)
        ]
    source_reference = fit_source_reference(
        complete_view_features(source_sample, sfreq)
    )
    return MatchingContext(
        laplacian=laplacian,
        source_reference=source_reference,
        val_context=base_view_context(x_val, sfreq, laplacian),
        test_context=base_view_context(x_test, sfreq, laplacian),
    )


def matched_views_cached(
    context: MatchingContext,
    x_val: np.ndarray,
    x_test: np.ndarray,
    val_target: np.ndarray,
    test_target: np.ndarray,
    sfreq: float,
) -> np.ndarray:
    val_controls = control_views(x_val, val_target)
    val_target_metrics = scalar_view_metrics(
        x_val,
        val_target,
        sfreq,
        context.laplacian,
        context.source_reference,
        context.val_context,
    )
    val_control_metrics = np.stack(
        [
            scalar_view_metrics(
                x_val,
                val_controls[:, index],
                sfreq,
                context.laplacian,
                context.source_reference,
                context.val_context,
            )
            for index in range(7)
        ],
        axis=1,
    )
    scale = matching_scale(val_target_metrics, val_control_metrics)
    test_controls = control_views(x_test, test_target)
    test_target_metrics = scalar_view_metrics(
        x_test,
        test_target,
        sfreq,
        context.laplacian,
        context.source_reference,
        context.test_context,
    )
    test_control_metrics = np.stack(
        [
            scalar_view_metrics(
                x_test,
                test_controls[:, index],
                sfreq,
                context.laplacian,
                context.source_reference,
                context.test_context,
            )
            for index in range(7)
        ],
        axis=1,
    )
    standardized = (test_control_metrics - test_target_metrics[:, None, :]) / scale[
        None, None, :
    ]
    selected = np.argsort(np.sqrt(np.mean(standardized**2, axis=2)), axis=1)[
        :, :3
    ]
    return np.stack(
        [
            test_controls[np.arange(len(x_test)), selected[:, index]]
            for index in range(3)
        ],
        axis=1,
    )


def build_views(
    variant: OperatorVariant,
    context: MatchingContext,
    source: np.ndarray,
    source_y: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
    sfreq: float,
) -> dict[str, np.ndarray]:
    views: dict[str, np.ndarray] = {}
    if variant.factor in {"reference", "filter_order", "task_band", "cov_alpha"}:
        covariance_model = fit_covariance_task_model(
            source,
            source_y,
            sfreq,
            alpha=variant.cov_alpha,
            task_low=variant.task_low,
            task_high=variant.task_high,
            filter_order=variant.filter_order,
        )
        views["task_erd"] = remove_task_erd_ers(
            x_test,
            sfreq,
            low=variant.task_low,
            high=variant.task_high,
            filter_order=variant.filter_order,
        )
        views["task_cov"] = covariance_task_counterfactual(
            x_test, sfreq, covariance_model
        )
    if variant.factor in {"reference", "filter_order", "low_band"}:
        low_val = remove_artifact_low_frequency(
            x_val,
            sfreq,
            low=variant.low_low,
            high=variant.low_high,
            filter_order=variant.filter_order,
        )
        low_test = remove_artifact_low_frequency(
            x_test,
            sfreq,
            low=variant.low_low,
            high=variant.low_high,
            filter_order=variant.filter_order,
        )
        views["low_target"] = low_test
        views["low_controls"] = matched_views_cached(
            context, x_val, x_test, low_val, low_test, sfreq
        )
    if variant.factor in {"reference", "filter_order", "muscle_band"}:
        muscle_val = remove_artifact_muscle_band(
            x_val,
            sfreq,
            low=variant.muscle_low,
            high=variant.muscle_high,
            filter_order=variant.filter_order,
        )
        muscle_test = remove_artifact_muscle_band(
            x_test,
            sfreq,
            low=variant.muscle_low,
            high=variant.muscle_high,
            filter_order=variant.filter_order,
        )
        views["muscle_target"] = muscle_test
        views["muscle_controls"] = matched_views_cached(
            context, x_val, x_test, muscle_val, muscle_test, sfreq
        )
    return views


def audit_variant(
    model: torch.nn.Module,
    x_test: np.ndarray,
    views: dict[str, np.ndarray],
    device: torch.device,
    temperature: float,
    batch_size: int,
) -> dict[str, float]:
    p_base = model_probabilities(model, x_test, device, temperature, batch_size)
    row = {coordinate: float("nan") for coordinate in COORDINATES}
    if "task_erd" in views:
        p_erd = model_probabilities(
            model, views["task_erd"], device, temperature, batch_size
        )
        p_cov = model_probabilities(
            model, views["task_cov"], device, temperature, batch_size
        )
        row["TD_prob"] = float(
            0.5
            * (
                total_variation(p_base, p_erd).mean()
                + total_variation(p_base, p_cov).mean()
            )
        )
    for band in ("low", "muscle"):
        if f"{band}_target" not in views:
            continue
        p_target = model_probabilities(
            model,
            views[f"{band}_target"],
            device,
            temperature,
            batch_size,
        )
        target_response = total_variation(p_base, p_target)
        controls = []
        for index in range(3):
            p_control = model_probabilities(
                model,
                views[f"{band}_controls"][:, index],
                device,
                temperature,
                batch_size,
            )
            controls.append(total_variation(p_base, p_control))
        matched_response = np.stack(controls, axis=1).mean(axis=1)
        row[f"AR_{band}_prob"] = float(target_response.mean())
        row[f"A_{band}_prob"] = float(
            np.abs(target_response - matched_response).mean()
        )
    return row


def bootstrap_rank_ci(
    baseline: np.ndarray,
    variant: np.ndarray,
    *,
    seed: int,
    draws: int = 10_000,
) -> tuple[float, float]:
    if len(baseline) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(draws):
        index = rng.integers(0, len(baseline), len(baseline))
        rho = float(spearmanr(baseline[index], variant[index]).statistic)
        if np.isfinite(rho):
            samples.append(rho)
    if not samples:
        return float("nan"), float("nan")
    return tuple(np.quantile(np.asarray(samples), [0.025, 0.975]))


def summarize(rows: pd.DataFrame, output_dir: Path) -> dict[str, object]:
    model = rows.groupby(["variant", "factor", "model_id"], as_index=False)[
        list(COORDINATES)
    ].mean()
    seed_model = rows.groupby(
        ["variant", "factor", "seed", "model_id"], as_index=False
    )[list(COORDINATES)].mean()
    baseline = model[model.variant.eq("default")].set_index("model_id")
    baseline_seed = seed_model[seed_model.variant.eq("default")].set_index(
        ["seed", "model_id"]
    )
    summary_rows: list[dict[str, object]] = []
    for variant_index, (variant_name, part) in enumerate(
        model[~model.variant.eq("default")].groupby("variant", sort=False)
    ):
        factor = str(part.factor.iloc[0])
        aligned = part.set_index("model_id").loc[baseline.index]
        for coordinate in AFFECTED[factor]:
            left = baseline[coordinate].to_numpy()
            right = aligned[coordinate].to_numpy()
            rho = float(spearmanr(left, right).statistic)
            ci_low, ci_high = bootstrap_rank_ci(
                left,
                right,
                seed=20260718 + 100 * variant_index + COORDINATES.index(coordinate),
            )
            loo = []
            if len(left) >= 4:
                for index in range(len(left)):
                    keep = np.arange(len(left)) != index
                    loo.append(
                        float(spearmanr(left[keep], right[keep]).statistic)
                    )
            seed_rhos = []
            for seed in sorted(rows.seed.unique()):
                seed_left = baseline_seed.loc[seed, coordinate]
                seed_right = (
                    seed_model[
                        seed_model.variant.eq(variant_name)
                        & seed_model.seed.eq(seed)
                    ]
                    .set_index("model_id")
                    .loc[seed_left.index, coordinate]
                )
                seed_rhos.append(
                    float(spearmanr(seed_left.to_numpy(), seed_right.to_numpy()).statistic)
                )
            relative = np.abs(right - left) / np.maximum(np.abs(left), 1e-6)
            summary_rows.append(
                {
                    "variant": variant_name,
                    "factor": factor,
                    "coordinate": coordinate,
                    "spearman_rho": rho,
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                    "leave_one_model_out_min_rho": (
                        float(np.min(loo)) if loo else float("nan")
                    ),
                    "seed_specific_min_rho": float(np.min(seed_rhos)),
                    "median_relative_change": float(np.median(relative)),
                    "max_absolute_change": float(np.max(np.abs(right - left))),
                }
            )
    summary_frame = pd.DataFrame(summary_rows)
    model.to_csv(output_dir / "operator_sensitivity_model_summary.csv", index=False)
    summary_frame.to_csv(
        output_dir / "operator_sensitivity_rank_stability.csv", index=False
    )
    summary = {
        "n_variants": int(rows.variant.nunique()),
        "n_models": int(rows.model_id.nunique()),
        "n_seeds": int(rows.seed.nunique()),
        "n_folds": int(rows.fold_id.nunique()),
        "n_checkpoint_variants": int(len(rows)),
        "minimum_model_rank_rho": float(summary_frame.spearman_rho.min()),
        "minimum_bootstrap_ci_low": float(
            summary_frame.bootstrap_ci_low.min(skipna=True)
        ),
        "minimum_leave_one_model_out_rho": float(
            summary_frame.leave_one_model_out_min_rho.min(skipna=True)
        ),
        "minimum_seed_specific_rho": float(
            summary_frame.seed_specific_min_rho.min()
        ),
        "maximum_median_relative_change": float(
            summary_frame.median_relative_change.max()
        ),
    }
    (output_dir / "operator_sensitivity_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_names = {
        value.strip() for value in args.variants.split(",") if value.strip()
    }
    variants = [variant for variant in VARIANTS if variant.name in selected_names]
    if not variants:
        raise ValueError("No operator variants selected")
    model_ids = [
        value.strip() for value in args.models.split(",") if value.strip()
    ]
    if not model_ids:
        model_ids = pd.read_csv(
            ROOT
            / "outputs/frequency_aligned_artifact_validation/frequency_aligned_model_summary.csv"
        ).model_id.tolist()
    seeds = [int(value) for value in args.seeds.split(",") if value]
    folds = [int(value) for value in args.folds.split(",") if value]
    runs = parse_mapping(args.checkpoint_runs, DEFAULT_RUNS)
    default_overrides = {
        seed: ROOT / f"outputs/architecture_specific_checkpoints/seed_{seed}"
        for seed in seeds
    }
    overrides = parse_mapping(args.checkpoint_overrides, default_overrides)
    for seed in seeds:
        if seed not in runs:
            raise KeyError(f"Missing checkpoint run for seed {seed}")
        for fold_id in folds:
            for model_id in model_ids:
                checkpoint = checkpoint_for(
                    model_id, seed, fold_id, runs, overrides
                )
                if not checkpoint.exists():
                    raise FileNotFoundError(checkpoint)

    protocol = {
        "dataset": "BCIC2a",
        "design": "one-factor-at-a-time operator sensitivity",
        "variants": [asdict(variant) for variant in variants],
        "affected_coordinates": AFFECTED,
        "models": model_ids,
        "seeds": seeds,
        "folds": folds,
        "checkpoint_runs": {str(key): str(value) for key, value in runs.items()},
        "checkpoint_overrides": {
            str(key): str(value) for key, value in overrides.items()
        },
        "implementation_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    }
    (args.output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )

    baseline_rows = pd.read_csv(
        ROOT
        / "outputs/frequency_aligned_artifact_validation/frequency_aligned_coordinate_folds.csv"
    )
    partial = args.output_dir / "operator_sensitivity_checkpoint_variants.partial.csv"
    if args.resume and partial.exists():
        result_rows = pd.read_csv(partial).to_dict(orient="records")
    else:
        selected_baseline = baseline_rows[
            baseline_rows.seed.isin(seeds)
            & baseline_rows.fold_id.isin(folds)
            & baseline_rows.model_id.isin(model_ids)
        ].copy()
        selected_baseline["test_subject"] = selected_baseline.fold_id
        selected_baseline["variant"] = "default"
        selected_baseline["factor"] = "reference"
        result_rows = selected_baseline[
            [
                "seed",
                "fold_id",
                "test_subject",
                "model_id",
                "variant",
                "factor",
                "n_trials",
                "temperature",
                *COORDINATES,
            ]
        ].to_dict(orient="records")
    completed = {
        (
            int(row["seed"]),
            int(row["fold_id"]),
            str(row["model_id"]),
            str(row["variant"]),
        )
        for row in result_rows
    }
    temperature_lookup = baseline_rows.set_index(
        ["seed", "fold_id", "model_id"]
    ).temperature.to_dict()
    profile = PREPROCESSING_PROFILES["mi_sota_car_250"]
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
        apply_filter=False,
        rereference=str(profile["rereference"]),
    )
    device = torch.device(args.device)
    for seed in seeds:
        for fold_id in folds:
            split = loso_split_subjects(fold_id)
            train_mask = np.isin(bundle.subject, split["train_subjects"])
            val_mask = bundle.subject == split["val_subject"]
            test_mask = bundle.subject == split["test_subject"]
            clean_train, y_train = x_all[train_mask], bundle.y[train_mask]
            clean_val, y_val = x_all[val_mask], bundle.y[val_mask]
            clean_test = x_all[test_mask]
            source_mean = clean_train.mean(axis=(0, 2), keepdims=True)
            source_std = np.maximum(
                clean_train.std(axis=(0, 2), keepdims=True), 1e-6
            )
            x_train = normalize(clean_train, source_mean, source_std)
            x_val = normalize(clean_val, source_mean, source_std)
            x_test = normalize(clean_test, source_mean, source_std)
            source = np.concatenate([x_train, x_val])
            source_y = np.concatenate([y_train, y_val])
            matching_context = build_matching_context(
                source, x_val, x_test, sfreq
            )
            for variant in variants:
                pending = [
                    model_id
                    for model_id in model_ids
                    if (seed, fold_id, model_id, variant.name) not in completed
                ]
                if not pending:
                    continue
                print(
                    f"[operator-sensitivity] seed={seed} fold={fold_id} "
                    f"variant={variant.name} build views",
                    flush=True,
                )
                views = build_views(
                    variant,
                    matching_context,
                    source,
                    source_y,
                    x_val,
                    x_test,
                    sfreq,
                )
                for model_id in pending:
                    checkpoint = checkpoint_for(
                        model_id, seed, fold_id, runs, overrides
                    )
                    canonical_id, model, _ = _load_model(
                        model_id,
                        checkpoint,
                        n_channels=x_test.shape[1],
                        n_times=x_test.shape[2],
                        device=device,
                    )
                    key = (seed, fold_id, canonical_id)
                    temperature = temperature_lookup.get(key)
                    if temperature is None:
                        val_logits = collect_logits(
                            model, x_val, device, batch_size=args.batch_size
                        )
                        temperature = select_temperature(val_logits, y_val)
                    coordinate_row = audit_variant(
                        model,
                        x_test,
                        views,
                        device,
                        float(temperature),
                        args.batch_size,
                    )
                    result_rows.append(
                        {
                            "seed": seed,
                            "fold_id": fold_id,
                            "test_subject": int(split["test_subject"]),
                            "model_id": canonical_id,
                            "variant": variant.name,
                            "factor": variant.factor,
                            "n_trials": int(len(x_test)),
                            "temperature": float(temperature),
                            **coordinate_row,
                        }
                    )
                    completed.add((seed, fold_id, canonical_id, variant.name))
                    pd.DataFrame(result_rows).to_csv(partial, index=False)
                    if model_id == pending[-1]:
                        print(
                            f"[operator-sensitivity] seed={seed} fold={fold_id} "
                            f"variant={variant.name} complete ({len(pending)} models)",
                            flush=True,
                        )
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                del views
                gc.collect()

    rows = pd.DataFrame(result_rows)
    rows.to_csv(
        args.output_dir / "operator_sensitivity_checkpoint_variants.csv",
        index=False,
    )
    summary = summarize(rows, args.output_dir)
    print(json.dumps(summary, indent=2), flush=True)
    return args.output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/operator_design_sensitivity",
    )
    parser.add_argument("--models", default="")
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument(
        "--variants", default=",".join(variant.name for variant in VARIANTS)
    )
    parser.add_argument("--checkpoint-runs", action="append", default=[])
    parser.add_argument("--checkpoint-overrides", action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    print(run(parser.parse_args()))


if __name__ == "__main__":
    main()
