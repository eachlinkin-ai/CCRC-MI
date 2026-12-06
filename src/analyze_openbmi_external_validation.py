from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


COORDINATES = ("TD", "AR_low", "AR_muscle", "A_low", "A_muscle")


def _finite_spearman(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(left) & np.isfinite(right)
    if mask.sum() < 3 or np.std(left[mask]) == 0 or np.std(right[mask]) == 0:
        return float("nan"), float("nan")
    result = spearmanr(left[mask], right[mask])
    return float(result.statistic), float(result.pvalue)


def _quantiles(values: list[float] | np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return float("nan"), float("nan")
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(low), float(high)


def _nan_range(values: list[float]) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return float("nan"), float("nan")
    return float(finite.min()), float(finite.max())


def _crossed_mean_bootstrap(
    frame: pd.DataFrame,
    value: str,
    *,
    rng: np.random.Generator,
    draws: int,
) -> np.ndarray:
    models = sorted(frame.model_id.unique())
    seeds = sorted(frame.seed.unique())
    subjects = sorted(frame.subject.unique())
    sessions = sorted(frame.session.unique())
    indexed = frame.set_index(["model_id", "seed", "session", "subject"])[value]
    expected = len(models) * len(seeds) * len(sessions) * len(subjects)
    if len(indexed) != expected or indexed.index.has_duplicates:
        raise ValueError(
            f"Incomplete crossed grid for {value}: {len(indexed)} rows, expected {expected}"
        )
    array = np.empty((len(models), len(seeds), len(sessions), len(subjects)))
    for mi, model in enumerate(models):
        for si, seed in enumerate(seeds):
            for ti, session in enumerate(sessions):
                array[mi, si, ti] = indexed.loc[model, seed, session, subjects].to_numpy(
                    dtype=float
                )
    result = np.empty(draws, dtype=float)
    for draw in range(draws):
        model_index = rng.integers(0, len(models), len(models))
        seed_index = rng.integers(0, len(seeds), len(seeds))
        subject_index = rng.integers(0, len(subjects), len(subjects))
        result[draw] = array[np.ix_(model_index, seed_index, range(len(sessions)), subject_index)].mean()
    return result


def _subject_sign_permutation_p(
    frame: pd.DataFrame,
    value: str,
    *,
    rng: np.random.Generator,
    draws: int = 100_000,
) -> float:
    subject_values = frame.groupby("subject")[value].mean().to_numpy(dtype=float)
    observed = abs(float(subject_values.mean()))
    exceed = 0
    completed = 0
    while completed < draws:
        size = min(10_000, draws - completed)
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(size, len(subject_values)))
        permuted = np.abs((signs * subject_values).mean(axis=1))
        exceed += int(np.sum(permuted >= observed - 1e-15))
        completed += size
    return float((exceed + 1) / (draws + 1))


def analyze_natural_constructs(
    subject_results: pd.DataFrame,
    *,
    rng: np.random.Generator,
    draws: int,
) -> pd.DataFrame:
    rows = []
    for (coordinate, construct, analysis_mode), part in subject_results.groupby(
        ["coordinate", "construct", "analysis_mode"], sort=False
    ):
        bootstrap = _crossed_mean_bootstrap(
            part, "spearman_rho", rng=rng, draws=draws
        )
        ci_low, ci_high = _quantiles(bootstrap)
        rows.append(
            {
                "coordinate": coordinate,
                "construct": construct,
                "analysis_mode": analysis_mode,
                "n_models": int(part.model_id.nunique()),
                "n_seeds": int(part.seed.nunique()),
                "n_sessions": int(part.session.nunique()),
                "n_subjects": int(part.subject.nunique()),
                "n_blocks": int(len(part)),
                "mean_subject_session_rho": float(part.spearman_rho.mean()),
                "median_subject_session_rho": float(part.spearman_rho.median()),
                "positive_fraction": float(np.mean(part.spearman_rho > 0)),
                "crossed_cluster_ci_low": ci_low,
                "crossed_cluster_ci_high": ci_high,
                "subject_cluster_sign_p": _subject_sign_permutation_p(
                    part, "spearman_rho", rng=rng
                ),
            }
        )
    return pd.DataFrame(rows)


def analyze_geometry(diagnostics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    block = diagnostics.groupby(
        ["subject", "session", "band", "metric"], as_index=False
    ).agg(selected_gap=("selected_gap", "mean"), all_gap=("all_gap", "mean"))
    block["absolute_improvement"] = block.all_gap - block.selected_gap
    block["relative_improvement"] = 1.0 - block.selected_gap / np.maximum(
        block.all_gap, 1e-12
    )
    rows = []
    for (band, metric), part in block.groupby(["band", "metric"], sort=False):
        subject = part.groupby("subject", as_index=False).agg(
            selected_gap=("selected_gap", "mean"),
            all_gap=("all_gap", "mean"),
            absolute_improvement=("absolute_improvement", "mean"),
            relative_improvement=("relative_improvement", "mean"),
        )
        values = subject.absolute_improvement.to_numpy(dtype=float)
        if np.allclose(values, 0):
            p_value = 1.0
        else:
            p_value = float(
                wilcoxon(values, alternative="greater", method="auto").pvalue
            )
        rng = np.random.default_rng(20270718 + len(rows))
        sampled = np.empty(20_000, dtype=float)
        for index in range(len(sampled)):
            sampled[index] = rng.choice(values, size=len(values), replace=True).mean()
        ci_low, ci_high = _quantiles(sampled)
        rows.append(
            {
                "band": band,
                "metric": metric,
                "n_subjects": int(len(subject)),
                "selected_gap": float(subject.selected_gap.mean()),
                "all_gap": float(subject.all_gap.mean()),
                "absolute_improvement": float(values.mean()),
                "relative_improvement": float(subject.relative_improvement.mean()),
                "subject_bootstrap_ci_low": ci_low,
                "subject_bootstrap_ci_high": ci_high,
                "one_sided_wilcoxon_p": p_value,
            }
        )
    return block, pd.DataFrame(rows)


def _grid_bootstrap_spearman(
    left: np.ndarray,
    right: np.ndarray,
    *,
    n_models: int,
    n_seeds: int,
    rng: np.random.Generator,
    draws: int,
) -> np.ndarray:
    left = left.reshape(n_models, n_seeds)
    right = right.reshape(n_models, n_seeds)
    values = []
    for _ in range(draws):
        model_index = rng.integers(0, n_models, n_models)
        seed_index = rng.integers(0, n_seeds, n_seeds)
        sampled_left = left[np.ix_(model_index, seed_index)].reshape(-1)
        sampled_right = right[np.ix_(model_index, seed_index)].reshape(-1)
        rho, _ = _finite_spearman(sampled_left, sampled_right)
        values.append(rho)
    return np.asarray(values, dtype=float)


def analyze_session_results(
    summary: pd.DataFrame,
    *,
    rng: np.random.Generator,
    draws: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_order = sorted(summary.model_id.unique())
    seed_order = sorted(summary.seed.unique())
    ordered = summary.sort_values(["model_id", "seed", "session"])
    wide = ordered.pivot(index=["model_id", "seed"], columns="session")
    stability_rows = []
    shift_rows = []
    ba_loss = wide[("balanced_accuracy", 1)].to_numpy(dtype=float) - wide[
        ("balanced_accuracy", 2)
    ].to_numpy(dtype=float)
    for coordinate in COORDINATES:
        first = wide[(coordinate, 1)].to_numpy(dtype=float)
        second = wide[(coordinate, 2)].to_numpy(dtype=float)
        rho, p_value = _finite_spearman(first, second)
        loo = []
        for omitted in model_order:
            keep = wide.index.get_level_values("model_id") != omitted
            loo_rho, _ = _finite_spearman(first[keep], second[keep])
            loo.append(loo_rho)
        bootstrap = _grid_bootstrap_spearman(
            first,
            second,
            n_models=len(model_order),
            n_seeds=len(seed_order),
            rng=rng,
            draws=draws,
        )
        ci_low, ci_high = _quantiles(bootstrap)
        loo_min, loo_max = _nan_range(loo)
        stability_rows.append(
            {
                "coordinate": coordinate,
                "n_checkpoints": int(len(first)),
                "spearman_rho": rho,
                "p_value": p_value,
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "leave_one_architecture_min_rho": loo_min,
                "leave_one_architecture_max_rho": loo_max,
                "mean_absolute_change": float(np.mean(np.abs(second - first))),
            }
        )

        shift_rho, shift_p = _finite_spearman(first, ba_loss)
        shift_loo = []
        for omitted in model_order:
            keep = wide.index.get_level_values("model_id") != omitted
            value, _ = _finite_spearman(first[keep], ba_loss[keep])
            shift_loo.append(value)
        shift_bootstrap = _grid_bootstrap_spearman(
            first,
            ba_loss,
            n_models=len(model_order),
            n_seeds=len(seed_order),
            rng=rng,
            draws=draws,
        )
        shift_low, shift_high = _quantiles(shift_bootstrap)
        shift_loo_min, shift_loo_max = _nan_range(shift_loo)
        shift_rows.append(
            {
                "coordinate": coordinate,
                "n_checkpoints": int(len(first)),
                "session1_coordinate_vs_ba_loss_rho": shift_rho,
                "p_value": shift_p,
                "bootstrap_ci_low": shift_low,
                "bootstrap_ci_high": shift_high,
                "leave_one_architecture_min_rho": shift_loo_min,
                "leave_one_architecture_max_rho": shift_loo_max,
                "mean_ba_loss": float(ba_loss.mean()),
            }
        )
    return pd.DataFrame(stability_rows), pd.DataFrame(shift_rows)


def write_report(
    run_dir: Path,
    natural: pd.DataFrame,
    geometry: pd.DataFrame,
    stability: pd.DataFrame,
    coupling: pd.DataFrame,
) -> None:
    geometry_supported = geometry[geometry.subject_bootstrap_ci_low > 0]
    stable = stability[
        (stability.spearman_rho > 0.5)
        & (stability.leave_one_architecture_min_rho > 0)
    ]
    natural_supported = natural[
        (natural.analysis_mode == "class_stratified")
        & (natural.crossed_cluster_ci_low > 0)
    ]
    gate = {
        "prespecified_main_text_candidates": {
            "stable_coordinates": stable.coordinate.tolist(),
            "geometry_metrics_with_positive_cluster_ci": geometry_supported[
                ["band", "metric"]
            ].to_dict(orient="records"),
            "natural_constructs_with_positive_cluster_ci": natural_supported[
                ["coordinate", "construct", "analysis_mode"]
            ].to_dict(orient="records"),
        },
        "signal_level_emg_scalp_coupling": coupling.to_dict(orient="records"),
        "interpretation": (
            "Admission remains conditional on material support for a core claim; "
            "this file records prespecified diagnostics and is not an automatic paper claim."
        ),
    }
    (run_dir / "openbmi_evidence_gate.json").write_text(
        json.dumps(gate, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20270718)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    rng = np.random.default_rng(args.seed)

    subject_results = pd.read_csv(run_dir / "openbmi_natural_construct_subject.csv")
    diagnostics = pd.read_csv(run_dir / "geometry_final_view_diagnostics.csv")
    checkpoint_summary = pd.read_csv(run_dir / "openbmi_checkpoint_session_summary.csv")
    coupling = pd.read_csv(run_dir / "openbmi_natural_signal_coupling_summary.csv")

    natural = analyze_natural_constructs(
        subject_results, rng=rng, draws=args.bootstrap_draws
    )
    geometry_block, geometry = analyze_geometry(diagnostics)
    stability, shift = analyze_session_results(
        checkpoint_summary, rng=rng, draws=args.bootstrap_draws
    )

    natural.to_csv(run_dir / "openbmi_natural_construct_clustered.csv", index=False)
    geometry_block.to_csv(run_dir / "geometry_subject_session_summary.csv", index=False)
    geometry.to_csv(run_dir / "geometry_clustered_summary.csv", index=False)
    stability.to_csv(run_dir / "openbmi_session_stability_clustered.csv", index=False)
    shift.to_csv(run_dir / "openbmi_session_shift_clustered.csv", index=False)
    write_report(run_dir, natural, geometry, stability, coupling)
    print(run_dir)


if __name__ == "__main__":
    main()
