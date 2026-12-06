from __future__ import annotations

import numpy as np
import pandas as pd


def crossed_cluster_samples(
    frame: pd.DataFrame,
    *,
    samples: int,
    seed: int,
    dimensions: tuple[str, ...] = ("model_id", "fold_id", "seed"),
) -> list[np.ndarray]:
    """Resample crossed experimental factors while retaining within-cell pairs."""
    missing = [column for column in dimensions if column not in frame]
    if missing:
        raise ValueError(f"Missing crossed-cluster columns: {missing}")
    values = {column: frame[column].to_numpy() for column in dimensions}
    unique = {column: frame[column].unique() for column in dimensions}
    rng = np.random.default_rng(seed)
    output: list[np.ndarray] = []
    for _ in range(samples):
        sampled = {
            column: rng.choice(levels, size=len(levels), replace=True)
            for column, levels in unique.items()
        }
        chunks = []
        for model_id in sampled["model_id"]:
            for fold_id in sampled["fold_id"]:
                for run_seed in sampled["seed"]:
                    index = np.flatnonzero(
                        (values["model_id"] == model_id)
                        & (values["fold_id"] == fold_id)
                        & (values["seed"] == run_seed)
                    )
                    if len(index):
                        chunks.append(index)
        if not chunks:
            raise ValueError("A crossed-cluster resample contained no observations.")
        output.append(np.concatenate(chunks))
    return output
