from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from audit_dataset import CH_NAMES


# Standard-1005 positions returned by MNE 1.12.1, frozen here for reproducibility.
STANDARD_1005_XYZ = {
    "Fz": (0.0003, 0.0585, 0.0665), "FC3": (-0.0602, 0.0227, 0.0555),
    "FC1": (-0.0341, 0.0260, 0.0800), "FCz": (0.0004, 0.0274, 0.0887),
    "FC2": (0.0348, 0.0264, 0.0788), "FC4": (0.0623, 0.0237, 0.0556),
    "C5": (-0.0803, -0.0138, 0.0292), "C3": (-0.0654, -0.0116, 0.0644),
    "C1": (-0.0362, -0.0100, 0.0898), "Cz": (0.0004, -0.0092, 0.1002),
    "C2": (0.0377, -0.0096, 0.0884), "C4": (0.0671, -0.0109, 0.0636),
    "C6": (0.0835, -0.0128, 0.0292), "CP3": (-0.0636, -0.0470, 0.0656),
    "CP1": (-0.0355, -0.0473, 0.0913), "CPz": (0.0004, -0.0473, 0.0994),
    "CP2": (0.0384, -0.0471, 0.0907), "CP4": (0.0666, -0.0466, 0.0656),
    "P1": (-0.0286, -0.0805, 0.0754), "Pz": (0.0003, -0.0811, 0.0826),
    "P2": (0.0319, -0.0805, 0.0767), "POz": (0.0002, -0.1022, 0.0506),
}


@dataclass(frozen=True)
class SpatialNull:
    name: str
    family: str
    permutation: np.ndarray  # output channel -> source channel


def coordinates() -> np.ndarray:
    return np.asarray([STANDARD_1005_XYZ[name] for name in CH_NAMES], dtype=float)


def _source_to_output_to_index(source_to_output: np.ndarray) -> np.ndarray:
    permutation = np.empty_like(source_to_output)
    permutation[source_to_output] = np.arange(len(source_to_output))
    return permutation


def cyclic_nulls() -> list[SpatialNull]:
    shifts = (1, 3, 5, 7, 11, 15, 19)
    base = np.arange(len(CH_NAMES))
    return [SpatialNull(f"roll_{shift}", "cyclic", np.roll(base, shift)) for shift in shifts]


def arbitrary_nulls(seed: int = 20260712) -> list[SpatialNull]:
    rng = np.random.default_rng(seed)
    result = []
    for idx in range(7):
        source_to_output = rng.permutation(len(CH_NAMES))
        result.append(SpatialNull(
            f"arbitrary_{idx + 1}", "arbitrary", _source_to_output_to_index(source_to_output)
        ))
    return result


def _geometry_assignment(name: str, transformed: np.ndarray) -> SpatialNull:
    xyz = coordinates()
    cost = np.linalg.norm(transformed[:, None, :] - xyz[None, :, :], axis=2)
    source, output = linear_sum_assignment(cost)
    source_to_output = np.empty(len(CH_NAMES), dtype=int)
    source_to_output[source] = output
    return SpatialNull(name, "geometry", _source_to_output_to_index(source_to_output))


def geometry_nulls() -> list[SpatialNull]:
    xyz = coordinates()
    centered = xyz - xyz.mean(axis=0, keepdims=True)
    transforms: list[tuple[str, np.ndarray]] = []
    lr = centered.copy(); lr[:, 0] *= -1
    ap = centered.copy(); ap[:, 1] *= -1
    transforms.extend([("geom_lr_reflect", lr), ("geom_ap_reflect", ap)])
    for degrees in (-60, -30, 30, 60, 180):
        angle = np.deg2rad(degrees)
        rotation = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ])
        transforms.append((f"geom_rot_{degrees:+d}", centered @ rotation.T))
    return [_geometry_assignment(name, transformed + xyz.mean(axis=0)) for name, transformed in transforms]


def _swap_roi(source_names: tuple[str, ...], target_names: tuple[str, ...], name: str) -> SpatialNull:
    source_to_output = np.arange(len(CH_NAMES))
    source = [CH_NAMES.index(channel) for channel in source_names]
    target = [CH_NAMES.index(channel) for channel in target_names]
    for src, dst in zip(source, target):
        source_to_output[src] = dst
        source_to_output[dst] = src
    return SpatialNull(name, "roi", _source_to_output_to_index(source_to_output))


def roi_nulls() -> list[SpatialNull]:
    motor = ("C3", "Cz", "C4")
    targets = [
        ("FC3", "FCz", "FC4"), ("CP3", "CPz", "CP4"), ("P1", "Pz", "P2"),
        ("FC1", "FCz", "FC2"), ("CP1", "CPz", "CP2"), ("C5", "C1", "C6"),
        ("Fz", "FCz", "POz"),
    ]
    return [_swap_roi(motor, target, f"roi_{idx + 1}") for idx, target in enumerate(targets)]


def null_family(name: str) -> list[SpatialNull]:
    families = {
        "cyclic": cyclic_nulls,
        "arbitrary": arbitrary_nulls,
        "geometry": geometry_nulls,
        "roi": roi_nulls,
    }
    if name not in families:
        raise KeyError(f"Unknown spatial null family {name!r}; expected {sorted(families)}")
    result = families[name]()
    for item in result:
        if sorted(item.permutation.tolist()) != list(range(len(CH_NAMES))):
            raise ValueError(f"{item.name} is not a valid channel permutation")
    return result


def permutation_diagnostics(item: SpatialNull) -> dict[str, float | str | int]:
    xyz = coordinates()
    source_to_output = np.argsort(item.permutation)
    moved = xyz[source_to_output]
    original_dist = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    moved_dist = np.linalg.norm(moved[:, None] - moved[None, :], axis=2)
    scale = np.linalg.norm(original_dist) + 1e-12
    return {
        "family": item.family,
        "name": item.name,
        "fixed_point_fraction": float(np.mean(source_to_output == np.arange(len(CH_NAMES)))),
        "mean_electrode_displacement_m": float(np.mean(np.linalg.norm(moved - xyz, axis=1))),
        "pairwise_geometry_distortion": float(np.linalg.norm(moved_dist - original_dist) / scale),
        "n_channels": len(CH_NAMES),
    }
