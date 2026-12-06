from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


CH_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]
MOTOR_CH = ["C3", "Cz", "C4"]
MOTOR_IDX = np.array([CH_NAMES.index(ch) for ch in MOTOR_CH], dtype=int)
NON_MOTOR_IDX = np.array([i for i in range(len(CH_NAMES)) if i not in set(MOTOR_IDX)], dtype=int)


@dataclass(frozen=True)
class BCI2aBundle:
    x: np.ndarray
    y: np.ndarray
    subject: np.ndarray
    session: np.ndarray
    run: np.ndarray
    onset: np.ndarray
    trial_order: np.ndarray
    sfreq: float


def expected_bcic2a_files(data_root: Path) -> list[Path]:
    mat_dir = data_root / "MNE-bnci-data" / "~bci" / "database" / "001-2014"
    return [mat_dir / f"A{sid:02d}{code}.mat" for sid in range(1, 10) for code in ("T", "E")]


def verify_bcic2a_files(data_root: Path) -> dict:
    files = expected_bcic2a_files(data_root)
    missing = [str(p) for p in files if not p.exists()]
    return {
        "dataset": "BNCI2014_001",
        "expected_mat_files": len(files),
        "found_mat_files": len(files) - len(missing),
        "missing_files": ";".join(missing),
        "ok": len(missing) == 0,
    }


def load_bcic2a_ordered(data_root: Path, *, tmin: float = 0.0, tmax: float = 6.0) -> BCI2aBundle:
    mat_dir = data_root / "MNE-bnci-data" / "~bci" / "database" / "001-2014"
    xs: list[np.ndarray] = []
    ys: list[int] = []
    subjects: list[int] = []
    sessions: list[int] = []
    runs: list[int] = []
    onsets: list[int] = []
    orders: list[int] = []
    fs_seen: list[float] = []
    order = 0

    for sid in range(1, 10):
        for code in ("T", "E"):
            path = mat_dir / f"A{sid:02d}{code}.mat"
            if not path.exists():
                raise FileNotFoundError(path)
            session_id = 0 if code == "T" else 1
            mat = loadmat(path, squeeze_me=True)
            data = np.ravel(mat["data"])
            for run_idx, run in enumerate(data):
                x_raw = np.asarray(run["X"].item() if run["X"].shape == () else run["X"])
                y_raw = np.asarray(run["y"].item() if run["y"].shape == () else run["y"]).astype(int)
                trial_raw = np.asarray(run["trial"].item() if run["trial"].shape == () else run["trial"]).astype(int)
                fs = float(run["fs"].item() if run["fs"].shape == () else run["fs"])
                fs_seen.append(fs)
                if y_raw.ndim == 0 or len(y_raw) == 0:
                    continue
                eeg = x_raw[:, :22].T.astype(np.float32, copy=False)
                start_offset = int(round(tmin * fs))
                end_offset = int(round(tmax * fs))
                n_samp = end_offset - start_offset
                for onset, label in zip(trial_raw, y_raw):
                    start = int(onset) + start_offset
                    end = int(onset) + end_offset
                    if start < 0 or end > eeg.shape[1]:
                        continue
                    epoch = eeg[:, start:end]
                    if epoch.shape[-1] != n_samp:
                        continue
                    label0 = int(label) - 1
                    if 0 <= label0 <= 3:
                        xs.append(epoch)
                        ys.append(label0)
                        subjects.append(sid)
                        sessions.append(session_id)
                        runs.append(run_idx)
                        onsets.append(int(onset))
                        orders.append(order)
                        order += 1

    fs_unique = sorted(set(round(v, 6) for v in fs_seen))
    if len(fs_unique) != 1:
        raise RuntimeError(f"Expected one sampling rate, got {fs_unique}")
    return BCI2aBundle(
        x=np.stack(xs).astype(np.float32, copy=False),
        y=np.asarray(ys, dtype=np.int64),
        subject=np.asarray(subjects, dtype=np.int64),
        session=np.asarray(sessions, dtype=np.int64),
        run=np.asarray(runs, dtype=np.int64),
        onset=np.asarray(onsets, dtype=np.int64),
        trial_order=np.asarray(orders, dtype=np.int64),
        sfreq=float(fs_unique[0]),
    )


def loso_split_subjects(test_subject: int) -> dict:
    val_subject = (int(test_subject) % 9) + 1
    train_subjects = [sid for sid in range(1, 10) if sid not in {int(test_subject), val_subject}]
    return {
        "test_subject": int(test_subject),
        "val_subject": int(val_subject),
        "train_subjects": train_subjects,
        "n_train_subjects": len(train_subjects),
    }
