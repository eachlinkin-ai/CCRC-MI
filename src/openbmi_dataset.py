from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import shutil
import struct
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.signal import resample_poly


OPENBMI_BASE_URL = (
    "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/"
    "10.5524/100001_101000/100542"
)
EXPECTED_SUBJECTS = tuple(range(1, 55))
EXPECTED_SESSIONS = (1, 2)


@dataclass(frozen=True)
class OpenBMIBundle:
    x: np.ndarray
    emg: np.ndarray
    y: np.ndarray
    subject: np.ndarray
    session: np.ndarray
    trial_order: np.ndarray
    ch_names: tuple[str, ...]
    emg_names: tuple[str, ...]
    sfreq: float


def source_url(subject: int, session: int) -> str:
    return (
        f"{OPENBMI_BASE_URL}/session{session}/s{subject}/"
        f"sess{session:02d}_subj{subject:02d}_EEG_MI.mat"
    )


def raw_path(raw_root: Path, subject: int, session: int) -> Path:
    return (
        raw_root
        / f"session{session}"
        / f"s{subject}"
        / f"sess{session:02d}_subj{subject:02d}_EEG_MI.mat"
    )


def cache_path(cache_root: Path, subject: int, session: int) -> Path:
    return cache_root / f"subject_{subject:02d}_session_{session}.npz"


def _sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _matlab_first_variable_bytes(header: bytes) -> int:
    if len(header) < 136 or not header.startswith(b"MATLAB 5.0 MAT-file"):
        raise ValueError("OpenBMI source is not a MATLAB v5 file")
    byte_order = "<" if header[126:128] == b"IM" else ">"
    data_type, compressed_bytes = struct.unpack(byte_order + "II", header[128:136])
    if data_type != 15 or compressed_bytes <= 0:
        raise ValueError(f"Unexpected first MATLAB element: {data_type}, {compressed_bytes}")
    # MATLAB does not pad top-level miCOMPRESSED elements. SciPy likewise
    # advances by exactly byte_count, so adding alignment bytes can consume
    # the beginning of the next tag when the requested variable is not first.
    return 136 + compressed_bytes


def _matlab_next_element_bytes(tag: bytes, *, offset: int, byte_order: str) -> int:
    if len(tag) != 8:
        raise ValueError(f"Expected an 8-byte MATLAB element tag, got {len(tag)}")
    data_type, byte_count = struct.unpack(byte_order + "II", tag)
    if byte_count <= 0:
        raise ValueError(f"Invalid MATLAB element at {offset}: {data_type}, {byte_count}")
    payload_bytes = byte_count if data_type == 15 else ((byte_count + 7) // 8) * 8
    return offset + 8 + payload_bytes


def _matlab_variables(path: Path) -> tuple[str, ...]:
    return tuple(name for name, _, _ in whosmat(path))


def _request_range(url: str, start: int, stop: int):
    request = urllib.request.Request(url, headers={"User-Agent": "CCRC-MI/1.0"})
    request.add_header("Range", f"bytes={start}-{stop}")
    return urllib.request.urlopen(request, timeout=120)


def _download_range_segment(
    url: str, start: int, stop: int, path: Path, retries: int = 8
) -> Path:
    expected = stop - start + 1
    if path.exists() and path.stat().st_size > expected:
        path.unlink()
    for attempt in range(1, retries + 1):
        have = path.stat().st_size if path.exists() else 0
        if have == expected:
            return path
        try:
            request_start = start + have
            with _request_range(url, request_start, stop) as response:
                if response.status != 206:
                    raise IOError(f"Range request returned HTTP {response.status}")
                content_range = response.headers.get("Content-Range", "")
                expected_range = f"bytes {request_start}-{stop}/"
                if not content_range.startswith(expected_range):
                    raise IOError(
                        f"Unexpected Content-Range {content_range!r}; "
                        f"expected prefix {expected_range!r}"
                    )
                with path.open("ab" if have else "wb") as handle:
                    while have < expected:
                        chunk = response.read(min(1024 * 1024, expected - have))
                        if not chunk:
                            raise IOError(
                                f"Truncated range response at {have}/{expected} bytes"
                            )
                        handle.write(chunk)
                        have += len(chunk)
            if have != expected:
                raise IOError(f"Range size mismatch: {have}/{expected}")
            return path
        except Exception:
            if attempt == retries:
                raise
            time.sleep(min(15 * attempt, 60))
    raise RuntimeError("unreachable")


def _download_remaining_ranges(
    url: str,
    partial: Path,
    *,
    offset: int,
    expected_bytes: int,
    workers: int = 4,
) -> None:
    remaining = expected_bytes - offset
    if remaining <= 0:
        return
    worker_count = min(workers, max(1, remaining // (32 * 1024 * 1024)))
    boundaries = np.linspace(offset, expected_bytes, worker_count + 1, dtype=np.int64)
    segments: list[tuple[int, int, Path]] = []
    for index in range(worker_count):
        start = int(boundaries[index])
        stop = int(boundaries[index + 1]) - 1
        path = partial.with_name(f"{partial.name}.range_{start}_{stop}")
        segments.append((start, stop, path))
    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(_download_range_segment, url, start, stop, path): (start, stop)
            for start, stop, path in segments
        }
        for future in concurrent.futures.as_completed(futures):
            start, stop = futures[future]
            future.result()
            print(
                f"[OpenBMI] range complete {destination_name(partial)}: "
                f"{start / (1024 ** 2):.0f}-{(stop + 1) / (1024 ** 2):.0f} MiB",
                flush=True,
            )
    assembled = partial.with_name(partial.name + ".assembled")
    assembled.unlink(missing_ok=True)
    with assembled.open("wb") as output_handle:
        if partial.exists():
            with partial.open("rb") as input_handle:
                shutil.copyfileobj(input_handle, output_handle, length=8 * 1024 * 1024)
        for _, _, path in segments:
            with path.open("rb") as input_handle:
                shutil.copyfileobj(input_handle, output_handle, length=8 * 1024 * 1024)
    if assembled.stat().st_size != expected_bytes:
        raise IOError(
            f"Assembled range size mismatch: {assembled.stat().st_size}/{expected_bytes}"
        )
    assembled.replace(partial)
    for _, _, path in segments:
        path.unlink(missing_ok=True)


def destination_name(partial: Path) -> str:
    return partial.name.removesuffix(".part")


def _download(
    url: str, destination: Path, retries: int = 8, *, workers: int = 4
) -> None:
    """Download only the leading MAT elements needed to reach ``EEG_MI_train``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            if not partial.exists() or partial.stat().st_size < 136:
                existing = partial.stat().st_size if partial.exists() else 0
                with _request_range(url, existing, 135) as response:
                    if response.status != 206:
                        raise IOError(f"Header range request returned HTTP {response.status}")
                    content_range = response.headers.get("Content-Range", "")
                    expected_range = f"bytes {existing}-135/"
                    if not content_range.startswith(expected_range):
                        raise IOError(
                            f"Unexpected header Content-Range {content_range!r}; "
                            f"expected prefix {expected_range!r}"
                        )
                    with partial.open("ab" if existing else "wb") as handle:
                        handle.write(response.read(136 - existing))
            with partial.open("rb") as handle:
                expected_bytes = _matlab_first_variable_bytes(handle.read(136))
            offset = partial.stat().st_size
            if offset > expected_bytes:
                with partial.open("r+b") as handle:
                    handle.truncate(expected_bytes)
                offset = expected_bytes
            for _ in range(8):
                offset = partial.stat().st_size
                if offset < expected_bytes:
                    _download_remaining_ranges(
                        url,
                        partial,
                        offset=offset,
                        expected_bytes=expected_bytes,
                        workers=workers,
                    )
                variables = _matlab_variables(partial)
                if "EEG_MI_train" in variables:
                    break
                element_offset = expected_bytes
                with _request_range(url, element_offset, element_offset + 7) as response:
                    if response.status != 206:
                        raise IOError(f"MAT tag range request returned HTTP {response.status}")
                    content_range = response.headers.get("Content-Range", "")
                    expected_range = f"bytes {element_offset}-{element_offset + 7}/"
                    if not content_range.startswith(expected_range):
                        raise IOError(
                            f"Unexpected MAT tag Content-Range {content_range!r}; "
                            f"expected prefix {expected_range!r}"
                        )
                    tag = response.read(8)
                if len(tag) != 8:
                    raise IOError(f"Truncated MATLAB tag at byte {element_offset}")
                with partial.open("ab") as handle:
                    handle.write(tag)
                with partial.open("rb") as handle:
                    handle.seek(126)
                    byte_order = "<" if handle.read(2) == b"IM" else ">"
                expected_bytes = _matlab_next_element_bytes(
                    tag, offset=element_offset, byte_order=byte_order
                )
                print(
                    f"[OpenBMI] EEG_MI_train not in {variables}; extending "
                    f"{destination.name} to {expected_bytes / (1024 ** 2):.0f} MiB",
                    flush=True,
                )
            else:
                raise ValueError(
                    f"EEG_MI_train not found in the first eight MATLAB elements of {url}"
                )
            partial.replace(destination)
            return
        except Exception as exc:
            if attempt == retries:
                raise
            print(
                f"[OpenBMI] download retry {attempt}/{retries} for "
                f"{destination.name}: {exc}",
                flush=True,
            )
            # Wasabi may briefly refuse new connections while completed Range
            # workers are being released. A longer capped backoff preserves the
            # partial file and avoids failing an otherwise healthy batch.
            time.sleep(min(15 * attempt, 60))


def _clear_download_artifacts(destination: Path) -> None:
    """Remove only temporary/raw artifacts belonging to one expected source file."""
    parent = destination.parent.resolve()
    expected_parent = destination.parents[2].resolve()
    if expected_parent.name != "raw" or parent.parent.parent != expected_parent:
        raise ValueError(f"Refusing to clean unexpected OpenBMI path: {destination}")
    partial = destination.with_suffix(destination.suffix + ".part")
    candidates = [destination, partial, partial.with_name(partial.name + ".assembled")]
    candidates.extend(parent.glob(partial.name + ".range_*"))
    for path in candidates:
        path.unlink(missing_ok=True)


def _text(value: object) -> str:
    array = np.asarray(value)
    while array.shape:
        array = np.asarray(array.item() if array.size == 1 else array.flat[0])
    return str(array.item())


def extract_offline_mi(
    source: Path,
    destination: Path,
    *,
    subject: int,
    session: int,
    target_sfreq: float = 250.0,
) -> dict:
    """Extract labeled offline MI epochs and discard continuous/test recordings.

    OpenBMI stores a ready-made 4 s epoch tensor in ``EEG_MI_train.smt``.
    Only that labeled offline phase is retained. CAR is applied before the
    anti-aliased 1000 -> 250 Hz resampling used by the paper protocol.
    """
    mat = loadmat(
        source,
        variable_names=["EEG_MI_train"],
        squeeze_me=True,
        struct_as_record=False,
    )
    train = mat["EEG_MI_train"]
    sfreq = float(np.asarray(train.fs).item())
    epochs = np.asarray(train.smt)
    if epochs.ndim != 3:
        raise ValueError(f"Unexpected OpenBMI smt shape: {epochs.shape}")
    # Official layout is samples x trials x channels.
    x = np.transpose(epochs, (1, 2, 0)).astype(np.float32, copy=False)
    y = np.asarray(train.y_dec, dtype=np.int64).reshape(-1) - 1
    ch_names = tuple(_text(value) for value in np.ravel(train.chan))
    emg_names = tuple(_text(value) for value in np.ravel(train.EMG_index))
    event_onsets = np.asarray(train.t, dtype=np.int64).reshape(-1)
    interval = np.asarray(train.ival, dtype=np.int64).reshape(-1)
    # MATLAB's one-based event/interval indices reconstruct smt exactly as
    # continuous[event_onset - 1 + interval].
    emg_indices = event_onsets[:, None] - 1 + interval[None, :]
    emg = np.asarray(train.EMG)[emg_indices]
    emg = np.transpose(emg, (0, 2, 1)).astype(np.float32, copy=False)
    if x.shape[0] != len(y) or x.shape[1] != len(ch_names):
        raise ValueError(
            f"Inconsistent epochs/labels/channels: {x.shape}, {len(y)}, {len(ch_names)}"
        )
    if sorted(np.unique(y).tolist()) != [0, 1]:
        raise ValueError(f"Expected binary labels 1/2, observed {np.unique(y) + 1}")
    if abs(sfreq / target_sfreq - 4.0) > 1e-8:
        raise ValueError(f"Expected 1000 -> 250 Hz resampling, got {sfreq} -> {target_sfreq}")

    x -= x.mean(axis=1, keepdims=True)
    x = resample_poly(x, up=1, down=4, axis=-1).astype(np.float32, copy=False)
    emg = resample_poly(emg, up=1, down=4, axis=-1).astype(np.float32, copy=False)
    trial_order = np.arange(len(y), dtype=np.int64)
    source_hash = _sha256(source)
    source_bytes = source.stat().st_size
    source_scope = "complete first MATLAB variable EEG_MI_train"

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            x=x,
            emg=emg,
            y=y,
            trial_order=trial_order,
            ch_names=np.asarray(ch_names),
            emg_names=np.asarray(emg_names),
            sfreq=np.asarray(target_sfreq, dtype=np.float64),
            subject=np.asarray(subject, dtype=np.int64),
            session=np.asarray(session, dtype=np.int64),
            source_url=np.asarray(source_url(subject, session)),
            source_sha256=np.asarray(source_hash),
            source_bytes=np.asarray(source_bytes, dtype=np.int64),
            source_scope=np.asarray(source_scope),
            preprocessing=np.asarray("offline MI train phase; CAR; resample_poly 1000_to_250"),
        )
    temporary.replace(destination)

    with np.load(destination, allow_pickle=False) as check:
        if check["x"].shape != (100, 62, 1000):
            raise ValueError(f"Unexpected cached shape {check['x'].shape} in {destination}")
        if check["emg"].shape != (100, 4, 1000):
            raise ValueError(f"Unexpected cached EMG shape {check['emg'].shape} in {destination}")
        if not np.isfinite(check["x"]).all():
            raise ValueError(f"Non-finite values in {destination}")
        if tuple(check["ch_names"].tolist()) != ch_names:
            raise ValueError(f"Channel metadata mismatch in {destination}")
        if tuple(check["emg_names"].tolist()) != emg_names:
            raise ValueError(f"EMG metadata mismatch in {destination}")

    metadata = {
        "subject": subject,
        "session": session,
        "n_trials": int(len(y)),
        "n_channels": int(x.shape[1]),
        "n_emg_channels": int(emg.shape[1]),
        "n_samples": int(x.shape[2]),
        "sfreq": target_sfreq,
        "class_counts": {str(int(label)): int(np.sum(y == label)) for label in np.unique(y)},
        "source_url": source_url(subject, session),
        "source_sha256": source_hash,
        "source_bytes": source_bytes,
        "source_scope": source_scope,
        "cache": str(destination),
        "cache_bytes": destination.stat().st_size,
    }
    del mat, train, epochs, x, emg, y
    gc.collect()
    return metadata


def prepare_openbmi(
    raw_root: Path,
    cache_root: Path,
    *,
    subjects: tuple[int, ...] = EXPECTED_SUBJECTS,
    sessions: tuple[int, ...] = EXPECTED_SESSIONS,
    delete_raw: bool = True,
    workers: int = 4,
) -> list[dict]:
    records: list[dict] = []
    manifest_path = cache_root / "manifest.json"
    for session in sessions:
        for subject in subjects:
            cache = cache_path(cache_root, subject, session)
            raw = raw_path(raw_root, subject, session)
            if cache.exists():
                with np.load(cache, allow_pickle=False) as data:
                    cache_valid = (
                        data["x"].shape == (100, 62, 1000)
                        and "emg" in data.files
                        and data["emg"].shape == (100, 4, 1000)
                        and np.isfinite(data["x"]).all()
                        and np.isfinite(data["emg"]).all()
                    )
                    if cache_valid:
                        record = {
                            "subject": subject,
                            "session": session,
                            "n_trials": int(len(data["y"])),
                            "n_channels": int(data["x"].shape[1]),
                            "n_emg_channels": int(data["emg"].shape[1]),
                            "n_samples": int(data["x"].shape[2]),
                            "sfreq": float(data["sfreq"]),
                            "source_url": str(data["source_url"]),
                            "source_sha256": str(data["source_sha256"]),
                            "cache": str(cache),
                            "cache_bytes": cache.stat().st_size,
                            "status": "reused",
                        }
                if not cache_valid:
                    cache.unlink()
            if not cache.exists():
                for source_attempt in range(1, 4):
                    print(
                        f"[OpenBMI] download subject={subject:02d} session={session} "
                        f"attempt={source_attempt}",
                        flush=True,
                    )
                    _download(
                        source_url(subject, session),
                        raw,
                        workers=workers if source_attempt == 1 else 1,
                    )
                    print(
                        f"[OpenBMI] extract subject={subject:02d} session={session}",
                        flush=True,
                    )
                    try:
                        record = extract_offline_mi(
                            raw, cache, subject=subject, session=session
                        )
                        break
                    except Exception as exc:
                        if source_attempt == 3:
                            raise
                        print(
                            f"[OpenBMI] source validation failed for subject={subject:02d} "
                            f"session={session}; retrying sequentially: {exc}",
                            flush=True,
                        )
                        _clear_download_artifacts(raw)
                record["status"] = "created"
                if delete_raw:
                    _clear_download_artifacts(raw)
            elif delete_raw:
                _clear_download_artifacts(raw)
            records.append(record)
            cache_root.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps(
                    {
                        "dataset": "OpenBMI / Lee2019_MI",
                        "data_doi": "10.5524/100542",
                        "retained_phase": "labeled offline MI train phase",
                        "raw_files_retained": not delete_raw,
                        "records": records,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    return records


def load_openbmi_cached(
    cache_root: Path,
    *,
    subjects: tuple[int, ...] = EXPECTED_SUBJECTS,
    sessions: tuple[int, ...] = EXPECTED_SESSIONS,
) -> OpenBMIBundle:
    xs: list[np.ndarray] = []
    emgs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    subject_rows: list[np.ndarray] = []
    session_rows: list[np.ndarray] = []
    order_rows: list[np.ndarray] = []
    channel_reference: tuple[str, ...] | None = None
    emg_reference: tuple[str, ...] | None = None
    sfreq_reference: float | None = None
    global_order = 0
    for session in sessions:
        for subject in subjects:
            path = cache_path(cache_root, subject, session)
            if not path.exists():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as data:
                x = data["x"].astype(np.float32, copy=True)
                emg = data["emg"].astype(np.float32, copy=True)
                y = data["y"].astype(np.int64, copy=True)
                channels = tuple(data["ch_names"].tolist())
                emg_names = tuple(data["emg_names"].tolist())
                sfreq = float(data["sfreq"])
            if channel_reference is None:
                channel_reference = channels
                emg_reference = emg_names
                sfreq_reference = sfreq
            if (
                channels != channel_reference
                or emg_names != emg_reference
                or sfreq != sfreq_reference
            ):
                raise ValueError(f"Inconsistent cache metadata in {path}")
            xs.append(x)
            emgs.append(emg)
            ys.append(y)
            subject_rows.append(np.full(len(y), subject, dtype=np.int64))
            session_rows.append(np.full(len(y), session, dtype=np.int64))
            order_rows.append(np.arange(global_order, global_order + len(y), dtype=np.int64))
            global_order += len(y)
    assert channel_reference is not None and emg_reference is not None and sfreq_reference is not None
    return OpenBMIBundle(
        x=np.concatenate(xs),
        emg=np.concatenate(emgs),
        y=np.concatenate(ys),
        subject=np.concatenate(subject_rows),
        session=np.concatenate(session_rows),
        trial_order=np.concatenate(order_rows),
        ch_names=channel_reference,
        emg_names=emg_reference,
        sfreq=sfreq_reference,
    )


def validate_openbmi_cache(
    cache_root: Path,
    *,
    subjects: tuple[int, ...] = EXPECTED_SUBJECTS,
    sessions: tuple[int, ...] = EXPECTED_SESSIONS,
) -> list[dict]:
    """Validate processed files without materializing the full dataset in RAM."""
    records: list[dict] = []
    channel_reference: tuple[str, ...] | None = None
    emg_reference: tuple[str, ...] | None = None
    sfreq_reference: float | None = None
    for session in sessions:
        for subject in subjects:
            path = cache_path(cache_root, subject, session)
            if not path.exists():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as data:
                required = {
                    "x",
                    "emg",
                    "y",
                    "ch_names",
                    "emg_names",
                    "sfreq",
                    "source_url",
                    "source_sha256",
                }
                missing = required - set(data.files)
                if missing:
                    raise ValueError(f"Missing {sorted(missing)} in {path}")
                x = data["x"]
                emg = data["emg"]
                y = data["y"]
                channels = tuple(data["ch_names"].tolist())
                emg_names = tuple(data["emg_names"].tolist())
                sfreq = float(data["sfreq"])
                if x.shape != (100, 62, 1000) or emg.shape != (100, 4, 1000):
                    raise ValueError(f"Unexpected data shape in {path}: {x.shape}, {emg.shape}")
                if not np.isfinite(x).all() or not np.isfinite(emg).all():
                    raise ValueError(f"Non-finite values in {path}")
                classes, counts = np.unique(y, return_counts=True)
                if not np.array_equal(classes, np.asarray([0, 1])) or not np.array_equal(
                    counts, np.asarray([50, 50])
                ):
                    raise ValueError(f"Unexpected class balance in {path}: {classes}, {counts}")
                if channel_reference is None:
                    channel_reference = channels
                    emg_reference = emg_names
                    sfreq_reference = sfreq
                if (
                    channels != channel_reference
                    or emg_names != emg_reference
                    or sfreq != sfreq_reference
                ):
                    raise ValueError(f"Inconsistent cache metadata in {path}")
                records.append(
                    {
                        "subject": subject,
                        "session": session,
                        "n_trials": int(len(y)),
                        "n_channels": int(x.shape[1]),
                        "n_emg_channels": int(emg.shape[1]),
                        "n_samples": int(x.shape[2]),
                        "sfreq": sfreq,
                        "source_url": str(data["source_url"]),
                        "source_sha256": str(data["source_sha256"]),
                        "cache": str(path),
                        "cache_bytes": path.stat().st_size,
                        "status": "validated",
                    }
                )
    manifest = {
        "dataset": "OpenBMI / Lee2019_MI",
        "data_doi": "10.5524/100542",
        "retained_phase": "labeled offline MI train phase",
        "raw_files_retained": False,
        "n_subjects": len(subjects),
        "n_sessions": len(sessions),
        "n_trials": int(sum(record["n_trials"] for record in records)),
        "records": records,
    }
    cache_root.mkdir(parents=True, exist_ok=True)
    (cache_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=Path("data/openbmi/raw"))
    parser.add_argument(
        "--cache-root", type=Path, default=Path("data/openbmi/processed_250hz_car")
    )
    parser.add_argument("--subjects", default="1-54")
    parser.add_argument("--sessions", default="1,2")
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if "-" in args.subjects:
        start, end = (int(value) for value in args.subjects.split("-", 1))
        subjects = tuple(range(start, end + 1))
    else:
        subjects = tuple(int(value) for value in args.subjects.split(",") if value)
    sessions = tuple(int(value) for value in args.sessions.split(",") if value)
    if args.validate_only:
        records = validate_openbmi_cache(
            args.cache_root, subjects=subjects, sessions=sessions
        )
        print(
            f"[OpenBMI] validated {len(records)} caches and "
            f"{sum(record['n_trials'] for record in records)} trials",
            flush=True,
        )
    else:
        prepare_openbmi(
            args.raw_root,
            args.cache_root,
            subjects=subjects,
            sessions=sessions,
            delete_raw=not args.keep_raw,
            workers=max(1, args.workers),
        )


if __name__ == "__main__":
    main()
