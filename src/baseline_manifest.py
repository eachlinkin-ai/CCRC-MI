from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "BCI_MI_SOTA_results.xlsx"
BASELINE_DIR = ROOT / "baseline"


REPOS = {
    "braindecode": {
        "models": "Deep ConvNet; Shallow ConvNet",
        "url": "https://github.com/braindecode/braindecode.git",
        "category": "audited_runnable",
        "notes": "Runnable implementation source for Deep/Shallow ConvNet identity.",
    },
    "arl-eegmodels": {
        "models": "EEGNet",
        "url": "https://github.com/vlawhern/arl-eegmodels.git",
        "category": "audited_runnable",
        "notes": "Official EEGNet reference implementation.",
    },
    "FBCNet": {
        "models": "FBCNet",
        "url": "https://github.com/ravikiran-mane/FBCNet.git",
        "category": "audited_runnable",
        "notes": "Official code URL in SOTA workbook.",
    },
    "EEG-Conformer": {
        "models": "EEG Conformer",
        "url": "https://github.com/eeyhsong/EEG-Conformer.git",
        "category": "audited_runnable",
        "notes": "Official code URL in SOTA workbook.",
    },
    "EEG-DG": {
        "models": "EEG-DG",
        "url": "https://github.com/XC-ZhongHIT/EEG-DG.git",
        "category": "audited_runnable",
        "notes": "Official code URL in SOTA workbook.",
    },
    "EEG-ATCNet": {
        "models": "ATCNet",
        "url": "https://github.com/Altaheri/EEG-ATCNet.git",
        "category": "audited_runnable",
        "notes": "Official code URL in SOTA workbook.",
    },
    "EEG-ITNet": {
        "models": "EEG-ITNet",
        "url": "https://github.com/AbbasSalami/EEG-ITNet.git",
        "category": "audited_runnable",
        "notes": "Official code URL in SOTA workbook.",
    },
    "MIRepNet": {
        "models": "MIRepNet",
        "url": "https://github.com/staraink/MIRepNet.git",
        "category": "audited_reproduced",
        "notes": "Official code exists, but clean LOSO audit uses a source-only representation adapter with target fine-tuning disabled.",
    },
    "EEGNeX": {
        "models": "EEGNeX",
        "url": "https://github.com/chenxiachan/EEGNeX.git",
        "category": "audited_reproduced",
        "notes": "Official Keras benchmark source; clean LOSO audit uses a PyTorch EEGNeX_8_32-style adapter under the unified interface.",
    },
}

REPRODUCED_MODELS = {
    "Sinc-EEGNet": "Sinc-initialized temporal-filter EEGNet-style adapter; no official code URL was captured in the SOTA workbook.",
    "EEG-TCNet": "EEGNet front-end plus temporal convolution adapter; no official code URL was captured in the SOTA workbook.",
    "EEG-Inception": "Parallel temporal-kernel inception adapter; no official code URL was captured in the SOTA workbook.",
    "STMambaNet": "Gated state-space-like temporal adapter; no official code URL was captured in the SOTA workbook.",
    "TFOC-Net": "Temporal-frequency optimized convolution adapter; no official code URL was captured in the SOTA workbook.",
    "SCSN-MMD": "Source-only SCSN-MMD-style adapter with target-domain MMD disabled under clean LOSO.",
    "LMDA-Net": "Channel/depth-attention LMDA-Net-style adapter; no official code URL was found in the SOTA workbook or arXiv page.",
}


def _git_commit(path: Path) -> str:
    if not (path / ".git").exists():
        return ""
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def _license_file(path: Path) -> str:
    for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"):
        p = path / name
        if p.exists():
            return name
    return ""


def clone_repos(baseline_dir: Path) -> list[dict]:
    baseline_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for repo_id, meta in REPOS.items():
        dest = baseline_dir / repo_id
        status = "present"
        error = ""
        if not dest.exists():
            try:
                subprocess.check_call(["git", "clone", "--depth", "1", meta["url"], str(dest)])
                status = "cloned"
            except subprocess.CalledProcessError as exc:
                status = "clone_failed"
                error = str(exc)
        rows.append({
            "repo_id": repo_id,
            "models": meta["models"],
            "category": meta["category"],
            "source_url": meta["url"],
            "local_path": str(dest),
            "download_status": status,
            "commit": _git_commit(dest),
            "license_file": _license_file(dest),
            "notes": meta["notes"],
            "error": error,
        })
    return rows


def build_manifest(*, baseline_dir: Path, clone_rows: list[dict] | None = None) -> pd.DataFrame:
    clone_map = {row["repo_id"]: row for row in (clone_rows or [])}
    rows = []
    for repo_id, meta in REPOS.items():
        local_path = baseline_dir / repo_id
        row = clone_map.get(repo_id, {})
        rows.append({
            "model_id": meta["models"],
            "repo_id": repo_id,
            "audit_category": meta["category"],
            "source_url": meta["url"],
            "local_path": str(local_path),
            "download_status": row.get("download_status", "present" if local_path.exists() else "not_downloaded"),
            "commit": row.get("commit", _git_commit(local_path)),
            "license_file": row.get("license_file", _license_file(local_path)),
            "runnable_status": "requires_adapter_or_training",
            "loso_audit_status": "not_yet_audited",
            "notes": meta["notes"],
        })
    for model, note in REPRODUCED_MODELS.items():
        rows.append({
            "model_id": model,
            "repo_id": "paper-reproduction",
            "audit_category": "audited_reproduced",
            "source_url": "",
            "local_path": "",
            "download_status": "no_official_code_url_in_workbook_reproduced_adapter",
            "commit": "",
            "license_file": "",
            "runnable_status": "local_torch_adapter_available",
            "loso_audit_status": "not_yet_audited",
            "notes": note,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "baseline_manifest.csv")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    clone_rows = clone_repos(args.baseline_dir) if args.download else None
    manifest = build_manifest(baseline_dir=args.baseline_dir, clone_rows=clone_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(json.dumps({"rows": len(manifest), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
