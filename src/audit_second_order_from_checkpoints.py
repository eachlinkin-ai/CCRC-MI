from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

WORK_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = WORK_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from audit_dataset import load_bcic2a_ordered, loso_split_subjects, verify_bcic2a_files
from train_audit_sota_loso import (
    ARCHITECTURE_MODEL_BUILDERS,
    LOCAL_MOABB_ROOT,
    MODEL_BUILDERS,
    PREPROCESSING_PROFILES,
    apply_train_zscore,
    audit_trained_fold,
    build_artifact_groups,
    build_audit_usefulness,
    compact_trial_risk_for_xlsx,
    preprocess_epochs,
    summarize_outputs,
    write_figures,
)


def _builder_by_model_id(
    registry: dict[str, tuple[str, object]],
) -> dict[str, tuple[str, object]]:
    return {
        model_id.lower(): (model_id, builder)
        for _, (model_id, builder) in registry.items()
    }


def _load_model(model_id: str, ckpt_path: Path, n_channels: int, n_times: int, device: torch.device):
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    registry_name = checkpoint.get("builder_registry", "legacy-compatible")
    registry = (
        ARCHITECTURE_MODEL_BUILDERS
        if registry_name == "architecture-specific"
        else MODEL_BUILDERS
    )
    builders = _builder_by_model_id(registry)
    key = model_id.lower()
    if key not in builders:
        raise KeyError(f"No builder for model_id={model_id}; known={sorted(builders)}")
    canonical_id, builder = builders[key]
    model = builder(n_channels=n_channels, n_classes=4, n_times=n_times)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    train_info = dict(checkpoint.get("train_info", {}))
    train_info.update({
        "checkpoint": str(ckpt_path),
        "audit_mode": "second_order_from_locked_checkpoint",
        "second_order_task_cf": "source_train_plus_val_covariance_directions",
        "builder_registry": registry_name,
    })
    return canonical_id, model, train_info


def _selected_model_ids(checkpoint_run: Path, requested: list[str] | None) -> list[str]:
    ckpt_root = checkpoint_run / "checkpoints"
    if requested:
        return requested
    return sorted([p.name for p in ckpt_root.iterdir() if p.is_dir()])


def run(args: argparse.Namespace) -> Path:
    profile = PREPROCESSING_PROFILES[args.preproc_profile]
    out_dir = args.output_dir / time.strftime("ccrc_second_order_audit_%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_check = verify_bcic2a_files(LOCAL_MOABB_ROOT)
    if not dataset_check["ok"]:
        raise FileNotFoundError(dataset_check["missing_files"])
    bundle = load_bcic2a_ordered(LOCAL_MOABB_ROOT, tmin=float(profile["tmin"]), tmax=float(profile["tmax"]))
    x_all, sfreq = preprocess_epochs(
        bundle.x,
        bundle.sfreq,
        target_sfreq=float(profile["sfreq"]),
        low_cut=float(profile["low_cut"]),
        high_cut=float(profile["high_cut"]),
        apply_filter=bool(profile["apply_filter"] or profile["profile_bandpass"]),
        rereference=str(profile["rereference"]),
    )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model_ids = _selected_model_ids(args.checkpoint_run, args.models)
    fold_ids = args.folds or list(range(1, 10))

    trial_frames: list[pd.DataFrame] = []
    model_rows: list[dict] = []
    risk_frames: list[pd.DataFrame] = []
    selective_frames: list[pd.DataFrame] = []
    cf_rows: list[dict] = []
    manifest_rows: list[dict] = []

    for model_id in model_ids:
        for sid in fold_ids:
            split = loso_split_subjects(sid)
            ckpt_path = args.checkpoint_run / "checkpoints" / model_id / f"fold_{sid}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(ckpt_path)

            train_mask = np.isin(bundle.subject, split["train_subjects"])
            val_mask = bundle.subject == split["val_subject"]
            test_mask = bundle.subject == split["test_subject"]
            x_train, y_train = x_all[train_mask], bundle.y[train_mask]
            x_val, y_val = x_all[val_mask], bundle.y[val_mask]
            x_test, y_test = x_all[test_mask], bundle.y[test_mask]
            x_train, x_val, x_test = apply_train_zscore(x_train, x_val, x_test)

            canonical_id, model, train_info = _load_model(
                model_id,
                ckpt_path,
                n_channels=x_train.shape[1],
                n_times=x_train.shape[2],
                device=device,
            )
            print(f"[second-order-audit] {canonical_id} fold S{sid}", flush=True)
            result = audit_trained_fold(
                model_id=canonical_id,
                fold_id=sid,
                split=split,
                model=model,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                x_test=x_test,
                y_test=y_test,
                trial_order=bundle.trial_order[test_mask],
                sfreq=sfreq,
                device=device,
                train_info=train_info,
            )
            trial_frames.append(result["trial"])
            model_rows.append(result["model_loso"])
            risk_frames.append(result["risk"])
            selective_frames.append(result["selective"])
            cf_rows.append(result["cf_validity"])
            manifest_rows.append({
                "model_id": canonical_id,
                "fold_id": sid,
                "checkpoint": str(ckpt_path),
                "audit_mode": "second_order_from_locked_checkpoint",
                "uses_target_labels_for_decision": False,
                "uses_future_target_trials": False,
                "covariance_direction_source": "train_plus_validation_subjects_only",
            })

    trial_df = pd.concat(trial_frames, ignore_index=True) if trial_frames else pd.DataFrame()
    model_loso = pd.DataFrame(model_rows)
    risk_cal = pd.concat(risk_frames, ignore_index=True) if risk_frames else pd.DataFrame()
    selective = pd.concat(selective_frames, ignore_index=True) if selective_frames else pd.DataFrame()
    cf_validity = pd.DataFrame(cf_rows)
    model_summary, model_tiers = summarize_outputs(model_loso, risk_cal, cf_validity)
    artifact_groups = build_artifact_groups(model_summary)
    audit_usefulness = build_audit_usefulness(risk_cal, selective, cf_validity, artifact_groups)

    baseline_manifest = pd.DataFrame(manifest_rows)
    protocol_checks = pd.DataFrame([{
        **dataset_check,
        "protocol": "BCIC2a LOSO; test subject S_i; validation subject S_{i mod 9 + 1}; train remaining 7 subjects",
        "preproc_profile": args.preproc_profile,
        "preproc_description": profile["description"],
        "time_window": f"{profile['tmin']}-{profile['tmax']}s after trial onset",
        "sfreq": sfreq,
        "first_order_task_cf": "C3/Cz/C4 8-30Hz ERD/ERS attenuation",
        "second_order_task_cf": "source-derived band-limited covariance subspace attenuation",
        "covariance_direction_source": "train_plus_validation_subjects_only",
        "uses_balanced_prior": False,
        "uses_future_trials": False,
        "uses_test_labels_for_decision": False,
        "uses_target_trial_selection": False,
        "risk_threshold_source": "validation_subject_only",
        "normalization_source": "train_subjects_only",
        "early_stopping_source": "locked_checkpoint_validation_subject",
        "audited_models": ",".join(sorted(model_loso["model_id"].unique())) if not model_loso.empty else "",
    }])
    summary = pd.DataFrame([{
        "run_id": out_dir.name,
        "source_checkpoint_run": str(args.checkpoint_run),
        "dataset": "BNCI2014_001",
        "n_models_audited": int(model_loso["model_id"].nunique()) if not model_loso.empty else 0,
        "n_folds": int(len(model_loso)),
        "n_trial_rows": int(len(trial_df)),
        "audit_protocol": "first_order_plus_second_order_task_evidence",
        "workbook": str(out_dir / "audit_results.xlsx"),
    }])

    outputs = {
        "summary.csv": summary,
        "baseline_manifest.csv": baseline_manifest,
        "model_loso.csv": model_loso,
        "risk_calibration.csv": risk_cal,
        "selective_prediction.csv": selective,
        "counterfactual_validity.csv": cf_validity,
        "model_summary.csv": model_summary,
        "model_tiers.csv": model_tiers,
        "audit_usefulness.csv": audit_usefulness,
        "artifact_groups.csv": artifact_groups,
        "trial_risk_scores.csv": trial_df,
        "trial_risk_scores_xlsx.csv": compact_trial_risk_for_xlsx(trial_df),
        "protocol_checks.csv": protocol_checks,
    }
    for name, df in outputs.items():
        df.to_csv(out_dir / name, index=False, encoding="utf-8-sig")
    write_figures(out_dir, risk_cal, selective, model_summary)
    (out_dir / "run_summary.json").write_text(json.dumps({
        "output_dir": str(out_dir),
        "source_checkpoint_run": str(args.checkpoint_run),
        "model_summary_rows": int(len(model_summary)),
        "trial_rows": int(len(trial_df)),
        "dataset_check": dataset_check,
        "models": model_ids,
        "folds": fold_ids,
        "preproc_profile": args.preproc_profile,
        "preprocessing": profile,
        "device": str(device),
        "audit_protocol": "first_order_plus_second_order_task_evidence",
        "first_order_task_cf": "ERD/ERS TaskCF",
        "second_order_task_cf": "CovarianceTaskCF",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.skip_workbook:
        import export_audit_workbook
        export_audit_workbook.SHEET_FILES.update({
            "Audit_Usefulness": "audit_usefulness.csv",
            "Artifact_Groups": "artifact_groups.csv",
        })
        export_audit_workbook.export_workbook(out_dir)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=WORK_ROOT / "outputs" / "second_order_runs")
    parser.add_argument("--preproc-profile", choices=sorted(PREPROCESSING_PROFILES), default="mi_sota_car_250")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--folds", nargs="*", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-workbook", action="store_true")
    args = parser.parse_args()
    out_dir = run(args)
    print(json.dumps({"output_dir": str(out_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
