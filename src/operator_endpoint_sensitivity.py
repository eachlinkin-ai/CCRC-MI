from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import load_bcic2a_ordered, loso_split_subjects
from competitive_explainer_analysis import (
    encoding_comparisons,
    encoding_predictions,
    pooled_risk_comparisons,
    risk_comparisons,
)
from conditional_geometry_matching_analysis import control_views
from controlled_shortcut_validation import (
    class_spatial_templates,
    inject_spatial_shortcut,
    inject_spectral_shortcut,
    model_probabilities,
    muscle_spatial_template,
    normalize_with_source_stats,
    probability_distance_response,
    select_conditional_controls,
)
from counterfactual_ops import remove_artifact_muscle_band
from external_artifact_injection_validation import load_wave_bank
from train_audit_sota_loso import (
    ARCHITECTURE_MODEL_BUILDERS,
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    preprocess_epochs,
)


VARIANTS = {
    "default": {"low": 30.0, "high": 40.0, "filter_order": 5},
    "order_3": {"low": 30.0, "high": 40.0, "filter_order": 3},
    "order_7": {"low": 30.0, "high": 40.0, "filter_order": 7},
    "muscle_wide": {"low": 29.0, "high": 41.0, "filter_order": 5},
    "muscle_narrow": {"low": 31.0, "high": 39.0, "filter_order": 5},
}


def _build_injector(
    encoding: str,
    *,
    eegdenoise_root: Path,
    n_times: int,
    sfreq: float,
    snr_db: float,
):
    if encoding == "spectral":
        bands = [(30.0, 32.5), (32.5, 35.0), (35.0, 37.5), (37.5, 40.0)]
        banks = [
            load_wave_bank(
                eegdenoise_root / "data",
                "EMG_all_epochs.npy",
                n_times,
                sfreq,
                band,
            )
            for band in bands
        ]
        n_waves = min(len(bank) for bank in banks)
        wave_banks = np.stack([bank[:n_waves] for bank in banks])
        template = muscle_spatial_template()

        def inject(x, wave_index, identity_index):
            return inject_spectral_shortcut(
                x,
                wave_banks,
                wave_index,
                identity_index,
                template,
                snr_db,
            )

        return inject, n_waves

    waves = load_wave_bank(
        eegdenoise_root / "data",
        "EMG_all_epochs.npy",
        n_times,
        sfreq,
        (30.0, 40.0),
    )
    templates = class_spatial_templates()

    def inject(x, wave_index, identity_index):
        return inject_spatial_shortcut(
            x,
            waves,
            wave_index,
            identity_index,
            templates,
            snr_db,
        )

    return inject, len(waves)


def _resolve_checkpoint(path_value: str) -> Path:
    checkpoint = Path(path_value)
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    return checkpoint


def _load_model(checkpoint_path: Path, n_channels: int, n_times: int, device):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_key = str(payload["model_key"]).lower()
    model_id, builder = ARCHITECTURE_MODEL_BUILDERS[model_key]
    if model_id != payload["model_id"]:
        raise ValueError(f"checkpoint model mismatch: {checkpoint_path}")
    model = builder(n_channels=n_channels, n_classes=4, n_times=n_times)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model


def _variant_coordinates(
    frame: pd.DataFrame,
    *,
    encoding: str,
    run_dir: Path,
    bundle,
    x_all: np.ndarray,
    sfreq: float,
    inject,
    n_waves: int,
    variant: str,
    settings: dict,
    device: torch.device,
    batch_size: int,
    risk_only: bool,
) -> pd.DataFrame:
    if variant == "default":
        result = frame.copy()
        result.insert(0, "operator_variant", variant)
        return result

    rows = []
    operator = partial(remove_artifact_muscle_band, **settings)
    for seed in sorted(frame.seed.unique()):
        for fold_id in sorted(frame.fold_id.unique()):
            split = loso_split_subjects(int(fold_id))
            train_mask = np.isin(bundle.subject, split["train_subjects"])
            val_mask = bundle.subject == split["val_subject"]
            test_mask = bundle.subject == split["test_subject"]
            clean_train = x_all[train_mask]
            clean_val = x_all[val_mask]
            clean_test = x_all[test_mask]
            y_test = bundle.y[test_mask]

            source_mean = clean_train.mean(axis=(0, 2), keepdims=True)
            source_std = np.maximum(clean_train.std(axis=(0, 2), keepdims=True), 1e-6)
            clean_train_z = normalize_with_source_stats(
                clean_train, source_mean, source_std
            )

            rng = np.random.default_rng(int(seed) * 100 + int(fold_id))
            rng.integers(0, n_waves, size=len(clean_train))
            wave_val = rng.integers(0, n_waves, size=len(clean_val))
            wave_test = rng.integers(0, n_waves, size=len(clean_test))
            val_consistent = inject(clean_val, wave_val, bundle.y[val_mask])
            test_consistent = inject(clean_test, wave_test, y_test)
            val_consistent_z = normalize_with_source_stats(
                val_consistent, source_mean, source_std
            )
            x_test = normalize_with_source_stats(
                test_consistent, source_mean, source_std
            )

            if risk_only:
                target = operator(x_test, sfreq)
                controls = selected = random_selected = None
            else:
                target, controls, selected = select_conditional_controls(
                    clean_train_z,
                    val_consistent_z,
                    x_test,
                    sfreq,
                    operator=operator,
                )
                random_rng = np.random.default_rng(
                    int(seed) * 100000 + int(fold_id) + 731
                )
                random_selected = np.stack(
                    [
                        random_rng.choice(7, size=3, replace=False)
                        for _ in range(len(x_test))
                    ]
                )

            block = frame[
                frame.seed.eq(seed) & frame.fold_id.eq(fold_id)
            ].copy()
            for _, original in block.iterrows():
                checkpoint = _resolve_checkpoint(str(original.checkpoint))
                model = _load_model(
                    checkpoint, x_test.shape[1], x_test.shape[2], device
                )
                temperature = float(original.temperature)
                p_base = model_probabilities(
                    model, x_test, device, temperature, batch_size
                )
                p_target = model_probabilities(
                    model, target, device, temperature, batch_size
                )
                target_response = probability_distance_response(p_base, p_target)
                result = original.to_dict()
                result.update(
                    {
                        "operator_variant": variant,
                        "AR_muscle_prob": float(target_response.mean()),
                        "muscle_max_probability_change": float(
                            np.abs(p_base.max(axis=1) - p_target.max(axis=1)).mean()
                        ),
                    }
                )
                if risk_only:
                    rows.append(result)
                    del model
                    continue
                control_response = []
                for control_index in range(7):
                    p_control = model_probabilities(
                        model,
                        controls[:, control_index],
                        device,
                        temperature,
                        batch_size,
                    )
                    control_response.append(
                        probability_distance_response(p_base, p_control)
                    )
                control_response = np.stack(control_response, axis=1)
                matched = np.take_along_axis(
                    control_response, selected, axis=1
                ).mean(axis=1)
                nearest = np.take_along_axis(
                    control_response, selected[:, :1], axis=1
                ).mean(axis=1)
                random = np.take_along_axis(
                    control_response, random_selected, axis=1
                ).mean(axis=1)
                all_controls = control_response.mean(axis=1)

                result.update(
                    {
                        "matched_muscle_control_response_prob": float(matched.mean()),
                        "A_muscle_prob": float(
                            np.abs(target_response - matched).mean()
                        ),
                        "A_muscle_prob_signed": float(
                            (target_response - matched).mean()
                        ),
                        "nearest_muscle_control_response_prob": float(nearest.mean()),
                        "random_muscle_control_response_prob": float(random.mean()),
                        "all_muscle_control_response_prob": float(
                            all_controls.mean()
                        ),
                        "A_muscle_nearest_prob": float(
                            np.abs(target_response - nearest).mean()
                        ),
                        "A_muscle_nearest_prob_signed": float(
                            (target_response - nearest).mean()
                        ),
                        "A_muscle_random_prob": float(
                            np.abs(target_response - random).mean()
                        ),
                        "A_muscle_random_prob_signed": float(
                            (target_response - random).mean()
                        ),
                        "A_muscle_all_prob": float(
                            np.abs(target_response - all_controls).mean()
                        ),
                        "A_muscle_all_prob_signed": float(
                            (target_response - all_controls).mean()
                        ),
                    }
                )
                rows.append(result)
                del model
            print(
                f"[endpoint] {encoding} {variant} seed={seed} fold={fold_id}",
                flush=True,
            )
    return pd.DataFrame(rows)


def _summarize_variant(
    spectral: pd.DataFrame,
    spatial: pd.DataFrame,
    *,
    variant: str,
    risk_only: bool,
) -> dict:
    prediction_frames = []
    per_encoding = {}
    for encoding, frame in (("spectral", spectral), ("spatial", spatial)):
        comparisons, _, _, predictions = risk_comparisons(
            frame, encoding=encoding, bootstrap_samples=100
        )
        prediction_frames.append(predictions)
        row = comparisons[
            comparisons.comparator.eq("base")
        ].iloc[0]
        per_encoding[encoding] = float(row.ccrc_rmse)
    pooled = pooled_risk_comparisons(
        pd.concat(prediction_frames, ignore_index=True), bootstrap_samples=100
    )
    pooled_row = pooled[pooled.comparator.eq("base")].iloc[0]
    result = {
        "variant": variant,
        "spectral_shift_loss_loao_rmse": per_encoding["spectral"],
        "spatial_shift_loss_loao_rmse": per_encoding["spatial"],
        "pooled_shift_loss_loao_rmse": float(pooled_row.ccrc_rmse),
        "n_rows": int(len(spectral) + len(spatial)),
    }
    if not risk_only:
        encoding_prediction = encoding_predictions(spectral, spatial)
        encoding = encoding_comparisons(
            encoding_prediction, bootstrap_samples=100
        )
        encoding_row = encoding[encoding.comparator.eq("base")].iloc[0]
        result["encoding_loao_auroc"] = float(encoding_row.ccrc_auroc)
    return result


def run(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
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

    result_frames = {}
    requested_encodings = [value.strip() for value in args.encodings.split(",")]
    requested_variants = [value.strip() for value in args.variants.split(",")]
    unknown = set(requested_variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"unknown variants: {sorted(unknown)}")
    requested_seeds = [int(value) for value in args.seeds.split(",") if value]
    requested_folds = [int(value) for value in args.folds.split(",") if value]
    requested_models = [value.strip() for value in args.models.split(",") if value]

    for encoding, run_dir in (
        ("spectral", args.spectral_dir),
        ("spatial", args.spatial_dir),
    ):
        if encoding not in requested_encodings:
            continue
        frame = pd.read_csv(run_dir / "controlled_shortcut_runs.csv")
        frame = frame[
            frame.shortcut_probability.isin([0.25, 0.50])
        ].copy()
        frame = frame[
            frame.seed.isin(requested_seeds)
            & frame.fold_id.isin(requested_folds)
            & frame.model_id.isin(requested_models)
        ].copy()
        inject, n_waves = _build_injector(
            encoding,
            eegdenoise_root=args.eegdenoise_root,
            n_times=x_all.shape[-1],
            sfreq=sfreq,
            snr_db=float(frame.snr_db.iloc[0]),
        )
        for variant in requested_variants:
            settings = VARIANTS[variant]
            output_path = args.output_dir / f"{encoding}_{variant}.csv"
            if args.resume and output_path.exists():
                result = pd.read_csv(output_path)
            else:
                result = _variant_coordinates(
                    frame,
                    encoding=encoding,
                    run_dir=run_dir,
                    bundle=bundle,
                    x_all=x_all,
                    sfreq=sfreq,
                    inject=inject,
                    n_waves=n_waves,
                    variant=variant,
                    settings=settings,
                    device=device,
                    batch_size=args.batch_size,
                    risk_only=args.risk_only,
                )
                result.to_csv(output_path, index=False)
            result_frames[(encoding, variant)] = result

    if set(requested_encodings) != {"spectral", "spatial"}:
        return args.output_dir
    summaries = []
    for variant in requested_variants:
        summaries.append(
            _summarize_variant(
                result_frames[("spectral", variant)],
                result_frames[("spatial", variant)],
                variant=variant,
                risk_only=args.risk_only,
            )
        )
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(args.output_dir / "operator_endpoint_sensitivity.csv", index=False)
    payload = {
        "design": "checkpoint-only one-factor operator sensitivity on the controlled EMG shortcut endpoints",
        "variants": VARIANTS,
        "primary_levels": [0.25, 0.50],
        "results": summary_frame.to_dict(orient="records"),
        "pooled_rmse_range": [
            float(summary_frame.pooled_shift_loss_loao_rmse.min()),
            float(summary_frame.pooled_shift_loss_loao_rmse.max()),
        ],
    }
    if "encoding_loao_auroc" in summary_frame:
        payload["encoding_auroc_range"] = [
            float(summary_frame.encoding_loao_auroc.min()),
            float(summary_frame.encoding_loao_auroc.max()),
        ]
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return args.output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "operator_endpoint_sensitivity",
    )
    parser.add_argument(
        "--spectral-dir",
        type=Path,
        default=ROOT / "outputs" / "strong_accept_ig_pilot_spectral",
    )
    parser.add_argument(
        "--spatial-dir",
        type=Path,
        default=ROOT / "outputs" / "strong_accept_ig_pilot_spatial_snr0",
    )
    parser.add_argument(
        "--eegdenoise-root",
        type=Path,
        default=ROOT / "external" / "EEGdenoiseNet",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encodings", default="spectral,spatial")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument(
        "--models", default="EEGNet,FBCNet,EEGConformer,AGTCNet"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--risk-only",
        action="store_true",
        help="Recompute only AR_M and its controlled shift-loss endpoint.",
    )
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    print(run(args))


if __name__ == "__main__":
    main()
