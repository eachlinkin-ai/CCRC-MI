from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_dataset import load_bcic2a_ordered, loso_split_subjects
from risk_features import probs_from_logits
from train_audit_sota_loso import (
    ARCHITECTURE_MODEL_BUILDERS,
    LOCAL_MOABB_ROOT,
    PREPROCESSING_PROFILES,
    apply_train_zscore,
    collect_logits,
    preprocess_epochs,
    select_temperature,
    set_seed,
    train_model,
)


DEFAULT_MODELS = (
    "eegconformer,atcnet,eegitnet,agtcnet,eegtcnet,stmambanet,mirepnet"
)


def run(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    profile = PREPROCESSING_PROFILES[args.preproc_profile]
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
        apply_filter=bool(profile["apply_filter"] or profile["profile_bandpass"]),
        rereference=str(profile["rereference"]),
    )

    model_keys = [value.strip().lower() for value in args.models.split(",")]
    seeds = [int(value) for value in args.seeds.split(",")]
    folds = [int(value) for value in args.folds.split(",")]
    unknown = sorted(set(model_keys) - set(ARCHITECTURE_MODEL_BUILDERS))
    if unknown:
        raise ValueError(f"Unknown model keys: {unknown}")

    for seed in seeds:
        seed_dir = args.output_dir / f"seed_{seed}"
        checkpoint_root = seed_dir / "checkpoints"
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        partial_path = seed_dir / "model_loso.partial.csv"
        rows = (
            pd.read_csv(partial_path).to_dict(orient="records")
            if args.resume and partial_path.exists()
            else []
        )
        completed = {
            (str(row["model_id"]), int(row["fold_id"])) for row in rows
        }

        for fold_id in folds:
            split = loso_split_subjects(fold_id)
            train = np.isin(bundle.subject, split["train_subjects"])
            val = bundle.subject == split["val_subject"]
            test = bundle.subject == split["test_subject"]
            x_train, x_val, x_test = apply_train_zscore(
                x_all[train], x_all[val], x_all[test]
            )
            y_train, y_val, y_test = bundle.y[train], bundle.y[val], bundle.y[test]

            for model_key in model_keys:
                model_id, builder = ARCHITECTURE_MODEL_BUILDERS[model_key]
                key = (model_id, fold_id)
                if key in completed:
                    print(
                        f"[architecture-train] skip {model_id} seed={seed} fold={fold_id}",
                        flush=True,
                    )
                    continue
                set_seed(seed + 10000 * fold_id)
                model = builder(
                    n_channels=x_train.shape[1],
                    n_classes=4,
                    n_times=x_train.shape[2],
                )
                print(
                    f"[architecture-train] {model_id} seed={seed} fold={fold_id}",
                    flush=True,
                )
                model, train_info = train_model(
                    model,
                    x_train,
                    y_train,
                    x_val,
                    y_val,
                    device=device,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    optimizer_name="adam",
                    gradient_clip_val=3.0,
                    num_workers=0,
                    prefetch_factor=2,
                    scheduler_name="linear_warmup_cosine",
                    warmup_epochs=min(5, args.epochs // 4),
                    t_max=args.epochs,
                    eta_min=1e-6,
                )
                val_logits = collect_logits(
                    model, x_val, device, batch_size=args.batch_size
                )
                temperature = select_temperature(val_logits, y_val)
                test_logits = collect_logits(
                    model, x_test, device, batch_size=args.batch_size
                )
                probabilities = probs_from_logits(test_logits, temperature)
                prediction = probabilities.argmax(axis=1)
                checkpoint = checkpoint_root / model_id / f"fold_{fold_id}.pt"
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_id": model_id,
                        "fold_id": fold_id,
                        "state_dict": model.state_dict(),
                        "builder_registry": "architecture-specific",
                        "builder_class": builder.__name__,
                        "train_info": train_info,
                        "split": split,
                        "preprocessing": {
                            "profile": args.preproc_profile,
                            "tmin": profile["tmin"],
                            "tmax": profile["tmax"],
                            "rereference": profile["rereference"],
                            "zscore": "training-subject channel-wise",
                            "sfreq": sfreq,
                        },
                    },
                    checkpoint,
                )
                rows.append(
                    {
                        "seed": seed,
                        "model_id": model_id,
                        "builder_class": builder.__name__,
                        "fold_id": fold_id,
                        "test_subject": split["test_subject"],
                        "val_subject": split["val_subject"],
                        "accuracy": accuracy_score(y_test, prediction),
                        "balanced_accuracy": balanced_accuracy_score(
                            y_test, prediction
                        ),
                        "kappa": cohen_kappa_score(y_test, prediction),
                        "temperature": temperature,
                        "parameter_count": sum(
                            parameter.numel() for parameter in model.parameters()
                        ),
                        "epochs_ran": int(train_info["epochs_ran"]),
                        "best_val_accuracy": float(
                            train_info["best_val_accuracy"]
                        ),
                    }
                )
                completed.add(key)
                pd.DataFrame(rows).to_csv(partial_path, index=False)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        frame = pd.DataFrame(rows)
        frame.to_csv(seed_dir / "model_loso.csv", index=False)
        (seed_dir / "run_summary.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "models": model_keys,
                    "folds": folds,
                    "builder_registry": "architecture-specific",
                    "preprocessing": profile,
                    "n_completed": len(frame),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return args.output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/architecture_specific_checkpoints",
    )
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--folds", default="1,2,3,4,5,6,7,8,9")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=9e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--preproc-profile", default="mi_sota_car_250")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    print(run(args))


if __name__ == "__main__":
    main()
