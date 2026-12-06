from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    precision_recall_curve,
    roc_auc_score,
)


def probs_from_logits(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    return softmax(logits / max(float(temp), 1e-6), axis=1)


def prob_stats(p: np.ndarray) -> dict[str, np.ndarray]:
    sorted_p = np.sort(p, axis=1)
    conf = sorted_p[:, -1]
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    entropy = -np.sum(np.clip(p, 1e-9, 1.0) * np.log(np.clip(p, 1e-9, 1.0)), axis=1)
    return {
        "confidence": conf.astype(np.float32),
        "margin": margin.astype(np.float32),
        "entropy": entropy.astype(np.float32),
        "pred": p.argmax(axis=1).astype(np.int64),
    }


def build_risk_frame(
    *,
    y: np.ndarray,
    p_base: np.ndarray,
    p_task: np.ndarray,
    p_cov_task: np.ndarray,
    p_task_all: np.ndarray,
    p_art: np.ndarray,
    p_art_control: np.ndarray,
    p_neg_band: np.ndarray,
    p_neg_nonmotor: np.ndarray,
    p_neg_cov: np.ndarray,
    task_strength_z01: np.ndarray,
    cov_task_strength_z01: np.ndarray,
    artifact_strength_z01: np.ndarray,
) -> pd.DataFrame:
    base = prob_stats(p_base)
    task = prob_stats(p_task)
    cov_task = prob_stats(p_cov_task)
    task_all = prob_stats(p_task_all)
    art = prob_stats(p_art)
    art_control = prob_stats(p_art_control)
    nb = prob_stats(p_neg_band)
    nn = prob_stats(p_neg_nonmotor)
    ncov = prob_stats(p_neg_cov)
    error = (base["pred"] != y).astype(int)
    erd_reliance = base["confidence"] - task["confidence"]
    cov_reliance = base["confidence"] - cov_task["confidence"]
    union_reliance = np.maximum(np.abs(erd_reliance), np.abs(cov_reliance))
    task_strength_union = np.maximum(task_strength_z01, cov_task_strength_z01)
    frame = pd.DataFrame({
        "label": y.astype(int),
        "pred_base": base["pred"],
        "pred_task_cf": task["pred"],
        "pred_cov_task_cf": cov_task["pred"],
        "pred_task_all_cf": task_all["pred"],
        "pred_artifact_cf": art["pred"],
        "pred_artifact_control": art_control["pred"],
        "confidence": base["confidence"],
        "entropy": base["entropy"],
        "margin": base["margin"],
        "conf_task_cf": task["confidence"],
        "conf_cov_task_cf": cov_task["confidence"],
        "conf_task_all_cf": task_all["confidence"],
        "conf_artifact_cf": art["confidence"],
        "conf_artifact_control": art_control["confidence"],
        "conf_neg_band": nb["confidence"],
        "conf_neg_nonmotor": nn["confidence"],
        "conf_neg_cov": ncov["confidence"],
        "task_strength_z01": task_strength_z01,
        "cov_task_strength_z01": cov_task_strength_z01,
        "task_evidence_strength_z01": task_strength_union,
        "artifact_strength_z01": artifact_strength_z01,
        "erd_task_reliance": erd_reliance,
        "cov_task_reliance": cov_reliance,
        "task_reliance": union_reliance,
        "artifact_dependence": base["confidence"] - art["confidence"],
        "artifact_flip": (base["pred"] != art["pred"]).astype(int),
        "artifact_control_flip": (base["pred"] != art_control["pred"]).astype(int),
        "cov_negative_control_sensitivity": np.abs(base["confidence"] - ncov["confidence"]),
        "negative_control_sensitivity": (
            np.abs(base["confidence"] - nb["confidence"])
            + np.abs(base["confidence"] - nn["confidence"])
            + np.abs(base["confidence"] - ncov["confidence"])
        ) / 3.0,
        "error": error,
    })
    frame["shortcut_risk"] = (
        frame["confidence"] * frame["conf_task_all_cf"] * (1.0 - frame["task_evidence_strength_z01"])
    )
    frame["confidence_risk"] = 1.0 - frame["confidence"]
    frame["margin_risk"] = 1.0 - frame["margin"]
    frame["task_cf_risk"] = frame["conf_task_all_cf"] * (1.0 - frame["task_evidence_strength_z01"])
    frame["artifact_cf_risk"] = np.maximum(0.0, frame["artifact_dependence"]) + frame["artifact_flip"]
    frame["erd_control_response"] = np.abs(frame["confidence"] - frame["conf_neg_band"])
    frame["cov_control_response"] = np.abs(frame["confidence"] - frame["conf_neg_cov"])
    frame["artifact_response"] = (
        np.abs(frame["confidence"] - frame["conf_artifact_cf"]) + frame["artifact_flip"]
    ) / 2.0
    frame["artifact_control_response"] = (
        np.abs(frame["confidence"] - frame["conf_artifact_control"])
        + frame["artifact_control_flip"]
    ) / 2.0
    frame["task_specificity"] = (
        np.abs(frame["erd_task_reliance"]) - frame["erd_control_response"]
        + np.abs(frame["cov_task_reliance"]) - frame["cov_control_response"]
    ) / 2.0
    frame["artifact_specificity"] = frame["artifact_response"] - frame["artifact_control_response"]
    frame["nuisance_sensitivity"] = (
        frame["erd_control_response"]
        + frame["cov_control_response"]
        + frame["artifact_control_response"]
    ) / 3.0
    frame["task_specificity_deficit"] = np.maximum(-frame["task_specificity"], 0.0)
    frame["artifact_specificity_burden"] = np.maximum(frame["artifact_specificity"], 0.0)
    # Fixed-scale burden score. Signed T and A remain separately reported.
    frame["audit_risk_fixed"] = (
        frame["task_specificity_deficit"]
        + frame["artifact_specificity_burden"]
        + frame["shortcut_risk"]
        + frame["nuisance_sensitivity"]
    ) / 4.0
    return frame


class RiskCalibrator:
    def __init__(self) -> None:
        self.mode = "confidence_fallback"
        self.model: LogisticRegression | None = None
        self.iso: IsotonicRegression | None = None
        self.columns = [
            "confidence_risk",
            "entropy",
            "margin_risk",
            "erd_task_reliance",
            "cov_task_reliance",
            "task_reliance",
            "shortcut_risk",
            "artifact_dependence",
            "artifact_flip",
            "negative_control_sensitivity",
            "task_strength_z01",
            "cov_task_strength_z01",
            "task_evidence_strength_z01",
            "artifact_strength_z01",
        ]

    def fit(self, frame: pd.DataFrame) -> "RiskCalibrator":
        y = frame["error"].to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            self.mode = "confidence_fallback"
            return self
        x = frame[self.columns].to_numpy(dtype=float)
        self.model = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")
        self.model.fit(x, y)
        raw = self.model.predict_proba(x)[:, 1]
        self.iso = IsotonicRegression(out_of_bounds="clip")
        self.iso.fit(raw, y)
        self.mode = "logreg_isotonic"
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            return frame["confidence_risk"].to_numpy(dtype=float)
        raw = self.model.predict_proba(frame[self.columns].to_numpy(dtype=float))[:, 1]
        if self.iso is not None:
            return self.iso.predict(raw)
        return raw


def _safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def _safe_ap(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, score))


def ece_score(y_error: np.ndarray, risk: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (risk >= lo) & (risk <= hi if hi == 1.0 else risk < hi)
        if not np.any(mask):
            continue
        ece += float(mask.mean()) * abs(float(y_error[mask].mean()) - float(risk[mask].mean()))
    return float(ece)


def aurc_score(y_error: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk)  # low risk accepted first
    err_sorted = y_error[order].astype(float)
    cum_err = np.cumsum(err_sorted)
    coverage = np.arange(1, len(err_sorted) + 1) / len(err_sorted)
    selective_risk = cum_err / np.arange(1, len(err_sorted) + 1)
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(selective_risk, coverage))
    return float(np.trapz(selective_risk, coverage))


def risk_metric_row(model_id: str, fold_id: int, frame: pd.DataFrame, risk_col: str, label: str) -> dict:
    y_error = frame["error"].to_numpy(dtype=int)
    risk = np.clip(frame[risk_col].to_numpy(dtype=float), 0.0, 1.0)
    return {
        "model_id": model_id,
        "fold_id": fold_id,
        "risk_method": label,
        "error_auroc": _safe_auc(y_error, risk),
        "error_auprc": _safe_ap(y_error, risk),
        "ece": ece_score(y_error, risk),
        "brier": float(brier_score_loss(y_error, risk)),
        "aurc": aurc_score(y_error, risk),
    }


def selective_rows(model_id: str, fold_id: int, frame: pd.DataFrame, risk_col: str, label: str) -> list[dict]:
    rows = []
    for cov in (0.7, 0.8, 0.9):
        n = max(1, int(round(len(frame) * cov)))
        accepted = frame.sort_values(risk_col, ascending=True).head(n)
        rows.append({
            "model_id": model_id,
            "fold_id": fold_id,
            "risk_method": label,
            "coverage": cov,
            "accepted_trials": int(len(accepted)),
            "selective_accuracy": float(1.0 - accepted["error"].mean()),
        })
    return rows


def classification_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "kappa": float(cohen_kappa_score(y, pred)),
    }
