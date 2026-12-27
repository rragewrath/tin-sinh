"""Binary classification evaluation metrics, threshold tuning, and statistical tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float | int]:
    """Compute standard bioinformatics allergenicity evaluation metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    ys = np.asarray(y_score, dtype=float)

    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    sn = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    sp = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    acc = float(accuracy_score(yt, yp))
    ner = float(balanced_accuracy_score(yt, yp))
    f1 = float(f1_score(yt, yp, zero_division=0))
    mcc = float(matthews_corrcoef(yt, yp))
    roc_auc = float(roc_auc_score(yt, ys)) if len(np.unique(yt)) == 2 else float("nan")
    pr_auc = float(average_precision_score(yt, ys)) if len(np.unique(yt)) == 2 else float("nan")

    return {
        "Sn": sn,
        "Sp": sp,
        "Acc": acc,
        "NER": ner,
        "F1": f1,
        "MCC": mcc,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


def tune_threshold_mcc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    grid_size: int = 101,
) -> tuple[float, float]:
    """Find probability/score threshold maximizing MCC (must be called on train/OOF only)."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    lo, hi = float(np.percentile(ys, 5)), float(np.percentile(ys, 95))
    if lo >= hi:
        return 0.5, float(matthews_corrcoef(yt, (ys >= 0.5).astype(int)))

    thresholds = np.linspace(lo, hi, grid_size)
    best_thr = 0.5
    best_mcc = -2.0
    for thr in thresholds:
        pred = (ys >= thr).astype(int)
        score = float(matthews_corrcoef(yt, pred))
        if score > best_mcc:
            best_mcc = score
            best_thr = float(thr)
    return best_thr, best_mcc


def paired_wilcoxon_test(
    scores_a: np.ndarray | list[float],
    scores_b: np.ndarray | list[float],
) -> dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test comparing model A against model B."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diff = a - b
    mean_diff = float(np.mean(diff))
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "mean_diff": 0.0}
    stat, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return {"statistic": float(stat), "p_value": float(p_val), "mean_diff": mean_diff}


def aggregate_fold_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate per-fold metric dicts into mean and std summaries."""
    keys = ("Sn", "Sp", "Acc", "NER", "F1", "MCC", "ROC_AUC", "PR_AUC")
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(m[k]) for m in fold_metrics], dtype=float)
        out[k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return out
