"""Metric phân loại nhị phân với quy tắc "không xác định là null" của protocol.

Không dùng giá trị mặc định của thư viện khi mẫu số bằng 0: mọi metric không
xác định trả ``None`` kèm lý do, để không ai đọc nhầm 0 thành "dự đoán kém".
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
from sklearn.metrics import roc_auc_score

METRIC_NAMES = (
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "balanced_accuracy",
    "f1",
    "mcc",
    "roc_auc",
)


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """TP/TN/FP/FN với lớp dương là dị nguyên (1)."""
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true và y_pred phải cùng kích thước")
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """MCC từ confusion counts; ``None`` nếu bất kỳ thừa số mẫu số bằng 0."""
    counts = confusion_counts(y_true, y_pred)
    factors = (
        counts["tp"] + counts["fp"],
        counts["tp"] + counts["fn"],
        counts["tn"] + counts["fp"],
        counts["tn"] + counts["fn"],
    )
    if min(factors) == 0:
        return None
    numerator = counts["tp"] * counts["tn"] - counts["fp"] * counts["fn"]
    return float(numerator / math.sqrt(math.prod(factors)))


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    decision_scores: np.ndarray | None = None,
) -> tuple[dict[str, float | None], dict[str, str]]:
    """Trả ``(metrics, null_reasons)``; khóa nào không xác định có mặt trong reasons."""
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    counts = confusion_counts(y_true, y_pred)
    tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
    n = tp + tn + fp + fn

    metrics: dict[str, float | None] = {}
    reasons: dict[str, str] = {}

    metrics["accuracy"] = (tp + tn) / n if n else None
    if metrics["accuracy"] is None:
        reasons["accuracy"] = "empty"

    if tp + fp == 0:
        metrics["precision"] = None
        reasons["precision"] = "no_positive_predictions"
    else:
        metrics["precision"] = tp / (tp + fp)

    if tp + fn == 0:
        metrics["recall"] = None
        reasons["recall"] = "no_positive_truth"
    else:
        metrics["recall"] = tp / (tp + fn)

    if tn + fp == 0:
        metrics["specificity"] = None
        reasons["specificity"] = "no_negative_truth"
    else:
        metrics["specificity"] = tn / (tn + fp)

    if metrics["recall"] is None or metrics["specificity"] is None:
        metrics["balanced_accuracy"] = None
        reasons["balanced_accuracy"] = "component_undefined"
    else:
        metrics["balanced_accuracy"] = (metrics["recall"] + metrics["specificity"]) / 2

    if 2 * tp + fp + fn == 0:
        metrics["f1"] = None
        reasons["f1"] = "no_positive_predictions"
    else:
        metrics["f1"] = 2 * tp / (2 * tp + fp + fn)

    metrics["mcc"] = mcc(y_true, y_pred)
    if metrics["mcc"] is None:
        reasons["mcc"] = "undefined_denominator"

    if decision_scores is None:
        metrics["roc_auc"] = None
        reasons["roc_auc"] = "score_missing"
    else:
        scores = np.asarray(decision_scores, dtype=np.float64)
        if scores.shape[0] != y_true.shape[0]:
            raise ValueError("decision_scores không khớp số mẫu")
        if not np.isfinite(scores).all():
            metrics["roc_auc"] = None
            reasons["roc_auc"] = "non_finite_score"
        elif np.unique(y_true).size < 2:
            metrics["roc_auc"] = None
            reasons["roc_auc"] = "single_class"
        else:
            metrics["roc_auc"] = float(roc_auc_score(y_true, scores))

    return metrics, reasons


def aggregate(values: Mapping[str, list[float | None]]) -> dict[str, dict[str, float | None]]:
    """Mean và SD mẫu (ddof=1) trên các fold hợp lệ, kèm ``n_valid``."""
    result: dict[str, dict[str, float | None]] = {}
    for key, series in values.items():
        valid = [value for value in series if value is not None]
        n_valid = len(valid)
        mean = float(np.mean(valid)) if n_valid else None
        if n_valid >= 2:
            sd: float | None = float(np.std(valid, ddof=1))
        else:
            sd = None
        result[key] = {"n_valid": n_valid, "n_expected": len(series), "mean": mean, "sd": sd}
    return result
