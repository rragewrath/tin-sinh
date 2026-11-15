"""Kiểm tra metric: quy tắc null khi mẫu số bằng 0, không giả tạo 0/1."""

from __future__ import annotations

import numpy as np

from tin_sinh.metrics import aggregate, classification_metrics, confusion_counts, mcc


def test_confusion_counts_and_perfect_scores():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 0])
    assert confusion_counts(y_true, y_pred) == {"tp": 2, "tn": 2, "fp": 0, "fn": 0}
    metrics, reasons = classification_metrics(y_true, y_pred, np.array([2.0, 1.0, -1.0, -2.0]))
    assert reasons == {}
    for name in ("accuracy", "precision", "recall", "specificity", "balanced_accuracy", "f1", "mcc"):
        assert metrics[name] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_completely_wrong_predictions():
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([0, 0, 1, 1])
    metrics, _ = classification_metrics(y_true, y_pred, np.array([-1.0, -2.0, 1.0, 2.0]))
    assert metrics["accuracy"] == 0.0
    assert metrics["mcc"] == -1.0
    assert metrics["roc_auc"] == 0.0


def test_undefined_metrics_are_null_with_reason():
    # Toàn nhãn 0: không có positive thật -> recall/MCC/AUC không xác định
    y_true = np.zeros(4, dtype=int)
    y_pred = np.zeros(4, dtype=int)
    metrics, reasons = classification_metrics(y_true, y_pred, np.array([-1.0, -2.0, -3.0, -4.0]))
    assert metrics["recall"] is None
    assert reasons["recall"] == "no_positive_truth"
    assert metrics["balanced_accuracy"] is None
    assert metrics["mcc"] is None
    assert reasons["mcc"] == "undefined_denominator"
    assert metrics["roc_auc"] is None
    assert reasons["roc_auc"] == "single_class"
    assert metrics["precision"] is None  # không có dự đoán dương
    assert reasons["precision"] == "no_positive_predictions"
    # Không được thay bằng 0
    assert metrics["precision"] != 0


def test_no_negative_truth_makes_specificity_null():
    y_true = np.ones(3, dtype=int)
    y_pred = np.array([1, 1, 0])
    metrics, reasons = classification_metrics(y_true, y_pred, np.array([1.0, 0.5, -0.5]))
    assert metrics["specificity"] is None
    assert reasons["specificity"] == "no_negative_truth"
    assert metrics["balanced_accuracy"] is None
    assert reasons["balanced_accuracy"] == "component_undefined"


def test_missing_scores_reports_reason():
    y_true = np.array([1, 0])
    y_pred = np.array([1, 0])
    metrics, reasons = classification_metrics(y_true, y_pred)
    assert metrics["roc_auc"] is None
    assert reasons["roc_auc"] == "score_missing"


def test_mcc_matches_manual_formula():
    y_true = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 1, 1, 0])
    counts = confusion_counts(y_true, y_pred)
    tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
    expected = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    assert mcc(y_true, y_pred) == expected


def test_aggregate_uses_sample_sd_and_valid_counts():
    series = {"mcc": [0.8, 0.9, None, 1.0]}
    result = aggregate(series)["mcc"]
    assert result["n_valid"] == 3
    assert result["n_expected"] == 4
    assert result["mean"] == np.mean([0.8, 0.9, 1.0])
    assert result["sd"] == np.std([0.8, 0.9, 1.0], ddof=1)


def test_aggregate_single_value_has_null_sd():
    result = aggregate({"mcc": [0.5]})["mcc"]
    assert result["n_valid"] == 1
    assert result["sd"] is None


def test_aggregate_all_null():
    result = aggregate({"mcc": [None, None]})["mcc"]
    assert result["n_valid"] == 0
    assert result["mean"] is None
    assert result["sd"] is None
