"""Unit tests for core experiment modules: evaluation, models, feature_selection, allergen_baselines."""

import numpy as np
import pytest


def test_compute_binary_metrics_perfect_and_imbalanced():
    from src.evaluation import compute_binary_metrics, tune_threshold_mcc

    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 0, 0, 1])
    y_score = np.array([0.9, 0.8, 0.4, 0.2, 0.1, 0.05, 0.3, 0.6])

    m = compute_binary_metrics(y_true, y_pred, y_score)
    assert m["TP"] == 2 and m["FN"] == 1 and m["TN"] == 4 and m["FP"] == 1
    assert m["Sn"] == pytest.approx(2 / 3)
    assert m["Sp"] == pytest.approx(4 / 5)
    assert m["Acc"] == pytest.approx(6 / 8)
    assert m["NER"] == pytest.approx((2 / 3 + 4 / 5) / 2)
    assert -1.0 <= m["MCC"] <= 1.0
    assert 0.0 <= m["ROC_AUC"] <= 1.0
    assert 0.0 <= m["PR_AUC"] <= 1.0

    best_thr, best_mcc = tune_threshold_mcc(y_true, y_score)
    assert 0.0 < best_thr < 1.0
    assert best_mcc >= m["MCC"]


def test_paired_wilcoxon_handles_identical_and_better():
    from src.evaluation import paired_wilcoxon_test

    a = np.array([0.85, 0.86, 0.84, 0.87, 0.85, 0.88, 0.86, 0.85])
    b = np.array([0.75, 0.76, 0.74, 0.77, 0.75, 0.78, 0.76, 0.75])
    res_diff = paired_wilcoxon_test(a, b)
    assert res_diff["p_value"] < 0.05
    assert res_diff["mean_diff"] == pytest.approx(0.10)

    res_same = paired_wilcoxon_test(a, a)
    assert res_same["p_value"] == pytest.approx(1.0)
    assert res_same["mean_diff"] == pytest.approx(0.0)


def test_models_factory_fits_and_scores_all_classifiers():
    from src.models import build_models, get_positive_scores

    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 12))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)

    models = build_models(seed=42, fast_mode=True)
    assert "Extra Trees" in models
    assert "CatBoost" in models
    assert "LightGBM" in models
    assert "SVM-RBF" in models
    assert "Random Forest" in models
    assert len(models) >= 9

    for name, mdl in models.items():
        mdl.fit(X[:60], y[:60])
        pred = mdl.predict(X[60:])
        score = get_positive_scores(mdl, X[60:])
        assert pred.shape == (20,), f"Bad pred shape for {name}"
        assert score.shape == (20,), f"Bad score shape for {name}"
        assert np.all(np.isfinite(score)), f"Non-finite scores for {name}"


def test_feature_selection_methods_return_valid_indices():
    from src.feature_selection import fast_sfs_knn_mcc, select_features_fold

    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 15))
    y = (X[:, 2] * 2.0 - X[:, 5] > 0).astype(int)

    for method in ("full_79", "anova_top_k", "mi_top_k", "et_embedded_mean", "rf_embedded_mean", "l1_logreg"):
        idx = select_features_fold(method, X, y, k=6, seed=42)
        assert len(idx) >= 1
        assert len(idx) <= 15
        assert len(set(idx)) == len(idx)

    best_idx, curve = fast_sfs_knn_mcc(X, y, max_k=6, knn_k=1, seed=42)
    assert 1 <= len(best_idx) <= 6
    assert len(curve) == 6
    assert 2 in best_idx or 5 in best_idx


def test_allergen_baselines_extractors():
    from src.allergen_baselines import extract_acc_allertop, extract_dpc

    seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
    acc = extract_acc_allertop(seq, max_lag=5)
    dpc = extract_dpc(seq)
    assert acc.shape == (125,)
    assert dpc.shape == (400,)
    assert np.all(np.isfinite(acc))
    assert np.isclose(dpc.sum(), 1.0)
