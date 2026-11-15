"""Kiểm tra selector ANOVA/MI: xếp hạng, cột hằng, k, tie-break schema."""

from __future__ import annotations

import numpy as np
import pytest

from tin_sinh.schema import FEATURE_NAMES
from tin_sinh.selection import K_GRID, fit_selector


def _toy(n: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    X = rng.normal(size=(n, 79))
    X[:, 0] = signal * 3
    X[:, 1] = signal * 2
    X[:, 5] = 7.0  # cột hằng
    y = (signal > 0).astype(np.int64)
    return X, y


@pytest.mark.parametrize("method", ["anova", "mi"])
def test_signal_features_are_ranked_first(method):
    X, y = _toy()
    result = fit_selector(method, X, y, k=3)
    assert result.selected_indices.size == 3
    assert {0, 1} <= set(result.selected_indices.tolist())
    top_two = set(np.argsort(-result.scores, kind="stable")[:2].tolist())
    assert top_two == {0, 1}


@pytest.mark.parametrize("method", ["anova", "mi"])
def test_constant_column_is_never_selected(method):
    X, y = _toy()
    result = fit_selector(method, X, y, k=20)
    assert result.n_constant == 1
    assert result.constant_names == ("AAC6",)  # cột thứ 6 theo schema (index 5)
    assert "AAC6" not in result.selected_names
    assert result.scores[5] == -np.inf


@pytest.mark.parametrize("method", ["anova", "mi"])
def test_selection_is_sorted_and_unique(method):
    X, y = _toy()
    result = fit_selector(method, X, y, k=10)
    assert len(set(result.selected_names)) == 10
    assert list(result.selected_indices) == sorted(result.selected_indices)
    ordered = tuple(FEATURE_NAMES[i] for i in result.selected_indices)
    assert result.selected_names == ordered


def test_mi_is_deterministic_with_seed():
    X, y = _toy()
    first = fit_selector("mi", X, y, k=5, seed=42)
    second = fit_selector("mi", X, y, k=5, seed=42)
    assert first.selected_names == second.selected_names


def test_equal_scores_break_by_schema_order():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 79))
    X[:, 10] = X[:, 3]  # hai cột giống nhau -> cùng F
    y = (X[:, 3] > 0).astype(np.int64)
    result = fit_selector("anova", X, y, k=2)
    tied = [i for i in result.selected_indices if i in (3, 10)]
    assert tied == [3, 10]


@pytest.mark.parametrize("k", [0, -1, 80, 2.5])
def test_invalid_k_is_rejected(k):
    X, y = _toy()
    with pytest.raises(ValueError):
        fit_selector("anova", X, y, k)  # type: ignore[arg-type]


def test_unknown_method_is_rejected():
    X, y = _toy()
    with pytest.raises(ValueError):
        fit_selector("pca", X, y, k=5)


def test_single_class_is_rejected():
    X, _ = _toy()
    with pytest.raises(ValueError):
        fit_selector("anova", X, np.zeros(X.shape[0], dtype=np.int64), k=5)


def test_all_constant_columns_are_rejected():
    X = np.ones((10, 79))
    y = np.array([0, 1] * 5)
    with pytest.raises(ValueError):
        fit_selector("anova", X, y, k=5)


def test_k_larger_than_non_constant_count_is_rejected():
    X = np.zeros((20, 79))
    X[:, 0] = np.arange(20)
    y = np.array([0, 1] * 10)
    with pytest.raises(ValueError):
        fit_selector("anova", X, y, k=2)


def test_k_grid_matches_protocol():
    assert K_GRID == (5, 10, 20, 30, 40, 60)
