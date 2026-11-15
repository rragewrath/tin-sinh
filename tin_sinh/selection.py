"""Selector filter: ANOVA F-score và mutual information, top-k theo schema.

Selector chỉ được fit trên phần train của scope đang xét; không có scaler dùng
chung phía trước vì hai phương pháp này xếp hạng trên giá trị thô từng cột.
Cột hằng trong train nhận điểm ``-inf`` (không bao giờ được chọn) và được đếm
để ghi cảnh báo, không lọc vĩnh viễn trên toàn dataset.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import f_classif, mutual_info_classif

from .schema import FEATURE_NAMES

METHOD_ANOVA = "anova"
METHOD_MI = "mi"
SELECTOR_METHODS = (METHOD_ANOVA, METHOD_MI)

K_GRID: tuple[int, ...] = (5, 10, 20, 30, 40, 60)


@dataclass(frozen=True)
class SelectionResult:
    method: str
    k: int
    selected_indices: np.ndarray  # thứ tự schema
    selected_names: tuple[str, ...]
    scores: np.ndarray  # điểm từng cột, cột hằng = -inf
    n_constant: int
    constant_names: tuple[str, ...]


def _scores(method: str, X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    with warnings.catch_warnings():
        # f_classif cảnh báo khi có cột hằng; ta xử lý tường minh bên dưới.
        warnings.simplefilter("ignore")
        if method == METHOD_ANOVA:
            values, _ = f_classif(X, y)
        elif method == METHOD_MI:
            # Tham số MI ghi rõ để không phụ thuộc default thay đổi theo phiên bản.
            values = mutual_info_classif(
                X, y, n_neighbors=3, discrete_features=False, random_state=seed
            )
        else:
            raise ValueError(f"method không hỗ trợ: {method}")
    values = np.asarray(values, dtype=np.float64).copy()
    values[np.isnan(values)] = -np.inf
    return values


def fit_selector(
    method: str,
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    *,
    seed: int = 42,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> SelectionResult:
    """Xếp hạng cột trên ``(X, y)`` của train và trả top-k theo thứ tự schema."""
    if method not in SELECTOR_METHODS:
        raise ValueError(f"method không hỗ trợ: {method}")

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if X.ndim != 2 or X.shape[1] != len(feature_names):
        raise ValueError("số cột X không khớp schema")
    if X.shape[0] != y.shape[0]:
        raise ValueError("X và y không cùng số mẫu")
    if not isinstance(k, int) or not 1 <= k <= X.shape[1]:
        raise ValueError(f"k phải là số nguyên trong [1, {X.shape[1]}]")
    if np.unique(y).size < 2:
        raise ValueError("cần đủ hai lớp để xếp hạng đặc trưng")

    scores = _scores(method, X, y, seed)

    constant = np.ptp(X, axis=0) == 0
    n_constant = int(constant.sum())
    if n_constant == X.shape[1]:
        raise ValueError("mọi cột đều hằng trong train; không thể chọn đặc trưng")
    if k > X.shape[1] - n_constant:
        raise ValueError(
            f"k={k} vượt số cột không hằng ({X.shape[1] - n_constant}); cột hằng không được chọn"
        )
    scores[constant] = -np.inf

    ranking = np.argsort(-scores, kind="stable")  # hòa điểm -> giữ thứ tự schema
    selected = np.sort(ranking[:k])

    return SelectionResult(
        method=method,
        k=k,
        selected_indices=selected,
        selected_names=tuple(feature_names[i] for i in selected),
        scores=scores,
        n_constant=n_constant,
        constant_names=tuple(feature_names[i] for i in np.flatnonzero(constant)),
    )
