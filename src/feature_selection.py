"""Leakage-free feature selection utilities (Filter, Embedded, and fast exact SFS Wrapper)."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED


def _fast_mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    tn = float(np.sum((y_true == 0) & (y_pred == 0)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denom if denom > 0 else 0.0


def fast_sfs_knn_mcc(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_k: int = 50,
    knn_k: int = 1,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> tuple[list[int], list[dict[str, float | int]]]:
    """Exact incremental Euclidean-KNN Sequential Forward Selection maximizing inner CV MCC."""
    sc = StandardScaler()
    Xs = sc.fit_transform(X_train)
    _, d = Xs.shape
    steps = min(max_k, d)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(Xs, y_train))

    fold_feat_d2 = []
    for tr_i, va_i in folds:
        X_f_tr = Xs[tr_i]
        X_f_va = Xs[va_i]
        d2 = (X_f_va[:, None, :] - X_f_tr[None, :, :]) ** 2
        fold_feat_d2.append((d2.transpose(2, 0, 1), y_train[tr_i], y_train[va_i]))

    cur_d2 = [np.zeros((len(va_i), len(tr_i)), dtype=np.float64) for tr_i, va_i in folds]
    selected: list[int] = []
    remaining = list(range(d))
    best_overall_mcc = -2.0
    best_subset: list[int] = []
    curve: list[dict[str, float | int]] = []

    for step in range(1, steps + 1):
        best_f = remaining[0]
        best_step_mcc = -2.0
        for f in remaining:
            tot = 0.0
            for idx_fold, (fd2, y_f_tr, y_f_va) in enumerate(fold_feat_d2):
                cand_d2 = cur_d2[idx_fold] + fd2[f]
                if knn_k == 1:
                    nn_idx = np.argmin(cand_d2, axis=1)
                    pred = y_f_tr[nn_idx]
                else:
                    nn_idx = np.argpartition(cand_d2, knn_k, axis=1)[:, :knn_k]
                    pred = (y_f_tr[nn_idx].sum(axis=1) * 2 >= knn_k).astype(int)
                tot += _fast_mcc(y_f_va, pred)
            mean_mcc = tot / n_splits
            if mean_mcc > best_step_mcc:
                best_step_mcc = mean_mcc
                best_f = f

        selected.append(int(best_f))
        remaining.remove(best_f)
        for idx_fold, (fd2, _, _) in enumerate(fold_feat_d2):
            cur_d2[idx_fold] = cur_d2[idx_fold] + fd2[best_f]

        curve.append({
            "k": step,
            "added_feature_idx": int(best_f),
            "inner_mcc": float(best_step_mcc),
            "objective_1_minus_mcc": float(1.0 - best_step_mcc),
        })
        if best_step_mcc > best_overall_mcc:
            best_overall_mcc = best_step_mcc
            best_subset = list(selected)

    return best_subset, curve


def select_features_fold(
    method: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int = 42,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Fit feature selector strictly on training fold and return selected column indices."""
    d = X_train.shape[1]
    k_eff = min(k, d)

    if method == "full_79":
        return np.arange(d, dtype=int)
    if method == "anova_top_k":
        sel = SelectKBest(f_classif, k=k_eff).fit(X_train, y_train)
        return sel.get_support(indices=True)
    if method == "mi_top_k":
        sel = SelectKBest(
            lambda X, y: mutual_info_classif(X, y, random_state=seed), k=k_eff
        ).fit(X_train, y_train)
        return sel.get_support(indices=True)
    if method == "et_embedded_mean":
        et = ExtraTreesClassifier(
            n_estimators=250, class_weight="balanced", random_state=seed, n_jobs=1
        ).fit(X_train, y_train)
        imp = et.feature_importances_
        idx = np.where(imp >= imp.mean())[0]
        return idx if len(idx) >= 3 else np.argsort(imp)[-k_eff:]
    if method == "rf_embedded_mean":
        rf = RandomForestClassifier(
            n_estimators=250, class_weight="balanced", random_state=seed, n_jobs=1
        ).fit(X_train, y_train)
        imp = rf.feature_importances_
        idx = np.where(imp >= imp.mean())[0]
        return idx if len(idx) >= 3 else np.argsort(imp)[-k_eff:]
    if method == "l1_logreg":
        sc = StandardScaler().fit(X_train)
        lr = LogisticRegression(
            l1_ratio=1.0, solver="liblinear", C=0.5, class_weight="balanced", random_state=seed, max_iter=1000
        )
        sel = SelectFromModel(lr).fit(sc.transform(X_train), y_train)
        idx = sel.get_support(indices=True)
        return idx if len(idx) >= 3 else np.arange(d, dtype=int)
    if method == "sfs_knn1":
        best_idx, _ = fast_sfs_knn_mcc(X_train, y_train, max_k=min(55, d), knn_k=1, seed=seed)
        return np.array(best_idx, dtype=int)

    raise ValueError(f"Unknown feature selection method: {method}")
