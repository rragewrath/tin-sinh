"""Classifier definitions for the main model (Extra Trees) and all baselines."""

from __future__ import annotations

from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import RANDOM_SEED


def build_models(seed: int = RANDOM_SEED, fast_mode: bool = False) -> dict[str, Any]:
    """Return all 10 classifiers (Main: Extra Trees + Modern GBDT + Paper & Classical baselines)."""
    n_trees = 60 if fast_mode else 400
    cb_iters = 50 if fast_mode else 300
    lgb_iters = 60 if fast_mode else 300

    return {
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=n_trees,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=cb_iters,
            depth=6,
            learning_rate=0.05,
            auto_class_weights="Balanced",
            random_seed=seed,
            verbose=0,
            thread_count=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=lgb_iters,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.7,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        ),
        "SVM-RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced")),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=n_trees,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        ),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ]),
        "KNN (k=1)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=1)),
        ]),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1e-3,
                max_iter=150 if fast_mode else 400,
                early_stopping=True,
                random_state=seed,
            )),
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
        ]),
        "Gaussian NB": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GaussianNB()),
        ]),
    }


def get_positive_scores(estimator: Any, X: np.ndarray) -> np.ndarray:
    """Extract continuous positive-class score (predict_proba[:, 1] or decision_function)."""
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=float)
    return np.asarray(estimator.predict(X), dtype=float)
