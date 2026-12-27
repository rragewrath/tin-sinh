"""Exp 4B: Equal-Budget Nested CV (n_iter=20 trials per model inside Inner 3-Fold CV)
for strictly fair hyperparameter tuning across the top 6 competitive models:
  Extra Trees, CatBoost, LightGBM, SVM-RBF, Random Forest, KNN
Evaluated on all 3 regimes:
  1. Stratified 5-Fold CV (1,003)
  2. Species-Group 5-Fold CV (55 plant species, zero species overlap)
  3. External Multi-Source Validation (Paper 628 -> UniProt+AllerTOP 375)
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, METRICS_DIR, RANDOM_SEED  # noqa: E402
from src.data_loader import load_clean_dataset, load_splits  # noqa: E402
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics  # noqa: E402
from src.models import get_positive_scores  # noqa: E402

N_ITER = 20
INNER_SPLITS = 3


def get_fair_tuning_specs(seed: int = RANDOM_SEED) -> dict[str, dict[str, Any]]:
    """Return equal-budget (n_iter=20) estimator + search space + refit builder for 6 models."""
    return {
        "Extra Trees": {
            "estimator": ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=1),
            "space": {
                "max_features": ["sqrt", "log2", 0.2, 0.35, 0.5, 0.7],
                "min_samples_leaf": [1, 2, 3, 5],
                "min_samples_split": [2, 4, 8],
                "max_depth": [None, 12, 20, 30],
                "class_weight": [None, "balanced", "balanced_subsample"],
            },
            "refit": lambda p: ExtraTreesClassifier(n_estimators=400, random_state=seed, n_jobs=1, **p),
        },
        "CatBoost": {
            "estimator": CatBoostClassifier(
                iterations=100, border_count=64, random_seed=seed, verbose=0, thread_count=-1
            ),
            "space": {
                "depth": [4, 5, 6, 7],
                "learning_rate": [0.02, 0.04, 0.06, 0.1, 0.15],
                "l2_leaf_reg": [1.0, 3.0, 5.0, 10.0, 20.0],
                "rsm": [0.4, 0.6, 0.8, 1.0],
                "auto_class_weights": [None, "Balanced"],
            },
            "refit": lambda p: CatBoostClassifier(
                iterations=350, border_count=254, random_seed=seed, verbose=0, thread_count=-1, **p
            ),
        },
        "LightGBM": {
            "estimator": LGBMClassifier(n_estimators=100, random_state=seed, n_jobs=1, verbose=-1),
            "space": {
                "num_leaves": [7, 15, 23, 31, 45],
                "max_depth": [-1, 4, 6, 8, 12],
                "learning_rate": [0.02, 0.04, 0.06, 0.1],
                "min_child_samples": [5, 10, 15, 25, 40],
                "colsample_bytree": [0.4, 0.6, 0.8, 1.0],
                "subsample": [0.7, 0.85, 1.0],
                "subsample_freq": [1],
                "reg_lambda": [0.0, 0.5, 2.0, 10.0],
                "class_weight": [None, "balanced"],
            },
            "refit": lambda p: LGBMClassifier(n_estimators=350, random_state=seed, n_jobs=1, verbose=-1, **p),
        },
        "SVM-RBF": {
            "estimator": Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf"))]),
            "space": {
                "clf__C": loguniform(0.1, 100.0),
                "clf__gamma": loguniform(1e-4, 0.5),
                "clf__class_weight": [None, "balanced"],
            },
            "refit": None,
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
            "space": {
                "max_features": ["sqrt", "log2", 0.2, 0.35, 0.5, 0.7],
                "min_samples_leaf": [1, 2, 3, 5],
                "min_samples_split": [2, 4, 8],
                "max_depth": [None, 12, 20, 30],
                "class_weight": [None, "balanced", "balanced_subsample"],
            },
            "refit": lambda p: RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=1, **p),
        },
        "KNN": {
            "estimator": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
            "space": {
                "clf__n_neighbors": [1, 2, 3, 5, 7, 9, 11, 15, 19],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan", "cosine"],
            },
            "refit": None,
        },
    }


def _tune_and_eval_fold(spec: dict[str, Any], X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, fold_seed: int):
    inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=fold_seed)
    search = RandomizedSearchCV(
        estimator=clone(spec["estimator"]),
        param_distributions=spec["space"],
        n_iter=N_ITER,
        scoring="matthews_corrcoef",
        cv=inner_cv,
        random_state=fold_seed,
        n_jobs=1,
        refit=spec["refit"] is None,
    )
    search.fit(X_tr, y_tr)
    best_params = {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v) for k, v in search.best_params_.items()}

    if spec["refit"] is not None:
        final_mdl = spec["refit"](search.best_params_)
        final_mdl.fit(X_tr, y_tr)
    else:
        final_mdl = search.best_estimator_

    pred = final_mdl.predict(X_te)
    score = get_positive_scores(final_mdl, X_te)
    metrics = compute_binary_metrics(y_te, pred, score)
    return metrics, best_params


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--out", default=str(METRICS_DIR / "exp4b_nested_fair_tuning.json"))
    args = parser.parse_args()

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_dataset()
    splits = load_splits()
    X = df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    y = df["allergen_label"].to_numpy(dtype=int)

    specs = get_fair_tuning_specs(seed=RANDOM_SEED)
    if args.models:
        specs = {k: specs[k] for k in args.models}
    regimes = [
        ("stratified_5fold", splits["stratified_5fold"]),
        ("species_group_5fold", splits["species_group_5fold"]),
        ("external_paper_to_external", [splits["external_paper_to_external"]]),
    ]

    print(f"=== EXP 4B: EQUAL-BUDGET NESTED CV (n_iter={N_ITER}, inner {INNER_SPLITS}-fold MCC) ===", flush=True)
    print(f"{'Model':15s} | {'Time':5s} | {'5F MCC':6s} {'5F AUC':6s} | {'Grp MCC':7s} {'Grp AUC':7s} | {'Ext MCC':7s} {'Ext AUC':7s} {'Ext PR':6s}", flush=True)
    print("-" * 87, flush=True)

    out: dict[str, Any] = {"n_iter": N_ITER, "inner_splits": INNER_SPLITS, "models": {}}
    for name, spec in specs.items():
        t0 = time.perf_counter()
        model_res: dict[str, Any] = {}
        for r_name, folds in regimes:
            fms, params_list = [], []
            for f_idx, f in enumerate(folds):
                tr, te = f["train"], f["test"]
                m, bp = _tune_and_eval_fold(spec, X[tr], y[tr], X[te], y[te], fold_seed=RANDOM_SEED + f_idx)
                fms.append(m)
                params_list.append(bp)
            model_res[r_name] = {
                "summary": aggregate_fold_metrics(fms),
                "folds": fms,
                "best_params_per_fold": params_list,
            }
        dt = time.perf_counter() - t0
        model_res["runtime_sec"] = round(dt, 2)
        out["models"][name] = model_res

        s5 = model_res["stratified_5fold"]["summary"]
        sg = model_res["species_group_5fold"]["summary"]
        se = model_res["external_paper_to_external"]["summary"]
        print(
            f"{name:15s} | {dt:4.1f}s | {s5['MCC']['mean']:6.3f} {s5['ROC_AUC']['mean']:6.3f} | "
            f"{sg['MCC']['mean']:7.3f} {sg['ROC_AUC']['mean']:7.3f} | "
            f"{se['MCC']['mean']:7.3f} {se['ROC_AUC']['mean']:7.3f} {se['PR_AUC']['mean']:6.3f}",
            flush=True,
        )

    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {out_path} successfully.", flush=True)


if __name__ == "__main__":
    main()
