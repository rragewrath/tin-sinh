"""Exp 3: Leakage-free feature selection comparison & top-k performance curve on dataset_1003."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, METRICS_DIR, RANDOM_SEED  # noqa: E402
from src.data_loader import load_clean_dataset, load_splits  # noqa: E402
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics  # noqa: E402
from src.feature_selection import fast_sfs_knn_mcc, select_features_fold  # noqa: E402
from src.models import build_models, get_positive_scores  # noqa: E402


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_dataset()
    folds = load_splits()["stratified_5fold"]
    X = df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    y = df["allergen_label"].to_numpy(dtype=int)

    fs_methods = [
        "full_79",
        "anova_top_k",
        "mi_top_k",
        "et_embedded_mean",
        "rf_embedded_mean",
        "l1_logreg",
        "sfs_knn1",
    ]
    model_names = ["Extra Trees", "SVM-RBF", "Random Forest", "KNN (k=1)"]
    all_models = build_models(seed=RANDOM_SEED)

    # 1. Leakage-free comparison across 7 FS methods (selected strictly on train fold)
    fs_results = {}
    print(f"=== EXP 3A: LEAKAGE-FREE FEATURE SELECTION ON DATASET_{len(df)} ===", flush=True)
    for fs_m in fs_methods:
        selected_per_fold = []
        sfs_curve_fold0 = None
        for f_idx, f in enumerate(folds):
            tr = f["train"]
            if fs_m == "sfs_knn1" and f_idx == 0:
                best_idx, curve = fast_sfs_knn_mcc(X[tr], y[tr], max_k=50, knn_k=1, seed=RANDOM_SEED)
                selected_per_fold.append(np.array(best_idx, dtype=int))
                sfs_curve_fold0 = [
                    {**pt, "feature_name": FEATURE_COLUMNS[int(pt["added_feature_idx"])]}
                    for pt in curve
                ]
            else:
                selected_per_fold.append(select_features_fold(fs_m, X[tr], y[tr], k=42, seed=RANDOM_SEED))

        avg_k = float(np.mean([len(s) for s in selected_per_fold]))
        fs_results[fs_m] = {
            "avg_k": avg_k,
            "k_per_fold": [int(len(s)) for s in selected_per_fold],
            "models": {},
        }
        if sfs_curve_fold0 is not None:
            fs_results[fs_m]["sfs_curve_fold0"] = sfs_curve_fold0

        print(f"\nFS: {fs_m} (avg k = {avg_k:.1f})", flush=True)
        for m_name in model_names:
            fold_metrics = []
            for f_idx, f in enumerate(folds):
                tr, te = f["train"], f["test"]
                cols = selected_per_fold[f_idx]
                mdl = clone(all_models[m_name])
                mdl.fit(X[tr][:, cols], y[tr])
                pred = mdl.predict(X[te][:, cols])
                score = get_positive_scores(mdl, X[te][:, cols])
                fold_metrics.append(compute_binary_metrics(y[te], pred, score))
            summary = aggregate_fold_metrics(fold_metrics)
            fs_results[fs_m]["models"][m_name] = {"summary": summary, "folds": fold_metrics}
            print(
                f"  {m_name:15s}: MCC={summary['MCC']['mean']:.3f}±{summary['MCC']['std']:.3f}, "
                f"AUC={summary['ROC_AUC']['mean']:.3f}, NER={summary['NER']['mean']:.3f}",
                flush=True,
            )

    # 2. Leakage-free Top-k curve for Extra Trees & SVM-RBF ranked by ET importance on train fold
    k_grid = [5, 10, 15, 20, 25, 30, 35, 42, 50, 60, 79]
    rankings_per_fold = []
    for f in folds:
        tr = f["train"]
        et_rank = ExtraTreesClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1
        ).fit(X[tr], y[tr])
        rankings_per_fold.append(np.argsort(et_rank.feature_importances_)[::-1])

    topk_curve = []
    print("\n=== EXP 3B: TOP-K CURVE (LEAKAGE-FREE ET IMPORTANCE RANKING) ===", flush=True)
    for k in k_grid:
        row = {"k": k}
        for m_name in ("Extra Trees", "SVM-RBF", "Random Forest"):
            fms = []
            for f_idx, f in enumerate(folds):
                tr, te = f["train"], f["test"]
                cols = rankings_per_fold[f_idx][:k]
                mdl = clone(all_models[m_name])
                mdl.fit(X[tr][:, cols], y[tr])
                pred = mdl.predict(X[te][:, cols])
                score = get_positive_scores(mdl, X[te][:, cols])
                fms.append(compute_binary_metrics(y[te], pred, score))
            s = aggregate_fold_metrics(fms)
            row[m_name] = {
                "MCC_mean": s["MCC"]["mean"],
                "MCC_std": s["MCC"]["std"],
                "AUC_mean": s["ROC_AUC"]["mean"],
                "AUC_std": s["ROC_AUC"]["std"],
            }
        topk_curve.append(row)
        print(
            f"  k={k:2d} | ET MCC={row['Extra Trees']['MCC_mean']:.3f} (AUC={row['Extra Trees']['AUC_mean']:.3f}) | "
            f"SVM MCC={row['SVM-RBF']['MCC_mean']:.3f} | RF MCC={row['Random Forest']['MCC_mean']:.3f}",
            flush=True,
        )

    out = {"fs_comparison": fs_results, "topk_curve": topk_curve}
    with (METRICS_DIR / "exp3_feature_selection.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nSaved exp3_feature_selection.json successfully.")


if __name__ == "__main__":
    main()
