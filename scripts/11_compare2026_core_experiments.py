"""Run Core Experiments (Exp 2 Ablation, Exp 3 Leakage-Free FS, Exp 4 Repeated 5x5 CV + Wilcoxon)
on the 100% FASTA-native balanced dataset (1,398 plant proteins: HESI COMPARE 2026 + Swiss-Prot Reviewed).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS, FEATURE_GROUPS, RANDOM_SEED
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics, paired_wilcoxon_test
from src.feature_selection import select_features_fold
from src.models import build_models, get_positive_scores

PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "metrics_v2"
OUT.mkdir(parents=True, exist_ok=True)


def run_exp2_ablation(df: pd.DataFrame, splits: dict) -> dict:
    print("=== EXP 2: FEATURE GROUP ABLATION (1,398 FASTA, 5-Fold Stratified CV) ===")
    y = df["allergen_label"].to_numpy()
    folds = splits["stratified_5fold"]
    model_names = ["Extra Trees", "CatBoost", "LightGBM", "SVM-RBF", "Random Forest"]
    results = {}
    for gname, gcols in FEATURE_GROUPS.items():
        X = df[list(gcols)].to_numpy()
        g_res = {"n_features": len(gcols), "models": {}}
        for mname in model_names:
            fold_metrics = []
            for f in folds:
                m = build_models(RANDOM_SEED)[mname]
                tr, te = f["train"], f["test"]
                m.fit(X[tr], y[tr])
                sc = get_positive_scores(m, X[te])
                yp = (sc >= 0.5).astype(int) if hasattr(m, "predict_proba") else m.predict(X[te])
                fold_metrics.append(compute_binary_metrics(y[te], yp, sc))
            summ = aggregate_fold_metrics(fold_metrics)
            g_res["models"][mname] = {"summary": summ, "folds": fold_metrics}
        et_s = g_res["models"]["Extra Trees"]["summary"]
        print(f"  {gname:16s} ({len(gcols):2d}F) -> ET MCC={et_s['MCC']['mean']:.3f}±{et_s['MCC']['std']:.3f} | AUC={et_s['ROC_AUC']['mean']:.3f}")
        results[gname] = g_res
    (OUT / "exp2_ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_exp3_fs(df: pd.DataFrame, splits: dict) -> dict:
    print("\n=== EXP 3: LEAKAGE-FREE FEATURE SELECTION (1,398 FASTA, 5-Fold CV) ===")
    X = df[list(FEATURE_COLUMNS)].to_numpy()
    y = df["allergen_label"].to_numpy()
    folds = splits["stratified_5fold"]
    methods = [
        ("full_79", 79),
        ("anova_top_k", 42),
        ("mi_top_k", 42),
        ("l1_logreg", 42),
        ("rf_embedded_mean", 42),
        ("et_embedded_mean", 42),
        ("sfs_knn1", 25),
    ]
    eval_models = ["Extra Trees", "SVM-RBF", "Random Forest", "KNN (k=1)"]
    fs_comp = {}
    for mkey, k_val in methods:
        k_per_fold = []
        per_model = {mn: [] for mn in eval_models}
        for f in folds:
            tr, te = f["train"], f["test"]
            if mkey == "full_79":
                idx = list(range(X.shape[1]))
            else:
                idx = select_features_fold(mkey, X[tr], y[tr], k=k_val, seed=RANDOM_SEED)
            k_per_fold.append(len(idx))
            for mn in eval_models:
                clf = build_models(RANDOM_SEED)[mn]
                clf.fit(X[tr][:, idx], y[tr])
                sc = get_positive_scores(clf, X[te][:, idx])
                yp = (sc >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(X[te][:, idx])
                per_model[mn].append(compute_binary_metrics(y[te], yp, sc))
        fs_comp[mkey] = {
            "avg_k": float(np.mean(k_per_fold)),
            "k_per_fold": k_per_fold,
            "models": {mn: {"summary": aggregate_fold_metrics(fm), "folds": fm} for mn, fm in per_model.items()},
        }
        et_m = fs_comp[mkey]["models"]["Extra Trees"]["summary"]["MCC"]["mean"]
        svm_m = fs_comp[mkey]["models"]["SVM-RBF"]["summary"]["MCC"]["mean"]
        print(f"  {mkey:16s} (avg_k={np.mean(k_per_fold):4.1f}) -> ET MCC={et_m:.3f} | SVM MCC={svm_m:.3f}")

    # Top-k curve (ANOVA inside fold)
    k_grid = [5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 79]
    topk_curve = {}
    for k in k_grid:
        per_m = {mn: [] for mn in ["Extra Trees", "SVM-RBF", "Random Forest"]}
        for f in folds:
            tr, te = f["train"], f["test"]
            idx = list(range(79)) if k == 79 else select_features_fold("anova_top_k", X[tr], y[tr], k=k, seed=RANDOM_SEED)
            for mn in per_m:
                clf = build_models(RANDOM_SEED)[mn]
                clf.fit(X[tr][:, idx], y[tr])
                sc = get_positive_scores(clf, X[te][:, idx])
                yp = (sc >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(X[te][:, idx])
                per_m[mn].append(compute_binary_metrics(y[te], yp, sc))
        topk_curve[str(k)] = {mn: aggregate_fold_metrics(fm) for mn, fm in per_m.items()}

    out_obj = {"fs_comparison": fs_comp, "topk_curve": topk_curve}
    (OUT / "exp3_feature_selection.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    return out_obj


def run_exp4_benchmark(df: pd.DataFrame, splits: dict) -> dict:
    print("\n=== EXP 4: 10-MODEL BENCHMARK (1,398 FASTA, Repeated 5x5 CV — 25 folds) ===")
    X = df[list(FEATURE_COLUMNS)].to_numpy()
    y = df["allergen_label"].to_numpy()
    folds = splits["repeated_stratified_5x5"]
    model_names = list(build_models(RANDOM_SEED).keys())

    res = {"n_samples": int(len(df)), "n_folds": len(folds), "models": {}, "wilcoxon_vs_extra_trees": {}}
    oof_save: dict[str, np.ndarray] = {"y_true_repeat0": y}

    for mname in model_names:
        t0 = time.perf_counter()
        fold_metrics = []
        oof_pred = np.zeros(len(y), dtype=int)
        oof_score = np.zeros(len(y), dtype=float)
        for fi, f in enumerate(folds):
            tr, te = f["train"], f["test"]
            clf = build_models(RANDOM_SEED)[mname]
            clf.fit(X[tr], y[tr])
            sc = get_positive_scores(clf, X[te])
            yp = (sc >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(X[te])
            fold_metrics.append(compute_binary_metrics(y[te], yp, sc))
            if fi < 5:
                oof_pred[te] = yp
                oof_score[te] = sc
        dt = round(time.perf_counter() - t0, 2)
        summ = aggregate_fold_metrics(fold_metrics)
        res["models"][mname] = {"runtime_sec": dt, "summary": summ, "folds": fold_metrics}
        slug = mname.lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "").replace("=", "")
        oof_save[f"pred_{slug}"] = oof_pred
        oof_save[f"score_{slug}"] = oof_score
        print(
            f"  {mname:20s} | MCC={summ['MCC']['mean']:.3f}±{summ['MCC']['std']:.3f} "
            f"| AUC={summ['ROC_AUC']['mean']:.3f}±{summ['ROC_AUC']['std']:.3f} "
            f"| PR={summ['PR_AUC']['mean']:.3f} | NER={summ['NER']['mean']:.3f} | {dt:5.1f}s"
        )

    et_mcc = [f["MCC"] for f in res["models"]["Extra Trees"]["folds"]]
    et_auc = [f["ROC_AUC"] for f in res["models"]["Extra Trees"]["folds"]]
    print("\n  Wilcoxon signed-rank vs Extra Trees (25 folds):")
    for mname in model_names:
        if mname == "Extra Trees":
            continue
        m_mcc = [f["MCC"] for f in res["models"][mname]["folds"]]
        m_auc = [f["ROC_AUC"] for f in res["models"][mname]["folds"]]
        w_mcc = paired_wilcoxon_test(et_mcc, m_mcc)
        w_auc = paired_wilcoxon_test(et_auc, m_auc)
        res["wilcoxon_vs_extra_trees"][mname] = {"MCC": w_mcc, "ROC_AUC": w_auc}
        print(f"    vs {mname:20s}: p_MCC={w_mcc['p_value']:.3e} | p_AUC={w_auc['p_value']:.3e}")

    (OUT / "exp4_model_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "exp4_oof_curves.npz", **oof_save)
    return res


def main() -> None:
    df = pd.read_csv(PROC / "dataset_compare2026_fasta.csv")
    splits = json.loads((PROC / "splits_compare2026.json").read_text(encoding="utf-8"))
    if "--only-exp4" not in sys.argv:
        run_exp2_ablation(df, splits)
        run_exp3_fs(df, splits)
    run_exp4_benchmark(df, splits)
    print("\nCore experiments (Exp 2, Exp 3, Exp 4) on 1,398 COMPARE-2026 FASTA completed!")


if __name__ == "__main__":
    main()
