"""Exp 3C: Multi-Model Feature Selection Fairness Check (100% leakage-free, fit in fold)
Tests whether CatBoost, LightGBM, SVM-RBF, or Random Forest benefit from pruning features
(2/3 Comp+TGR 69F, Model-native Top-55F, Model-native Top-40F, L1-LogReg, MI-45)
and whether ANY pruned competitor beats Extra Trees (Full 79F) on Stratified 5F & CD-HIT 40%.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS, FEATURE_GROUPS, RANDOM_SEED
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics
from src.models import build_models, get_positive_scores

PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "metrics_v2" / "exp3c_multimodel_fs_fairness.json"


def select_for_model(mname: str, strategy: str, X_tr: np.ndarray, y_tr: np.ndarray, cols: list[str]) -> list[int]:
    if strategy == "Full 79F":
        return list(range(X_tr.shape[1]))
    if strategy == "Comp+TGR 69F":
        keep = set(FEATURE_GROUPS["composition"]) | set(FEATURE_GROUPS["evolution_tgr"])
        return [i for i, c in enumerate(cols) if c in keep]
    if strategy == "MI-45":
        mi = mutual_info_classif(X_tr, y_tr, random_state=RANDOM_SEED)
        return np.argsort(-mi)[:45].tolist()
    if strategy == "L1-LogReg":
        sc = StandardScaler().fit(X_tr)
        lr = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.5, class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000)
        sel = SelectFromModel(lr).fit(sc.transform(X_tr), y_tr)
        idx = sel.get_support(indices=True).tolist()
        return idx if len(idx) >= 5 else list(range(X_tr.shape[1]))
    if strategy in ("Native Top-55F", "Native Top-40F"):
        k = 55 if "55" in strategy else 40
        if mname == "SVM-RBF":
            # ANOVA F-score + L1 combined proxy; use ANOVA F-score (standard SVM filter)
            sel = SelectKBest(f_classif, k=k).fit(X_tr, y_tr)
            return sel.get_support(indices=True).tolist()
        # Use each tree model's OWN feature importance strictly inside train fold!
        ranker = build_models(RANDOM_SEED, fast_mode=True)[mname]
        ranker.fit(X_tr, y_tr)
        imp = np.asarray(ranker.feature_importances_, dtype=float)
        return np.argsort(-imp)[:k].tolist()
    raise ValueError(strategy)


def main() -> None:
    t0 = time.perf_counter()
    df = pd.read_csv(PROC / "dataset_compare2026_fasta.csv")
    splits = json.loads((PROC / "splits_compare2026.json").read_text(encoding="utf-8"))
    cols = list(FEATURE_COLUMNS)
    X = df[cols].to_numpy(dtype=float)
    y = df["allergen_label"].to_numpy(dtype=int)

    models = ["Extra Trees", "SVM-RBF", "CatBoost", "LightGBM", "Random Forest"]
    strategies = ["Full 79F", "Comp+TGR 69F", "Native Top-55F", "Native Top-40F", "MI-45", "L1-LogReg"]
    regimes = [("stratified_5fold", splits["stratified_5fold"]), ("homology40_5fold", splits["homology40_5fold"])]

    out: dict = {m: {} for m in models}

    for rname, folds in regimes:
        print(f"\n=== {rname.upper()} (MULTI-MODEL FEATURE SELECTION FAIRNESS) ===", flush=True)
        print(f"{'Model':15s} | {'Full 79F':14s} | {'Comp+TGR 69':14s} | {'Native 55F':14s} | {'Native 40F':14s} | {'MI-45':14s} | {'L1-LogReg':14s}", flush=True)
        print("-" * 114, flush=True)
        for mname in models:
            row_cells = []
            for strat in strategies:
                fm = []
                for f in folds:
                    tr, te = f["train"], f["test"]
                    sel = select_for_model(mname, strat, X[tr], y[tr], cols)
                    clf = build_models(RANDOM_SEED)[mname]
                    clf.fit(X[tr][:, sel], y[tr])
                    sc = get_positive_scores(clf, X[te][:, sel])
                    yp = (sc >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(X[te][:, sel])
                    fm.append(compute_binary_metrics(y[te], yp, sc))
                summ = aggregate_fold_metrics(fm)
                out[mname].setdefault(rname, {})[strat] = summ
                row_cells.append(f"{summ['MCC']['mean']:.3f}/{summ['ROC_AUC']['mean']:.3f}")
            print(f"{mname:15s} | " + " | ".join(f"{c:14s}" for c in row_cells), flush=True)

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter()-t0:.1f}s -> saved {OUT}")


if __name__ == "__main__":
    main()
