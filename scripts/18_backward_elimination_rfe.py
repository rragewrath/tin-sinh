"""Exp 3B: Leakage-Free Backward Elimination (RFE & RFECV) starting from all 79 features
on Extra Trees, evaluated strictly inside each train fold across all 3 clean axes:
  1. Stratified 5-Fold CV (1,398)
  2. Species-Group 5-Fold CV (193 plant species)
  3. Homology-40% CD-HIT 5-Fold CV (496 clusters)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS, RANDOM_SEED
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics
from src.models import build_models, get_positive_scores

PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "metrics_v2" / "exp3b_backward_rfe.json"


def rfe_elimination_order(X_tr: np.ndarray, y_tr: np.ndarray, step: int = 2) -> list[list[int]]:
    """Compute nested backward-eliminated feature subsets strictly on X_tr, y_tr."""
    active = list(range(X_tr.shape[1]))
    snapshots: dict[int, list[int]] = {len(active): list(active)}
    while len(active) > 35:
        et = ExtraTreesClassifier(
            n_estimators=150, max_features="sqrt", class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1
        )
        et.fit(X_tr[:, active], y_tr)
        imp = et.feature_importances_
        n_drop = min(step, len(active) - 35)
        drop_local = np.argsort(imp)[:n_drop]
        drop_set = set(drop_local.tolist())
        active = [col for i, col in enumerate(active) if i not in drop_set]
        snapshots[len(active)] = list(active)
    return snapshots


def main() -> None:
    t0 = time.perf_counter()
    df = pd.read_csv(PROC / "dataset_compare2026_fasta.csv")
    splits = json.loads((PROC / "splits_compare2026.json").read_text(encoding="utf-8"))
    cols = list(FEATURE_COLUMNS)
    X = df[cols].to_numpy(dtype=float)
    y = df["allergen_label"].to_numpy(dtype=int)

    regimes = [
        ("stratified_5fold", splits["stratified_5fold"]),
        ("species_group_5fold", splits["species_group_5fold"]),
        ("homology40_5fold", splits["homology40_5fold"]),
    ]

    k_targets = [79, 77, 75, 73, 71, 69, 65, 61, 55, 49, 41, 35]
    out: dict = {"k_targets": k_targets, "rfe_curve": {}, "auto_rfecv_inner_mcc": {}}

    # Precompute leakage-free RFE elimination snapshots per regime & fold
    for rname, folds in regimes:
        fold_snaps = []
        dropped_first_counts: dict[str, int] = {}
        for f in folds:
            tr = f["train"]
            snaps = rfe_elimination_order(X[tr], y[tr], step=2)
            fold_snaps.append(snaps)
            # Track which features are eliminated first (79 -> 71)
            dropped8 = set(range(79)) - set(snaps[71])
            for idx in dropped8:
                dropped_first_counts[cols[idx]] = dropped_first_counts.get(cols[idx], 0) + 1

        out["rfe_curve"][rname] = {"most_often_dropped_first": sorted(dropped_first_counts.items(), key=lambda x: -x[1])[:12], "by_k": {}}
        for k in k_targets:
            fm = []
            for f, snaps in zip(folds, fold_snaps):
                tr, te = f["train"], f["test"]
                sel = snaps[k]
                clf = build_models(RANDOM_SEED)["Extra Trees"]
                clf.fit(X[tr][:, sel], y[tr])
                sc = get_positive_scores(clf, X[te][:, sel])
                yp = (sc >= 0.5).astype(int)
                fm.append(compute_binary_metrics(y[te], yp, sc))
            out["rfe_curve"][rname]["by_k"][str(k)] = aggregate_fold_metrics(fm)

        # True leakage-free RFECV: pick optimal k from [79, 75, 71, 65, 55, 45] using inner 3-fold MCC
        inner_k_grid = [79, 75, 71, 65, 55, 45]
        rfecv_fm = []
        chosen_ks = []
        for f, snaps in zip(folds, fold_snaps):
            tr, te = f["train"], f["test"]
            inner_cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED).split(X[tr], y[tr]))
            best_k, best_mcc = 79, -2.0
            for k in inner_k_grid:
                sel = snaps[k]
                mccs = []
                for itr, iva in inner_cv:
                    c_in = ExtraTreesClassifier(
                        n_estimators=150, max_features="sqrt", class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1
                    )
                    c_in.fit(X[tr][itr][:, sel], y[tr][itr])
                    yp_in = c_in.predict(X[tr][iva][:, sel])
                    mccs.append(compute_binary_metrics(y[tr][iva], yp_in, c_in.predict_proba(X[tr][iva][:, sel])[:, 1])["MCC"])
                mean_m = float(np.mean(mccs))
                if mean_m > best_mcc:
                    best_mcc = mean_m
                    best_k = k
            chosen_ks.append(best_k)
            sel_best = snaps[best_k]
            clf = build_models(RANDOM_SEED)["Extra Trees"]
            clf.fit(X[tr][:, sel_best], y[tr])
            sc = get_positive_scores(clf, X[te][:, sel_best])
            rfecv_fm.append(compute_binary_metrics(y[te], (sc >= 0.5).astype(int), sc))
        out["auto_rfecv_inner_mcc"][rname] = {
            "chosen_k_per_fold": chosen_ks,
            "avg_k": float(np.mean(chosen_ks)),
            "summary": aggregate_fold_metrics(rfecv_fm),
        }

    # Print concise comparison table
    print("=== BACKWARD ELIMINATION (RFE FROM 79F) — EXTRA TREES (1,398 FASTA) ===", flush=True)
    print(f"{'k kept':10s} | {'5F MCC':6s} {'5F AUC':6s} | {'Grp MCC':7s} {'Grp AUC':7s} | {'H40 MCC':7s} {'H40 AUC':7s} {'H40 PR':6s}", flush=True)
    print("-" * 74, flush=True)
    for k in k_targets:
        s5 = out["rfe_curve"]["stratified_5fold"]["by_k"][str(k)]
        sg = out["rfe_curve"]["species_group_5fold"]["by_k"][str(k)]
        sh = out["rfe_curve"]["homology40_5fold"]["by_k"][str(k)]
        print(
            f"{str(k)+'F':10s} | {s5['MCC']['mean']:6.3f} {s5['ROC_AUC']['mean']:6.3f} | "
            f"{sg['MCC']['mean']:7.3f} {sg['ROC_AUC']['mean']:7.3f} | "
            f"{sh['MCC']['mean']:7.3f} {sh['ROC_AUC']['mean']:7.3f} {sh['PR_AUC']['mean']:6.3f}",
            flush=True,
        )

    print("\n=== AUTO-RFECV (INNER 3-FOLD MCC SELECTS k STRICTLY IN TRAIN FOLD) ===", flush=True)
    for rname, _ in regimes:
        ar = out["auto_rfecv_inner_mcc"][rname]
        s = ar["summary"]
        print(
            f"  {rname:20s} | chosen_k={ar['chosen_k_per_fold']} (avg {ar['avg_k']:.1f}F) "
            f"| MCC={s['MCC']['mean']:.3f} | AUC={s['ROC_AUC']['mean']:.3f} | PR={s['PR_AUC']['mean']:.3f}",
            flush=True,
        )

    print("\nMost often pruned first (5F):", out["rfe_curve"]["stratified_5fold"]["most_often_dropped_first"][:8], flush=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter()-t0:.1f}s -> saved {OUT}")


if __name__ == "__main__":
    main()
