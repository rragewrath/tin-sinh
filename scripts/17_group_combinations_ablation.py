"""Exp 2B: Complete Group-Combination Ablation (all 7 non-empty subsets: 1/3, 2/3, 3/3)
AND Leakage-Free Per-Group Top-k Feature Selection (rank strictly inside each train fold,
then combine 1/3, 2/3, and 3/3 groups) evaluated across ALL 3 clean axes:
  1. Stratified 5-Fold CV (1,398)
  2. Species-Group 5-Fold CV (193 plant species)
  3. Homology-40% CD-HIT 5-Fold CV (496 clusters)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS, FEATURE_GROUPS, RANDOM_SEED
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics
from src.models import build_models, get_positive_scores

PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "metrics_v2" / "exp2b_group_combinations.json"


def eval_fixed_cols(X_all: np.ndarray, y: np.ndarray, col_idx: list[int], folds: list[dict]) -> dict:
    fm = []
    for f in folds:
        tr, te = f["train"], f["test"]
        clf = build_models(RANDOM_SEED)["Extra Trees"]
        clf.fit(X_all[tr][:, col_idx], y[tr])
        sc = get_positive_scores(clf, X_all[te][:, col_idx])
        yp = (sc >= 0.5).astype(int)
        fm.append(compute_binary_metrics(y[te], yp, sc))
    return aggregate_fold_metrics(fm)


def eval_per_group_topk(
    X_all: np.ndarray,
    y: np.ndarray,
    group_idx_map: dict[str, list[int]],
    group_k_spec: dict[str, int],
    folds: list[dict],
) -> dict:
    """Strictly inside each train fold: rank each group's features via ET importance,
    pick top-k per group, concatenate selected groups, and evaluate Extra Trees on test fold."""
    fm = []
    for f in folds:
        tr, te = f["train"], f["test"]
        # Fit lightweight ranker strictly on train fold
        ranker = ExtraTreesClassifier(
            n_estimators=200, max_features="sqrt", class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1
        )
        ranker.fit(X_all[tr], y[tr])
        imp = ranker.feature_importances_

        chosen: list[int] = []
        for gname, k_take in group_k_spec.items():
            g_idxs = group_idx_map[gname]
            order = sorted(g_idxs, key=lambda idx: -imp[idx])
            chosen.extend(order[:k_take])

        clf = build_models(RANDOM_SEED)["Extra Trees"]
        clf.fit(X_all[tr][:, chosen], y[tr])
        sc = get_positive_scores(clf, X_all[te][:, chosen])
        yp = (sc >= 0.5).astype(int)
        fm.append(compute_binary_metrics(y[te], yp, sc))
    return aggregate_fold_metrics(fm)


def main() -> None:
    df = pd.read_csv(PROC / "dataset_compare2026_fasta.csv")
    splits = json.loads((PROC / "splits_compare2026.json").read_text(encoding="utf-8"))
    cols = list(FEATURE_COLUMNS)
    X = df[cols].to_numpy(dtype=float)
    y = df["allergen_label"].to_numpy(dtype=int)

    g_idx = {
        "Comp": [cols.index(c) for c in FEATURE_GROUPS["composition"]],
        "TGR": [cols.index(c) for c in FEATURE_GROUPS["evolution_tgr"]],
        "AA": [cols.index(c) for c in FEATURE_GROUPS["physicochemical_aaindex"]],
    }

    regimes = [
        ("stratified_5fold", splits["stratified_5fold"]),
        ("species_group_5fold", splits["species_group_5fold"]),
        ("homology40_5fold", splits["homology40_5fold"]),
    ]

    full_subsets = [
        ("1/3: Comp (33F)", g_idx["Comp"]),
        ("1/3: TGR (36F)", g_idx["TGR"]),
        ("1/3: AAindex (10F)", g_idx["AA"]),
        ("2/3: Comp + TGR (69F)", g_idx["Comp"] + g_idx["TGR"]),
        ("2/3: Comp + AAindex (43F)", g_idx["Comp"] + g_idx["AA"]),
        ("2/3: TGR + AAindex (46F)", g_idx["TGR"] + g_idx["AA"]),
        ("3/3: All 3 groups (79F)", list(range(len(cols)))),
    ]

    topk_specs = [
        ("TopK 1/3: Comp-10 (10F)", {"Comp": 10}),
        ("TopK 1/3: TGR-10 (10F)", {"TGR": 10}),
        ("TopK 1/3: AA-5 (5F)", {"AA": 5}),
        ("TopK 2/3: Comp-10 + TGR-10 (20F)", {"Comp": 10, "TGR": 10}),
        ("TopK 2/3: Comp-10 + AA-5 (15F)", {"Comp": 10, "AA": 5}),
        ("TopK 2/3: TGR-10 + AA-5 (15F)", {"TGR": 10, "AA": 5}),
        ("TopK 3/3: Comp-10 + TGR-10 + AA-5 (25F)", {"Comp": 10, "TGR": 10, "AA": 5}),
        ("TopK 2/3: Comp-15 + TGR-15 (30F)", {"Comp": 15, "TGR": 15}),
        ("TopK 3/3: Comp-15 + TGR-15 + AA-5 (35F)", {"Comp": 15, "TGR": 15, "AA": 5}),
        ("TopK 2/3: Comp-20 + TGR-20 (40F)", {"Comp": 20, "TGR": 20}),
        ("TopK 3/3: Comp-20 + TGR-20 + AA-5 (45F)", {"Comp": 20, "TGR": 20, "AA": 5}),
    ]

    out = {"full_group_combinations": {}, "per_group_topk_combinations": {}}

    print("=== PART A: ALL 7 FULL GROUP COMBINATIONS (1/3, 2/3, 3/3) — EXTRA TREES ===", flush=True)
    print(f"{'Subset':32s} | {'5F MCC':6s} {'5F AUC':6s} | {'Grp MCC':7s} {'Grp AUC':7s} | {'H40 MCC':7s} {'H40 AUC':7s} {'H40 PR':6s}", flush=True)
    print("-" * 92, flush=True)
    for label, idxs in full_subsets:
        res = {rname: eval_fixed_cols(X, y, idxs, flds) for rname, flds in regimes}
        out["full_group_combinations"][label] = {"n_features": len(idxs), "regimes": res}
        s5, sg, sh = res["stratified_5fold"], res["species_group_5fold"], res["homology40_5fold"]
        print(
            f"{label:32s} | {s5['MCC']['mean']:6.3f} {s5['ROC_AUC']['mean']:6.3f} | "
            f"{sg['MCC']['mean']:7.3f} {sg['ROC_AUC']['mean']:7.3f} | "
            f"{sh['MCC']['mean']:7.3f} {sh['ROC_AUC']['mean']:7.3f} {sh['PR_AUC']['mean']:6.3f}",
            flush=True,
        )

    print("\n=== PART B: PER-GROUP TOP-K (FIT STRICTLY IN FOLD) — EXTRA TREES ===", flush=True)
    print(f"{'Subset':40s} | {'5F MCC':6s} {'5F AUC':6s} | {'Grp MCC':7s} {'Grp AUC':7s} | {'H40 MCC':7s} {'H40 AUC':7s} {'H40 PR':6s}", flush=True)
    print("-" * 100, flush=True)
    for label, spec in topk_specs:
        res = {rname: eval_per_group_topk(X, y, g_idx, spec, flds) for rname, flds in regimes}
        out["per_group_topk_combinations"][label] = {"n_features": sum(spec.values()), "spec": spec, "regimes": res}
        s5, sg, sh = res["stratified_5fold"], res["species_group_5fold"], res["homology40_5fold"]
        print(
            f"{label:40s} | {s5['MCC']['mean']:6.3f} {s5['ROC_AUC']['mean']:6.3f} | "
            f"{sg['MCC']['mean']:7.3f} {sg['ROC_AUC']['mean']:7.3f} | "
            f"{sh['MCC']['mean']:7.3f} {sh['ROC_AUC']['mean']:7.3f} {sh['PR_AUC']['mean']:6.3f}",
            flush=True,
        )

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT} successfully!")


if __name__ == "__main__":
    main()
