"""Exp 5E: Homology-Partitioned 5-Fold CV (CD-HIT 40%) on the 798 real FASTA sequences.

Uses `data/processed/external_798_cdhit40.fasta.clstr` cluster IDs as `groups` in
`StratifiedGroupKFold(n_splits=5)` to block any >= 40% sequence-identity leakage across
folds (including cross-species homologs such as Bet v 1 <-> Mal d 1).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.allergen_baselines import extract_acc_allertop, extract_dpc  # noqa: E402
from src.config import (  # noqa: E402
    AAC_COLS,
    CDHIT40_CLSTR,
    EXTERNAL_FASTA,
    FEATURE_COLUMNS,
    METRICS_DIR,
    RANDOM_SEED,
)
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics  # noqa: E402
from src.feature_extractor import extract_features, read_fasta  # noqa: E402
from src.homology import parse_cdhit_clstr  # noqa: E402
from src.models import get_positive_scores  # noqa: E402


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    feat_cols = list(FEATURE_COLUMNS)

    fasta_ids, y_list, X79_list, Xaac_list, Xdpc_list, Xacc_list = [], [], [], [], [], []
    for hdr, seq in read_fasta(EXTERNAL_FASTA):
        fid = hdr.split()[0]
        lbl = int(hdr.split("allergen_label=")[1].split()[0])
        feats = extract_features(seq)
        fasta_ids.append(fid)
        y_list.append(lbl)
        X79_list.append([feats[c] for c in feat_cols])
        Xaac_list.append([feats[c] for c in AAC_COLS])
        Xdpc_list.append(extract_dpc(seq))
        Xacc_list.append(extract_acc_allertop(seq, max_lag=5))

    y = np.asarray(y_list, dtype=int)
    X79 = np.asarray(X79_list, dtype=float)
    Xaac = np.asarray(Xaac_list, dtype=float)
    Xdpc = np.asarray(Xdpc_list, dtype=float)
    Xacc = np.asarray(Xacc_list, dtype=float)

    cluster_ids, clstr_meta = parse_cdhit_clstr(CDHIT40_CLSTR, fasta_ids)
    groups = np.asarray(cluster_ids, dtype=int)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    hom_folds = list(sgkf.split(X79, y, groups=groups))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    rand_folds = list(skf.split(X79, y))

    # Sanity verification: zero cluster overlap in every homology fold
    fold_stats = []
    for f_idx, (tr, te) in enumerate(hom_folds):
        assert set(groups[tr]).isdisjoint(set(groups[te]))
        fold_stats.append({
            "fold": f_idx,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "pos_test": int(y[te].sum()),
            "neg_test": int((y[te] == 0).sum()),
            "clusters_test": int(len(set(groups[te]))),
        })

    model_specs = [
        (
            "Extra Trees (79F — Proposed)",
            X79,
            ExtraTreesClassifier(n_estimators=400, max_features="sqrt", class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1),
        ),
        (
            "CatBoost (79F)",
            X79,
            CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, auto_class_weights="Balanced", random_seed=RANDOM_SEED, verbose=0, thread_count=-1),
        ),
        (
            "LightGBM (79F)",
            X79,
            LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=15, subsample=0.8, colsample_bytree=0.7, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1, verbose=-1),
        ),
        (
            "SVM-RBF (79F)",
            X79,
            Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced"))]),
        ),
        (
            "Random Forest (79F)",
            X79,
            RandomForestClassifier(n_estimators=400, max_features="sqrt", class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1),
        ),
        (
            "AlgPred 2.0 ML: RF (20 AAC)",
            Xaac,
            RandomForestClassifier(n_estimators=400, max_features="sqrt", class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1),
        ),
        (
            "AlgPred 2.0 ML: RF (400 DPC)",
            Xdpc,
            RandomForestClassifier(n_estimators=400, max_features="sqrt", class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1),
        ),
        (
            "AllerTOP v.2: kNN (k=1, 125 ACC)",
            Xacc,
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=1))]),
        ),
        (
            "AllerTOP v.2: kNN (k=5, 125 ACC)",
            Xacc,
            Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance"))]),
        ),
    ]

    print(
        f"=== EXP 5E: HOMOLOGY-40% PARTITIONED 5-FOLD CV ON {len(y)} FASTA SEQUENCES "
        f"({clstr_meta['cdhit_clusters']} CD-HIT clusters + {len(clstr_meta['singleton_fallback_ids'])} <10aa singleton) ===",
        flush=True,
    )
    print(f"{'Method':34s} | {'Hom40 MCC':11s} | {'Hom40 AUC':9s} | {'Hom40 PR':8s} | {'Hom40 NER':9s} | {'Rand5F MCC':10s} | {'dMCC':6s}", flush=True)
    print("-" * 104, flush=True)

    results = {}
    for name, Xm, template in model_specs:
        hom_fms = []
        for tr, te in hom_folds:
            mdl = clone(template).fit(Xm[tr], y[tr])
            pred = mdl.predict(Xm[te])
            sc = get_positive_scores(mdl, Xm[te])
            hom_fms.append(compute_binary_metrics(y[te], pred, sc))

        rand_fms = []
        for tr, te in rand_folds:
            mdl = clone(template).fit(Xm[tr], y[tr])
            pred = mdl.predict(Xm[te])
            sc = get_positive_scores(mdl, Xm[te])
            rand_fms.append(compute_binary_metrics(y[te], pred, sc))

        hom_sum = aggregate_fold_metrics(hom_fms)
        rand_sum = aggregate_fold_metrics(rand_fms)
        dmcc = hom_sum["MCC"]["mean"] - rand_sum["MCC"]["mean"]
        results[name] = {
            "homology40_summary": hom_sum,
            "homology40_folds": hom_fms,
            "stratified5f_summary": rand_sum,
            "stratified5f_folds": rand_fms,
            "delta_mcc_hom_minus_rand": float(dmcc),
        }
        print(
            f"{name:34s} | {hom_sum['MCC']['mean']:.3f}±{hom_sum['MCC']['std']:.3f} | "
            f"{hom_sum['ROC_AUC']['mean']:9.3f} | {hom_sum['PR_AUC']['mean']:8.3f} | "
            f"{hom_sum['NER']['mean']:9.3f} | {rand_sum['MCC']['mean']:10.3f} | {dmcc:+.3f}",
            flush=True,
        )

    payload = {
        "cluster_metadata": clstr_meta,
        "label_counts": {"pos": int(y.sum()), "neg": int((y == 0).sum())},
        "fold_stats": fold_stats,
        "models": results,
    }
    out_path = METRICS_DIR / "exp5e_homology40_798.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} successfully.", flush=True)


if __name__ == "__main__":
    main()
