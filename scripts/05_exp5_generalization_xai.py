"""Exp 5: Generalization (Species-Group 5F, External 628->375 with threshold tuning),
Direct Allergen Paradigm Comparison (AlgPred 2.0 ML & AllerTOP v.2),
Biological Explainability (Permutation Importance + PCA clusters) and Error Analysis."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.allergen_baselines import extract_acc_allertop, extract_dpc  # noqa: E402
from src.config import (  # noqa: E402
    AAC_COLS,
    AAINDEX_COLS,
    ELC_COLS,
    EXTERNAL_FASTA,
    FEATURE_COLUMNS,
    HYD_COLS,
    METRICS_DIR,
    RANDOM_SEED,
    RGR_COLS,
    TGR_COLS,
)
from src.data_loader import load_clean_dataset, load_splits  # noqa: E402
from src.evaluation import (  # noqa: E402
    aggregate_fold_metrics,
    compute_binary_metrics,
    tune_threshold_mcc,
)
from src.feature_extractor import extract_features, read_fasta  # noqa: E402
from src.models import build_models, get_positive_scores  # noqa: E402


def _feature_group_name(col: str) -> str:
    if col in AAC_COLS:
        return "AAC"
    if col in ELC_COLS:
        return "ELC"
    if col in HYD_COLS:
        return "HYD"
    if col in RGR_COLS:
        return "RGR"
    if col in TGR_COLS:
        return "TGR"
    if col in AAINDEX_COLS:
        return "AAindex"
    return "Other"


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_dataset()
    splits = load_splits()
    feat_cols = list(FEATURE_COLUMNS)
    X = df[feat_cols].to_numpy(dtype=float)
    X_aac = df[list(AAC_COLS)].to_numpy(dtype=float)
    y = df["allergen_label"].to_numpy(dtype=int)

    all_models = build_models(seed=RANDOM_SEED)

    # ==========================================================
    # 5A. Species-Group 5-Fold CV (zero species overlap)
    # ==========================================================
    grp_folds = splits["species_group_5fold"]
    grp_results = {}
    print("=== EXP 5A: SPECIES-GROUP 5-FOLD CV (UNSEEN PLANT SPECIES) ===", flush=True)
    for name, template in all_models.items():
        fms = []
        for f in grp_folds:
            tr, te = f["train"], f["test"]
            mdl = clone(template)
            mdl.fit(X[tr], y[tr])
            pred = mdl.predict(X[te])
            score = get_positive_scores(mdl, X[te])
            fms.append(compute_binary_metrics(y[te], pred, score))
        s = aggregate_fold_metrics(fms)
        grp_results[name] = {"summary": s, "folds": fms}
        print(
            f"  {name:20s} | MCC={s['MCC']['mean']:.3f}±{s['MCC']['std']:.3f} | "
            f"AUC={s['ROC_AUC']['mean']:.3f} | PR-AUC={s['PR_AUC']['mean']:.3f} | NER={s['NER']['mean']:.3f}",
            flush=True,
        )

    # ==========================================================
    # 5B. External Multi-Source Validation (Train 628 Paper -> Test 798 External)
    # ==========================================================
    ext_split = splits["external_paper_to_external"]
    tr_ext, te_ext = ext_split["train"], ext_split["test"]
    uni_te = splits["external_paper_to_uniprot"]["test"]
    at_te = splits["external_paper_to_allertop"]["test"]
    pac_te = splits["external_paper_to_pac"]["test"]

    ext_results = {}
    print(f"\n=== EXP 5B: EXTERNAL VALIDATION (TRAIN {len(tr_ext)} PAPER -> TEST {len(te_ext)} EXTERNAL) ===", flush=True)
    for name, template in all_models.items():
        mdl = clone(template)
        mdl.fit(X[tr_ext], y[tr_ext])
        pred_all = mdl.predict(X[te_ext])
        sc_all = get_positive_scores(mdl, X[te_ext])
        m_all = compute_binary_metrics(y[te_ext], pred_all, sc_all)

        pred_uni = mdl.predict(X[uni_te])
        sc_uni = get_positive_scores(mdl, X[uni_te])
        m_uni = compute_binary_metrics(y[uni_te], pred_uni, sc_uni)

        pred_at = mdl.predict(X[at_te])
        sc_at = get_positive_scores(mdl, X[at_te])
        m_at = compute_binary_metrics(y[at_te], pred_at, sc_at)

        pred_pac = mdl.predict(X[pac_te])
        pac_recall = float(np.mean(pred_pac == 1))

        ext_results[name] = {
            "all_external": m_all,
            "uniprot": m_uni,
            "allertop": m_at,
            "pac_recall": pac_recall,
        }
        print(
            f"  {name:20s} | Ext({len(te_ext)}) MCC={m_all['MCC']:.3f} AUC={m_all['ROC_AUC']:.3f} PR={m_all['PR_AUC']:.3f} | "
            f"UniProt MCC={m_uni['MCC']:.3f} | AllerTOP MCC={m_at['MCC']:.3f} | PAC Sn={pac_recall:.3f}",
            flush=True,
        )

    # Leakage-free OOF threshold tuning on 628 paper train for Extra Trees
    skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_train_scores = np.zeros(len(tr_ext), dtype=float)
    X_tr_p, y_tr_p = X[tr_ext], y[tr_ext]
    for itr, iva in skf_in.split(X_tr_p, y_tr_p):
        m_in = clone(all_models["Extra Trees"]).fit(X_tr_p[itr], y_tr_p[itr])
        oof_train_scores[iva] = get_positive_scores(m_in, X_tr_p[iva])
    opt_thr, oof_mcc = tune_threshold_mcc(y_tr_p, oof_train_scores)
    et_ext = clone(all_models["Extra Trees"]).fit(X_tr_p, y_tr_p)
    sc_ext_et = get_positive_scores(et_ext, X[te_ext])
    m_ext_tuned = compute_binary_metrics(y[te_ext], (sc_ext_et >= opt_thr).astype(int), sc_ext_et)
    ext_results["Extra Trees (OOF-tuned thr)"] = {
        "threshold": opt_thr,
        "train_oof_mcc": oof_mcc,
        "all_external": m_ext_tuned,
    }
    print(
        f"  Extra Trees (thr={opt_thr:.2f}) | Ext({len(te_ext)}) MCC={m_ext_tuned['MCC']:.3f} "
        f"AUC={m_ext_tuned['ROC_AUC']:.3f} Sn={m_ext_tuned['Sn']:.3f} Sp={m_ext_tuned['Sp']:.3f}",
        flush=True,
    )

    # AlgPred 2.0 ML paradigm (RF on 20 AAC) on same Paper -> External
    rf_aac = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)
    rf_aac.fit(X_aac[tr_ext], y[tr_ext])
    sc_aac = get_positive_scores(rf_aac, X_aac[te_ext])
    m_aac = compute_binary_metrics(y[te_ext], rf_aac.predict(X_aac[te_ext]), sc_aac)
    ext_results["AlgPred2-ML (RF, 20 AAC)"] = {"all_external": m_aac}
    print(
        f"  AlgPred2-ML (20 AAC) | Ext({len(te_ext)}) MCC={m_aac['MCC']:.3f} AUC={m_aac['ROC_AUC']:.3f} PR={m_aac['PR_AUC']:.3f}",
        flush=True,
    )

    # ==========================================================
    # 5C. Fair Sequence-Level Paradigm Comparison on external_test FASTA (5-Fold CV)
    # ==========================================================
    print(f"\n=== EXP 5C: SEQUENCE-LEVEL PARADIGM COMPARISON ON {len(te_ext)} FASTA SEQUENCES (5-FOLD CV) ===", flush=True)
    seqs, y_f, X79_f, Xaac_f, Xacc_f, Xdpc_f = [], [], [], [], [], []
    for hdr, seq in read_fasta(EXTERNAL_FASTA):
        lbl = int(hdr.split("allergen_label=")[1].split()[0])
        feats = extract_features(seq)
        seqs.append(seq)
        y_f.append(lbl)
        X79_f.append([feats[c] for c in feat_cols])
        Xaac_f.append([feats[c] for c in AAC_COLS])
        Xacc_f.append(extract_acc_allertop(seq, max_lag=5))
        Xdpc_f.append(extract_dpc(seq))

    X79_f = np.asarray(X79_f, dtype=float)
    Xaac_f = np.asarray(Xaac_f, dtype=float)
    Xacc_f = np.asarray(Xacc_f, dtype=float)
    Xdpc_f = np.asarray(Xdpc_f, dtype=float)
    y_f = np.asarray(y_f, dtype=int)

    skf_f = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    f_folds = list(skf_f.split(X79_f, y_f))

    paradigm_configs = [
        ("Extra Trees (79F — Proposed)", X79_f, ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)),
        ("Extra Trees (79F + 125 ACC)", np.hstack([X79_f, Xacc_f]), ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)),
        ("AlgPred 2.0 ML: RF (20 AAC)", Xaac_f, RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)),
        ("AlgPred 2.0 ML: RF (400 DPC)", Xdpc_f, RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)),
        ("AllerTOP v.2: kNN (k=1, ACC)", Xacc_f, Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=1))])),
        ("AllerTOP v.2: kNN (k=5, ACC)", Xacc_f, Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance"))])),
    ]
    paradigm_results = {}
    for pname, Xm, template in paradigm_configs:
        fms = []
        for tr, te in f_folds:
            mdl = clone(template).fit(Xm[tr], y_f[tr])
            pred = mdl.predict(Xm[te])
            sc = get_positive_scores(mdl, Xm[te])
            fms.append(compute_binary_metrics(y_f[te], pred, sc))
        s = aggregate_fold_metrics(fms)
        paradigm_results[pname] = {"summary": s, "folds": fms}
        print(
            f"  {pname:32s} | MCC={s['MCC']['mean']:.3f}±{s['MCC']['std']:.3f} | "
            f"AUC={s['ROC_AUC']['mean']:.3f} | PR-AUC={s['PR_AUC']['mean']:.3f} | NER={s['NER']['mean']:.3f}",
            flush=True,
        )

    # ==========================================================
    # 5D. Biological Explainability (5-Fold OOF Permutation Importance + Gini + PCA + Error Analysis)
    # ==========================================================
    print("\n=== EXP 5D: BIOLOGICAL EXPLAINABILITY & ERROR ANALYSIS ===", flush=True)
    cv5 = splits["stratified_5fold"]
    perm_imp_folds = []
    gini_imp_folds = []
    oof_pred_et = np.zeros(len(y), dtype=int)
    oof_prob_et = np.zeros(len(y), dtype=float)

    for f in cv5:
        tr, te = f["train"], f["test"]
        et = clone(all_models["Extra Trees"]).fit(X[tr], y[tr])
        gini_imp_folds.append(et.feature_importances_)
        oof_pred_et[te] = et.predict(X[te])
        oof_prob_et[te] = get_positive_scores(et, X[te])
        pi = permutation_importance(
            et, X[te], y[te], scoring="roc_auc", n_repeats=10, random_state=RANDOM_SEED, n_jobs=1
        )
        perm_imp_folds.append(pi.importances_mean)

    perm_arr = np.vstack(perm_imp_folds)
    gini_arr = np.vstack(gini_imp_folds)
    perm_mean = perm_arr.mean(axis=0)
    perm_std = perm_arr.std(axis=0, ddof=1)
    gini_mean = gini_arr.mean(axis=0)

    top_order = np.argsort(perm_mean)[::-1]
    feature_importance_list = []
    for idx in top_order:
        col = feat_cols[int(idx)]
        feature_importance_list.append({
            "feature": col,
            "group": _feature_group_name(col),
            "perm_auc_drop_mean": float(perm_mean[idx]),
            "perm_auc_drop_std": float(perm_std[idx]),
            "gini_importance_mean": float(gini_mean[idx]),
        })

    print("Top 12 features by OOF Permutation Importance (ROC-AUC drop):")
    for row in feature_importance_list[:12]:
        print(
            f"  {row['feature']:6s} ({row['group']:7s}) | "
            f"Perm={row['perm_auc_drop_mean']:.4f}±{row['perm_auc_drop_std']:.4f} | Gini={row['gini_importance_mean']:.4f}"
        )

    # PCA 2D projection on standardized 79 features (connects directly to paper's A/NA/Mixed conclusion)
    X_std = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_std)

    # Error analysis on OOF predictions
    err_df = df[["names", "Ten_goc", "source", "allergen_label"]].copy()
    err_df["pred"] = oof_pred_et
    err_df["prob"] = oof_prob_et
    err_df["error_type"] = np.where(
        (err_df["allergen_label"] == 1) & (err_df["pred"] == 0),
        "FN",
        np.where((err_df["allergen_label"] == 0) & (err_df["pred"] == 1), "FP", "Correct"),
    )
    n_fp = int((err_df["error_type"] == "FP").sum())
    n_fn = int((err_df["error_type"] == "FN").sum())
    err_by_source = err_df.groupby("source")["error_type"].value_counts().unstack(fill_value=0).to_dict(orient="index")
    top_fp = err_df[err_df["error_type"] == "FP"].sort_values("prob", ascending=False).head(10).to_dict(orient="records")
    top_fn = err_df[err_df["error_type"] == "FN"].sort_values("prob", ascending=True).head(10).to_dict(orient="records")
    print(f"OOF Errors (Extra Trees on 1,003): FP={n_fp}, FN={n_fn}, Total Error={n_fp + n_fn}/{len(y)} ({100*(n_fp+n_fn)/len(y):.1f}%)")

    payload = {
        "n_samples": int(len(y)),
        "n_external": int(len(te_ext)),
        "species_group_5fold": grp_results,
        "external_paper_to_external": ext_results,
        "sequence_paradigm_external_cv": paradigm_results,
        "feature_importance": feature_importance_list,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "error_analysis": {
            "n_fp": n_fp,
            "n_fn": n_fn,
            "by_source": err_by_source,
            "top_fp": top_fp,
            "top_fn": top_fn,
        },
    }
    with (METRICS_DIR / "exp5_generalization_xai.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    np.savez_compressed(
        METRICS_DIR / "exp5_pca_errors.npz",
        X_pca=X_pca,
        y_true=y,
        y_pred=oof_pred_et,
        y_prob=oof_prob_et,
    )
    print("\nSaved exp5_generalization_xai.json and exp5_pca_errors.npz successfully.")


if __name__ == "__main__":
    main()
