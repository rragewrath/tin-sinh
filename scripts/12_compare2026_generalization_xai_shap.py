"""Run Generalization (Species-Group 193 species, External Literature Paper 628,
Full-Dataset 1,398 CD-HIT 40% Homology CV vs AlgPred 2.0 & AllerTOP v.2),
plus Deep Biological XAI (TreeSHAP global & local Ara h 2, 8-family breakdown under CD-HIT 40%,
PCA error analysis, and Probability Calibration / Brier / ECE / GMO Screening Thresholds).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.allergen_baselines import extract_acc_allertop, extract_dpc
from src.config import FEATURE_COLUMNS, RANDOM_SEED
from src.data_loader import load_clean_dataset
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics
from src.feature_extractor import AMINO_ACID_ORDER
from src.models import build_models, get_positive_scores

PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "metrics_v2"
OUT.mkdir(parents=True, exist_ok=True)


def load_fasta_seqs(path: Path) -> dict[str, str]:
    seqs = {}
    for b in path.read_text(encoding="utf-8").strip().split(">")[1:]:
        lines = b.splitlines()
        seqs[lines[0].strip().split()[0]] = "".join(l.strip() for l in lines[1:]).upper().rstrip("*")
    return seqs


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def main() -> None:
    df = pd.read_csv(PROC / "dataset_compare2026_fasta.csv")
    splits = json.loads((PROC / "splits_compare2026.json").read_text(encoding="utf-8"))
    seqs_map = load_fasta_seqs(PROC / "dataset_compare2026_for_cdhit40.fasta")
    seqs = [seqs_map[sid] for sid in df["sample_id"]]

    cols = list(FEATURE_COLUMNS)
    X = df[cols].to_numpy()
    y = df["allergen_label"].to_numpy()

    # Load clean 628 paper rows for External Literature Reference Benchmark
    old_df = load_clean_dataset()
    paper_df = old_df[old_df["source"] == "paper"].reset_index(drop=True)
    X_paper = paper_df[cols].to_numpy()
    y_paper = paper_df["allergen_label"].to_numpy()

    # -------------------------------------------------------------------------
    # EXP 5A: Species-Group 5-Fold CV (193 plant species)
    # -------------------------------------------------------------------------
    print("=== EXP 5A: SPECIES-GROUP 5-FOLD CV (193 plant species) ===")
    sp_folds = splits["species_group_5fold"]
    sp_results = {}
    for mname in build_models(RANDOM_SEED).keys():
        fm = []
        for f in sp_folds:
            tr, te = f["train"], f["test"]
            clf = build_models(RANDOM_SEED)[mname]
            clf.fit(X[tr], y[tr])
            sc = get_positive_scores(clf, X[te])
            yp = (sc >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(X[te])
            fm.append(compute_binary_metrics(y[te], yp, sc))
        summ = aggregate_fold_metrics(fm)
        sp_results[mname] = {"summary": summ, "folds": fm}
        print(f"  {mname:20s} | Grp MCC={summ['MCC']['mean']:.3f}±{summ['MCC']['std']:.3f} | AUC={summ['ROC_AUC']['mean']:.3f} | PR={summ['PR_AUC']['mean']:.3f}")

    # -------------------------------------------------------------------------
    # EXP 5B: External Literature Validation (Train 1,398 COMPARE-2026 -> Test Paper 628)
    # -------------------------------------------------------------------------
    print("\n=== EXP 5B: EXTERNAL LITERATURE VALIDATION (Train 1,398 FASTA -> Test Paper 628) ===")
    ext_lit_results = {}
    for mname in build_models(RANDOM_SEED).keys():
        clf = build_models(RANDOM_SEED)[mname]
        clf.fit(X, y)
        sc = get_positive_scores(clf, X_paper)
        yp = (sc >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(X_paper)
        met = compute_binary_metrics(y_paper, yp, sc)
        ext_lit_results[mname] = met
        print(f"  {mname:20s} | ExtLit MCC={met['MCC']:.3f} | AUC={met['ROC_AUC']:.3f} | PR={met['PR_AUC']:.3f} | Sn={met['Sn']:.3f} Sp={met['Sp']:.3f}")

    # Also AlgPred 2.0 ML (RF + 20 AAC) on Paper 628 (since AAC1-20 are available in Paper 628!)
    aac_cols = [f"AAC{i}" for i in range(1, 21)]
    rf_aac = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)
    rf_aac.fit(df[aac_cols].to_numpy(), y)
    sc_aac = rf_aac.predict_proba(paper_df[aac_cols].to_numpy())[:, 1]
    ext_lit_results["AlgPred 2.0 ML (RF, 20 AAC)"] = compute_binary_metrics(y_paper, (sc_aac >= 0.5).astype(int), sc_aac)

    # -------------------------------------------------------------------------
    # EXP 5E: FULL-DATASET 1,398 CD-HIT 40% HOMOLOGY-PARTITIONED CV vs STRATIFIED 5-FOLD
    #         (All 79F models + AlgPred 2.0 ML [20 AAC, 400 DPC] + AllerTOP v.2 [125 ACC + kNN1/kNN5])
    # -------------------------------------------------------------------------
    print("\n=== EXP 5E: FULL-DATASET 1,398 CD-HIT 40% HOMOLOGY CV (496 CLUSTERS) ===")
    X_aac20 = df[aac_cols].to_numpy()
    X_dpc400 = np.vstack([extract_dpc(s) for s in seqs])
    X_acc125 = np.vstack([extract_acc_allertop(s) for s in seqs])

    hom_folds = splits["homology40_5fold"]
    rand_folds = splits["stratified_5fold"]

    paradigm_specs = [
        ("Extra Trees (79F — Proposed)", X, lambda: build_models(RANDOM_SEED)["Extra Trees"]),
        ("Random Forest (79F)", X, lambda: build_models(RANDOM_SEED)["Random Forest"]),
        ("CatBoost (79F)", X, lambda: build_models(RANDOM_SEED)["CatBoost"]),
        ("LightGBM (79F)", X, lambda: build_models(RANDOM_SEED)["LightGBM"]),
        ("SVM-RBF (79F)", X, lambda: build_models(RANDOM_SEED)["SVM-RBF"]),
        ("AlgPred 2.0 ML: RF (400 DPC)", X_dpc400, lambda: RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)),
        ("AlgPred 2.0 ML: RF (20 AAC)", X_aac20, lambda: RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)),
        ("AllerTOP v.2: kNN (k=5, 125 ACC)", X_acc125, lambda: Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance"))])),
        ("AllerTOP v.2: kNN (k=1, 125 ACC)", X_acc125, lambda: Pipeline([("sc", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=1))])),
    ]

    hom_results = {
        "n_samples": int(len(df)),
        "n_cdhit40_clusters": int(splits["n_cdhit40_clusters"]),
        "n_cdhit40_mixed_clusters": int(splits["n_cdhit40_mixed_clusters"]),
        "models": {},
    }
    et_hom_oof_prob = np.zeros(len(y), dtype=float)
    et_hom_oof_pred = np.zeros(len(y), dtype=int)

    for label, Xmat, factory in paradigm_specs:
        hom_fm, rand_fm = [], []
        for f in hom_folds:
            tr, te = f["train"], f["test"]
            clf = factory()
            clf.fit(Xmat[tr], y[tr])
            sc = get_positive_scores(clf, Xmat[te])
            yp = (sc >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(Xmat[te])
            hom_fm.append(compute_binary_metrics(y[te], yp, sc))
            if label.startswith("Extra Trees"):
                et_hom_oof_prob[te] = sc
                et_hom_oof_pred[te] = yp
        for f in rand_folds:
            tr, te = f["train"], f["test"]
            clf = factory()
            clf.fit(Xmat[tr], y[tr])
            sc = get_positive_scores(clf, Xmat[te])
            yp = (sc >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(Xmat[te])
            rand_fm.append(compute_binary_metrics(y[te], yp, sc))
        hs = aggregate_fold_metrics(hom_fm)
        rs = aggregate_fold_metrics(rand_fm)
        dmcc = hs["MCC"]["mean"] - rs["MCC"]["mean"]
        hom_results["models"][label] = {
            "homology40_summary": hs,
            "homology40_folds": hom_fm,
            "stratified5f_summary": rs,
            "stratified5f_folds": rand_fm,
            "delta_mcc_hom_minus_rand": float(dmcc),
        }
        print(
            f"  {label:34s} | Rand MCC={rs['MCC']['mean']:.3f} AUC={rs['ROC_AUC']['mean']:.3f} "
            f"| Hom40 MCC={hs['MCC']['mean']:.3f}±{hs['MCC']['std']:.3f} AUC={hs['ROC_AUC']['mean']:.3f} PR={hs['PR_AUC']['mean']:.3f} (ΔMCC={dmcc:+.3f})"
        )

    # -------------------------------------------------------------------------
    # EXP 5D: DEEP XAI — TreeSHAP (Global + Local Ara h 2 + FN case),
    #         Permutation & Gini, 8-Family Breakdown under CD-HIT 40%, Calibration & PCA
    # -------------------------------------------------------------------------
    print("\n=== EXP 5D: TreeSHAP, 8-FAMILY BREAKDOWN (CD-HIT 40%), CALIBRATION & PCA ===")
    oof_shap = np.zeros_like(X, dtype=float)
    oof_prob_5f = np.zeros(len(y), dtype=float)
    oof_pred_5f = np.zeros(len(y), dtype=int)
    oof_cal_iso = np.zeros(len(y), dtype=float)
    oof_cal_sig = np.zeros(len(y), dtype=float)
    gini_folds = []
    perm_folds = []

    for fi, f in enumerate(rand_folds):
        tr, te = f["train"], f["test"]
        et = build_models(RANDOM_SEED)[ "Extra Trees" ]
        et.fit(X[tr], y[tr])
        prob = et.predict_proba(X[te])[:, 1]
        oof_prob_5f[te] = prob
        oof_pred_5f[te] = (prob >= 0.5).astype(int)
        gini_folds.append(et.feature_importances_)

        # TreeSHAP on test fold (fast, exact!)
        explainer = shap.TreeExplainer(et)
        sv = explainer.shap_values(X[te])
        # Handle shap>=0.45 3D array (n, features, 2) or list of 2 arrays
        if isinstance(sv, list):
            sv_pos = np.asarray(sv[1], dtype=float)
        elif sv.ndim == 3:
            sv_pos = np.asarray(sv[:, :, 1], dtype=float)
        else:
            sv_pos = np.asarray(sv, dtype=float)
        oof_shap[te] = sv_pos

        # Permutation importance on test fold
        pi = permutation_importance(et, X[te], y[te], scoring="roc_auc", n_repeats=5, random_state=RANDOM_SEED + fi, n_jobs=1)
        perm_folds.append(pi.importances_mean)

        # Calibrated Extra Trees (Isotonic & Sigmoid / Platt)
        cal_iso = CalibratedClassifierCV(build_models(RANDOM_SEED)["Extra Trees"], method="isotonic", cv=3)
        cal_iso.fit(X[tr], y[tr])
        oof_cal_iso[te] = cal_iso.predict_proba(X[te])[:, 1]

        cal_sig = CalibratedClassifierCV(build_models(RANDOM_SEED)["Extra Trees"], method="sigmoid", cv=3)
        cal_sig.fit(X[tr], y[tr])
        oof_cal_sig[te] = cal_sig.predict_proba(X[te])[:, 1]

    # Global SHAP + Gini + Permutation table
    shap_mean_abs = np.abs(oof_shap).mean(axis=0)
    shap_std_abs = np.abs(oof_shap).std(axis=0)
    gini_mean = np.mean(gini_folds, axis=0)
    perm_mean = np.mean(perm_folds, axis=0)
    perm_std = np.std(perm_folds, axis=0)

    def feat_group(c: str) -> str:
        if c.startswith("AAC"):
            return "AAC"
        if c.startswith("ELC"):
            return "ELC"
        if c.startswith("HYD"):
            return "HYD"
        if c.startswith("RGR"):
            return "RGR"
        if c.startswith("TGR"):
            return "TGR"
        return "AAindex"

    fi_table = []
    for i, c in enumerate(cols):
        fi_table.append({
            "feature": c,
            "group": feat_group(c),
            "shap_mean_abs": float(shap_mean_abs[i]),
            "shap_std_abs": float(shap_std_abs[i]),
            "gini_mean": float(gini_mean[i]),
            "perm_auc_drop_mean": float(perm_mean[i]),
            "perm_auc_drop_std": float(perm_std[i]),
        })
    fi_table.sort(key=lambda r: -r["shap_mean_abs"])
    print("  Top 10 features by OOF mean |TreeSHAP|:")
    for rank, r in enumerate(fi_table[:10], 1):
        print(f"    #{rank:2d} {r['feature']:6s} ({r['group']:7s}) | mean|SHAP|={r['shap_mean_abs']:.4f} | Gini={r['gini_mean']:.4f} | Perm={r['perm_auc_drop_mean']:.4f}")

    # Local SHAP cases: find Ara h 2 (peanut) + 1 informative False Negative
    ara_hits = df[df["iuis_name"].fillna("").str.contains("Ara h 2", case=False)]
    if len(ara_hits) == 0:
        ara_hits = df[df["species"].str.contains("Arachis hypogaea", case=False) & (df["allergen_label"] == 1)]
    ara_idx = int(ara_hits.index[0])
    fn_indices = np.where((y == 1) & (oof_pred_5f == 0))[0]
    # Pick a clear non-trivial FN (e.g. from Enzyme/Other or PR-10)
    fn_idx = int(fn_indices[np.argmin(oof_prob_5f[fn_indices])]) if len(fn_indices) else 0

    def local_case(idx: int) -> dict:
        row = df.iloc[idx]
        sv_row = oof_shap[idx]
        top_idx = np.argsort(-np.abs(sv_row))[:10]
        return {
            "row_index": idx,
            "sample_id": str(row["sample_id"]),
            "orig_id": str(row["orig_id"]),
            "species": str(row["species"]),
            "allergen_family": str(row["allergen_family"]),
            "iuis_name": str(row["iuis_name"]) if pd.notna(row["iuis_name"]) else "",
            "length": int(row["length"]),
            "true_label": int(row["allergen_label"]),
            "oof_prob_5f": float(oof_prob_5f[idx]),
            "hom40_prob": float(et_hom_oof_prob[idx]),
            "base_value": 0.5,
            "top_shap_contributions": [
                {"feature": cols[j], "value": float(X[idx, j]), "shap": float(sv_row[j])}
                for j in top_idx
            ],
        }

    ara_case = local_case(ara_idx)
    fn_case = local_case(fn_idx)
    print(f"\n  Local SHAP hero: {ara_case['sample_id']} ({ara_case['iuis_name']} | {ara_case['species']} | P={ara_case['oof_prob_5f']:.3f})")
    print(f"  Local SHAP FN:   {fn_case['sample_id']} ({fn_case['allergen_family']} | {fn_case['species']} | P={fn_case['oof_prob_5f']:.3f})")

    # 8-Allergen-Family performance breakdown under CD-HIT 40% AND Stratified 5-Fold
    fam_breakdown = {}
    pos_df = df[df["allergen_label"] == 1]
    print("\n  Per-Allergen-Family Recall (Stratified 5F vs CD-HIT 40%):")
    for fam, grp in pos_df.groupby("allergen_family"):
        idxs = grp.index.to_numpy()
        rec_5f = float(oof_pred_5f[idxs].mean())
        rec_h40 = float(et_hom_oof_pred[idxs].mean())
        p_h40 = float(et_hom_oof_prob[idxs].mean())
        fam_breakdown[fam] = {
            "n_samples": int(len(idxs)),
            "recall_5f": rec_5f,
            "recall_hom40": rec_h40,
            "mean_prob_hom40": p_h40,
        }
        print(f"    {fam:24s} (n={len(idxs):3d}) | 5F Sn={rec_5f*100:5.1f}% | CD-HIT 40% Sn={rec_h40*100:5.1f}% (mean P={p_h40:.3f})")

    # Calibration & GMO Screening Threshold Trade-off
    prob_true_raw, prob_pred_raw = calibration_curve(y, oof_prob_5f, n_bins=10, strategy="uniform")
    prob_true_iso, prob_pred_iso = calibration_curve(y, oof_cal_iso, n_bins=10, strategy="uniform")
    prob_true_sig, prob_pred_sig = calibration_curve(y, oof_cal_sig, n_bins=10, strategy="uniform")

    cal_summary = {
        "raw": {
            "brier": float(brier_score_loss(y, oof_prob_5f)),
            "ece": compute_ece(y, oof_prob_5f),
            "curve_true": prob_true_raw.tolist(),
            "curve_pred": prob_pred_raw.tolist(),
        },
        "isotonic": {
            "brier": float(brier_score_loss(y, oof_cal_iso)),
            "ece": compute_ece(y, oof_cal_iso),
            "curve_true": prob_true_iso.tolist(),
            "curve_pred": prob_pred_iso.tolist(),
        },
        "sigmoid_platt": {
            "brier": float(brier_score_loss(y, oof_cal_sig)),
            "ece": compute_ece(y, oof_cal_sig),
            "curve_true": prob_true_sig.tolist(),
            "curve_pred": prob_pred_sig.tolist(),
        },
        "threshold_tradeoff_5f": [],
        "threshold_tradeoff_hom40": [],
    }
    for thr in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]:
        m5 = compute_binary_metrics(y, (oof_prob_5f >= thr).astype(int), oof_prob_5f)
        mh = compute_binary_metrics(y, (et_hom_oof_prob >= thr).astype(int), et_hom_oof_prob)
        cal_summary["threshold_tradeoff_5f"].append({"thr": thr, "Sn": m5["Sn"], "Sp": m5["Sp"], "MCC": m5["MCC"], "F1": m5["F1"]})
        cal_summary["threshold_tradeoff_hom40"].append({"thr": thr, "Sn": mh["Sn"], "Sp": mh["Sp"], "MCC": mh["MCC"], "F1": mh["F1"]})

    print(
        f"\n  Calibration (OOF 5F): Raw Brier={cal_summary['raw']['brier']:.4f} ECE={cal_summary['raw']['ece']:.4f} | "
        f"Platt Brier={cal_summary['sigmoid_platt']['brier']:.4f} ECE={cal_summary['sigmoid_platt']['ece']:.4f} | "
        f"Isotonic Brier={cal_summary['isotonic']['brier']:.4f} ECE={cal_summary['isotonic']['ece']:.4f}"
    )

    # PCA 2D projection
    X_std = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_std)

    # Save all outputs
    (OUT / "exp5_generalization_full.json").write_text(
        json.dumps({"n_samples": int(len(df)), "species_group_5fold": sp_results, "external_literature_paper628": ext_lit_results}, indent=2),
        encoding="utf-8",
    )
    (OUT / "exp5e_homology40_1398.json").write_text(json.dumps(hom_results, indent=2), encoding="utf-8")
    (OUT / "exp5d_shap_family_calibration.json").write_text(
        json.dumps(
            {
                "n_samples": int(len(df)),
                "feature_importance": fi_table,
                "local_shap_ara_h_2": ara_case,
                "local_shap_fn": fn_case,
                "allergen_family_breakdown": fam_breakdown,
                "calibration": cal_summary,
                "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                "error_counts_5f": {
                    "TN": int(((y == 0) & (oof_pred_5f == 0)).sum()),
                    "FP": int(((y == 0) & (oof_pred_5f == 1)).sum()),
                    "FN": int(((y == 1) & (oof_pred_5f == 0)).sum()),
                    "TP": int(((y == 1) & (oof_pred_5f == 1)).sum()),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        OUT / "exp5d_shap_pca.npz",
        X_pca=X_pca,
        X=X,
        y_true=y,
        y_pred_5f=oof_pred_5f,
        y_prob_5f=oof_prob_5f,
        y_pred_hom40=et_hom_oof_pred,
        y_prob_hom40=et_hom_oof_prob,
        oof_shap=oof_shap,
    )
    print("\nALL Exp 5A-E + TreeSHAP + Family Breakdown + Calibration completed successfully!")


if __name__ == "__main__":
    main()
