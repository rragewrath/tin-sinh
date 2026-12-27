"""Exp 1 (Paper 954 vs Deduplicated/Clustered Leakage Audit) and Exp 2 (Feature Group Ablation on 1,003)."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, FEATURE_GROUPS, METRICS_DIR, RANDOM_SEED  # noqa: E402
from src.data_loader import load_clean_dataset, load_raw_paper_dataset, load_splits  # noqa: E402
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics  # noqa: E402
from src.models import build_models, get_positive_scores  # noqa: E402

AMINO_ACID_ORDER = "ARNDCQEGHILKMFPSTWYV"
RGR_DEFS = {"RGR1": "ALIV", "RGR2": "G", "RGR3": "FMPW", "RGR4": "CNQST", "RGR5": "DEHKR"}
DROP_PAPER_NAMES = {"a16_celery", "a24_peanut", "a75_mushrooms", "na78_mushrooms"}


def _eval_cv_on_arrays(X: np.ndarray, y: np.ndarray, model_names: list[str], seed: int = RANDOM_SEED):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(skf.split(X, y))
    all_models = build_models(seed=seed)
    results = {}
    for name in model_names:
        fold_metrics = []
        for tr, te in folds:
            mdl = clone(all_models[name])
            mdl.fit(X[tr], y[tr])
            pred = mdl.predict(X[te])
            score = get_positive_scores(mdl, X[te])
            fold_metrics.append(compute_binary_metrics(y[te], pred, score))
        results[name] = {
            "summary": aggregate_fold_metrics(fold_metrics),
            "folds": fold_metrics,
        }
    return results


def run_exp1_leakage() -> dict:
    """Compare raw 954 paper dataset vs cleaned exact-dedup (854) vs cluster-95 paper (628)."""
    df_raw = load_raw_paper_dataset()
    feat_cols = list(FEATURE_COLUMNS)

    # Exact-dedup paper dataset (same cleaning as 01_prepare_data step 1)
    bad_rgr = np.zeros(len(df_raw), dtype=bool)
    for rgr, aas in RGR_DEFS.items():
        pred = sum(df_raw[f"AAC{AMINO_ACID_ORDER.index(aa) + 1}"] for aa in aas)
        bad_rgr |= np.abs(df_raw[rgr] - pred) > 1e-4
    df_dedup = (
        df_raw[~bad_rgr & ~df_raw["names"].isin(DROP_PAPER_NAMES)]
        .drop_duplicates(subset=feat_cols, keep="first")
        .reset_index(drop=True)
    )

    df_clean = load_clean_dataset()
    df_paper_628 = df_clean[df_clean["source"] == "paper"].reset_index(drop=True)

    model_names = ["Extra Trees", "SVM-RBF", "Random Forest", "KNN (k=1)", "Gaussian NB"]

    datasets = {
        "paper_raw_954": df_raw,
        "paper_dedup_854": df_dedup,
        "paper_cluster95_628": df_paper_628,
    }
    out = {}
    print("=== EXP 1: PAPER REPLICATION & REDUNDANCY LEAKAGE AUDIT ===")
    for ds_name, df_sub in datasets.items():
        X = df_sub[feat_cols].to_numpy(dtype=float)
        y = df_sub["allergen_label"].to_numpy(dtype=int)
        res = _eval_cv_on_arrays(X, y, model_names)
        out[ds_name] = {
            "n_samples": int(len(df_sub)),
            "n_pos": int((y == 1).sum()),
            "n_neg": int((y == 0).sum()),
            "models": res,
        }
        print(f"\n[{ds_name}] n={len(df_sub)} (pos={(y==1).sum()}, neg={(y==0).sum()})")
        for m in model_names:
            s = res[m]["summary"]
            print(
                f"  {m:15s}: Acc={s['Acc']['mean']:.3f}, NER={s['NER']['mean']:.3f}, "
                f"MCC={s['MCC']['mean']:.3f}±{s['MCC']['std']:.3f}, AUC={s['ROC_AUC']['mean']:.3f}"
            )
    return out


def run_exp2_ablation() -> dict:
    """Feature group ablation on clean dataset_1003.csv (Stratified 5-fold CV)."""
    df = load_clean_dataset()
    splits = load_splits()["stratified_5fold"]
    y = df["allergen_label"].to_numpy(dtype=int)

    model_names = ["Extra Trees", "CatBoost", "LightGBM", "SVM-RBF", "Random Forest"]
    all_models = build_models(seed=RANDOM_SEED)

    out = {}
    print(f"\n=== EXP 2: FEATURE GROUP ABLATION ON DATASET_{len(df)} ===")
    for grp_name, cols in FEATURE_GROUPS.items():
        X = df[list(cols)].to_numpy(dtype=float)
        out[grp_name] = {"n_features": len(cols), "models": {}}
        print(f"\nGroup: {grp_name} ({len(cols)} features)")
        for m_name in model_names:
            fold_metrics = []
            for f in splits:
                tr, te = f["train"], f["test"]
                mdl = clone(all_models[m_name])
                mdl.fit(X[tr], y[tr])
                pred = mdl.predict(X[te])
                score = get_positive_scores(mdl, X[te])
                fold_metrics.append(compute_binary_metrics(y[te], pred, score))
            summary = aggregate_fold_metrics(fold_metrics)
            out[grp_name]["models"][m_name] = {"summary": summary, "folds": fold_metrics}
            print(
                f"  {m_name:15s}: MCC={summary['MCC']['mean']:.3f}±{summary['MCC']['std']:.3f}, "
                f"AUC={summary['ROC_AUC']['mean']:.3f}, PR-AUC={summary['PR_AUC']['mean']:.3f}"
            )
    return out


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = run_exp1_leakage()
    with (METRICS_DIR / "exp1_leakage.json").open("w", encoding="utf-8") as fh:
        json.dump(exp1, fh, indent=2)

    exp2 = run_exp2_ablation()
    with (METRICS_DIR / "exp2_ablation.json").open("w", encoding="utf-8") as fh:
        json.dump(exp2, fh, indent=2)
    print("\nSaved exp1_leakage.json and exp2_ablation.json successfully.")


if __name__ == "__main__":
    main()
