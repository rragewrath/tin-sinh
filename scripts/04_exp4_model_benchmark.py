"""Exp 4: Repeated 5x5 Stratified CV (25 folds) across 10 models + Paired Wilcoxon tests."""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.base import clone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, METRICS_DIR, RANDOM_SEED  # noqa: E402
from src.data_loader import load_clean_dataset, load_splits  # noqa: E402
from src.evaluation import (  # noqa: E402
    aggregate_fold_metrics,
    compute_binary_metrics,
    paired_wilcoxon_test,
)
from src.models import build_models, get_positive_scores  # noqa: E402


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_dataset()
    folds = load_splits()["repeated_stratified_5x5"]
    X = df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    y = df["allergen_label"].to_numpy(dtype=int)

    all_models = build_models(seed=RANDOM_SEED)
    results = {}
    oof_store: dict[str, np.ndarray] = {"y_true_repeat0": y}

    print(f"=== EXP 4: REPEATED 5x5 STRATIFIED CV (25 FOLDS) ON DATASET_{len(df)} ===", flush=True)
    print(f"{'Model':20s} | {'Time':5s} | {'Sn':6s} {'Sp':6s} {'Acc':6s} {'NER':6s} {'F1':6s} | {'MCC (mean±std)':14s} | {'ROC-AUC':13s} | {'PR-AUC':7s}", flush=True)
    print("-" * 108, flush=True)

    for name, template in all_models.items():
        t0 = time.perf_counter()
        fold_metrics = []
        # Store clean single-pass OOF predictions/scores on repeat 0 (first 5 folds) for ROC/PR/CM plots
        oof_pred = np.zeros(len(y), dtype=int)
        oof_score = np.zeros(len(y), dtype=float)

        for f in folds:
            tr, te = f["train"], f["test"]
            mdl = clone(template)
            mdl.fit(X[tr], y[tr])
            pred = mdl.predict(X[te])
            score = get_positive_scores(mdl, X[te])
            fold_metrics.append(compute_binary_metrics(y[te], pred, score))
            if f["repeat"] == 0:
                oof_pred[te] = pred
                oof_score[te] = score

        dt = time.perf_counter() - t0
        summary = aggregate_fold_metrics(fold_metrics)
        results[name] = {
            "runtime_sec": round(dt, 2),
            "summary": summary,
            "folds": fold_metrics,
        }
        safe_key = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "").replace("-", "_")
        oof_store[f"pred_{safe_key}"] = oof_pred
        oof_store[f"score_{safe_key}"] = oof_score

        print(
            f"{name:20s} | {dt:4.1f}s | "
            f"{summary['Sn']['mean']:6.3f} {summary['Sp']['mean']:6.3f} {summary['Acc']['mean']:6.3f} "
            f"{summary['NER']['mean']:6.3f} {summary['F1']['mean']:6.3f} | "
            f"{summary['MCC']['mean']:.3f}±{summary['MCC']['std']:.3f}    | "
            f"{summary['ROC_AUC']['mean']:.3f}±{summary['ROC_AUC']['std']:.3f}   | "
            f"{summary['PR_AUC']['mean']:7.3f}",
            flush=True,
        )

    # Paired Wilcoxon signed-rank tests: Extra Trees vs every other classifier across 25 folds
    main_mcc = [m["MCC"] for m in results["Extra Trees"]["folds"]]
    main_auc = [m["ROC_AUC"] for m in results["Extra Trees"]["folds"]]
    wilcoxon_vs_et = {}
    print("\n=== PAIRED WILCOXON TESTS (Extra Trees vs Baselines across 25 folds) ===", flush=True)
    for name in all_models:
        if name == "Extra Trees":
            continue
        other_mcc = [m["MCC"] for m in results[name]["folds"]]
        other_auc = [m["ROC_AUC"] for m in results[name]["folds"]]
        w_mcc = paired_wilcoxon_test(main_mcc, other_mcc)
        w_auc = paired_wilcoxon_test(main_auc, other_auc)
        wilcoxon_vs_et[name] = {"MCC": w_mcc, "ROC_AUC": w_auc}
        print(
            f"  ET vs {name:19s} | dMCC={w_mcc['mean_diff']:+.4f} (p={w_mcc['p_value']:.2e}) | "
            f"dAUC={w_auc['mean_diff']:+.4f} (p={w_auc['p_value']:.2e})",
            flush=True,
        )

    payload = {
        "n_samples": int(len(y)),
        "n_folds": len(folds),
        "models": results,
        "wilcoxon_extra_trees_vs_others": wilcoxon_vs_et,
    }
    with (METRICS_DIR / "exp4_model_benchmark.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    np.savez_compressed(METRICS_DIR / "exp4_oof_curves.npz", **oof_store)
    print("\nSaved exp4_model_benchmark.json and exp4_oof_curves.npz successfully.")


if __name__ == "__main__":
    main()
