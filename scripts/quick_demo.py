"""Quick live demo & reproducibility script (~15-20s):
  Part 1: Reproduces Extra Trees (main), Random Forest, and SVM-RBF directly across
          ALL 3 leakage-free axes (Stratified 5F, Species-Group 193, CD-HIT 40% 496).
  Part 2: Runs 100% HONEST blind prediction (excluding BOTH the target proteins AND their
          entire CD-HIT 40% homologous clusters from training!) on 8 iconic plant proteins
          (6 allergens incl. Ara h 2.02, Ara h 1, Mal d 1, Tri a 14, Gly m 5, Cor a 1 +
          2 same-species non-allergen controls), extracting 79 features LIVE from FASTA
          and outputting the 3-tier GMO screening decision (<40%, 40-70%, >70%).

Usage:
  .\.venv\Scripts\python.exe scripts\quick_demo.py
  .\.venv\Scripts\python.exe scripts\quick_demo.py --fasta path\to\custom.fasta
  .\.venv\Scripts\python.exe scripts\quick_demo.py --skip-cv   (only blind FASTA prediction, ~2s)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS, RANDOM_SEED
from src.evaluation import aggregate_fold_metrics, compute_binary_metrics
from src.feature_extractor import extract_features, read_fasta
from src.models import build_models, get_positive_scores

PROC = ROOT / "data" / "processed"

BLIND_DEMO_IDS = [
    ("POS_0560", "Ara h 2.02 (Dau phong · Prolamin)"),
    ("POS_0212", "Ara h 1    (Dau phong · Cupin)"),
    ("POS_0184", "Mal d 1    (Tao · PR-10)"),
    ("POS_1159", "Tri a 14   (Lua mi · LTP/Prolamin)"),
    ("POS_0037", "Gly m 5    (Dau nanh · Cupin)"),
    ("POS_0072", "Cor a 1    (Hat phi · PR-10)"),
    ("NEG_0010", "A0A445AGS0 (Dau phong · Khong di ung)"),
    ("NEG_0003", "P37821     (Tao · Khong di ung)"),
]


def risk_tier(prob: float) -> str:
    if prob < 0.40:
        return "MUC 1 (<40%): An toan so bo (Cho qua)"
    if prob <= 0.70:
        return "MUC 2 (40-70%): Can bien (Test nhanh in vitro)"
    return "MUC 3 (>70%): Nguy co cao (Canh bao manh)"


def run_3axes_benchmark(df: pd.DataFrame, splits: dict) -> None:
    X = df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    y = df["allergen_label"].to_numpy(dtype=int)

    regimes = [
        ("Stratified 5-Fold (1,398)", splits["stratified_5fold"]),
        ("Species-Group (193 loai)", splits["species_group_5fold"]),
        ("CD-HIT 40% (496 cum)", splits["homology40_5fold"]),
    ]
    model_names = ["Extra Trees", "Random Forest", "SVM-RBF"]

    print("=" * 92)
    print("PHAN 1: TAI LAP NHANH TREN CA 3 TRUC CHONG RO RI (1,398 MAU 100% FASTA · 400 CAY)")
    print("=" * 92)
    print(f"{'Mo hinh (79F)':16s} | {'5-Fold MCC/AUC':16s} | {'Species MCC/AUC':16s} | {'CD-HIT40 MCC/AUC/PR':22s} | {'Time':6s}")
    print("-" * 92)

    for mname in model_names:
        t0 = time.perf_counter()
        res = []
        for _, folds in regimes:
            fm = []
            for f in folds:
                tr, te = f["train"], f["test"]
                clf = build_models(RANDOM_SEED)[mname]
                clf.fit(X[tr], y[tr])
                sc = get_positive_scores(clf, X[te])
                yp = (sc >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(X[te])
                fm.append(compute_binary_metrics(y[te], yp, sc))
            res.append(aggregate_fold_metrics(fm))
        dt = time.perf_counter() - t0
        s5, sg, sh = res
        print(
            f"{mname:16s} | {s5['MCC']['mean']:.3f} / {s5['ROC_AUC']['mean']:.3f}    | "
            f"{sg['MCC']['mean']:.3f} / {sg['ROC_AUC']['mean']:.3f}    | "
            f"{sh['MCC']['mean']:.3f} / {sh['ROC_AUC']['mean']:.3f} / {sh['PR_AUC']['mean']:.3f}  | {dt:5.1f}s"
        )
    print()


def run_blind_demo(df: pd.DataFrame, fasta_map: dict[str, str]) -> None:
    print("=" * 98)
    print("PHAN 2: DU DOAN MU (BLIND TEST) — LOAI SACH MAU DEMO & TOAN BO CUM CD-HIT 40% KHOI TAP TRAIN")
    print("=" * 98)

    demo_ids = [sid for sid, _ in BLIND_DEMO_IDS]
    demo_df = df.set_index("sample_id").loc[demo_ids].reset_index()
    held_out_clusters = set(demo_df["cdhit40_cluster"].tolist())

    # Strictly exclude EVERY sample whose CD-HIT 40% cluster overlaps any demo protein!
    train_mask = ~df["cdhit40_cluster"].isin(held_out_clusters)
    train_df = df[train_mask].reset_index(drop=True)
    n_excluded = int((~train_mask).sum())

    print(
        f"-> Da loai {n_excluded} chuoi thuoc {len(held_out_clusters)} cum CD-HIT 40% khoi tap huan luyen "
        f"(con {len(train_df)} mau train: 0% dong dang >= 40% voi 8 mau demo!)\n"
    )

    cols = list(FEATURE_COLUMNS)
    et = build_models(RANDOM_SEED)["Extra Trees"]
    et.fit(train_df[cols].to_numpy(dtype=float), train_df["allergen_label"].to_numpy(dtype=int))

    print(f"{'Protein (Ngoai tap train <40%)':38s} | {'Nhan that':9s} | {'P(y=1)':7s} | {'Du doan (0.40)':14s} | {'Phan tang hanh dong'}")
    print("-" * 124)

    correct = 0
    for sid, nice_name in BLIND_DEMO_IDS:
        row = demo_df[demo_df["sample_id"] == sid].iloc[0]
        seq = fasta_map[sid]
        # Extract 79 features LIVE directly from raw FASTA string!
        feats = extract_features(seq)
        x_vec = np.array([[feats[c] for c in cols]], dtype=float)
        prob = float(et.predict_proba(x_vec)[0, 1])
        pred_040 = 1 if prob >= 0.40 else 0
        true_y = int(row["allergen_label"])
        ok = (pred_040 == true_y)
        correct += int(ok)
        mark = "OK" if ok else "SAI"
        lbl_true = "Di nguyen" if true_y == 1 else "Vo hai"
        lbl_pred = f"{'Di nguyen' if pred_040 == 1 else 'Vo hai'} [{mark}]"
        print(f"{nice_name:38s} | {lbl_true:9s} | {prob:6.3f}  | {lbl_pred:14s} | {risk_tier(prob)}")

    print("-" * 124)
    print(f"Ket qua du doan mu (ngưỡng loc tau = 0.40): {correct}/{len(BLIND_DEMO_IDS)} dung ({correct/len(BLIND_DEMO_IDS)*100:.1f}%)\n")


def run_custom_fasta(df: pd.DataFrame, fasta_path: Path) -> None:
    print("=" * 98)
    print(f"DU DOAN TRUC TIEP CHUOI FASTA TUY CHON: {fasta_path}")
    print("=" * 98)
    cols = list(FEATURE_COLUMNS)
    et = build_models(RANDOM_SEED)["Extra Trees"]
    et.fit(df[cols].to_numpy(dtype=float), df["allergen_label"].to_numpy(dtype=int))

    for header, seq in read_fasta(fasta_path):
        feats = extract_features(seq)
        x_vec = np.array([[feats[c] for c in cols]], dtype=float)
        prob = float(et.predict_proba(x_vec)[0, 1])
        print(f"  >{header[:52]:52s} | L={len(seq):4d} aa | P(y=1)={prob:.3f} | {risk_tier(prob)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick 3-axis benchmark & blind FASTA prediction demo.")
    parser.add_argument("--skip-cv", action="store_true", help="Skip 3-axis CV benchmark and run only blind FASTA demo (~2s).")
    parser.add_argument("--fasta", type=str, default=None, help="Optional path to custom FASTA file for live prediction.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    df = pd.read_csv(PROC / "dataset_compare2026_fasta.csv")
    splits = json.loads((PROC / "splits_compare2026.json").read_text(encoding="utf-8"))
    fasta_map = {hdr.split()[0]: seq for hdr, seq in read_fasta(PROC / "dataset_compare2026_for_cdhit40.fasta")}

    if not args.skip_cv:
        run_3axes_benchmark(df, splits)
    run_blind_demo(df, fasta_map)
    if args.fasta:
        run_custom_fasta(df, Path(args.fasta))
    print(f"Tong thoi gian chay quick_demo: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
