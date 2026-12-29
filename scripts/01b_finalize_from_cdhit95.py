"""Step 01b: Parse real CD-HIT 95% .clstr on step1_candidates_for_cdhit95.fasta,
remove cross-label >=95% conflicts, perform genus- & length-matched 50/50 selection
of Swiss-Prot reviewed plant negatives, extract 79 features, and export:
  - data/processed/dataset_compare2026_fasta.csv
  - data/processed/dataset_compare2026_for_cdhit40.fasta
  - data/processed/checklist_compare2026.csv
  - data/processed/dropped_log_compare2026.csv
  - data/processed/splits_compare2026.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS, RANDOM_SEED
from src.feature_extractor import extract_features
from src.homology import parse_cdhit_clstr

PROC = ROOT / "data" / "processed"
CAND_FASTA = PROC / "step1_candidates_for_cdhit95.fasta"
CAND_META = PROC / "step1_candidates_meta.csv"


def load_fasta_dict(path: Path) -> dict[str, str]:
    seqs: dict[str, str] = {}
    for block in path.read_text(encoding="utf-8", errors="replace").strip().split(">")[1:]:
        lines = block.splitlines()
        sid = lines[0].strip().split()[0]
        seqs[sid] = "".join(l.strip() for l in lines[1:]).upper().rstrip("*")
    return seqs


def parse_clstr(clstr_path: Path) -> list[dict]:
    """Return list of clusters: {'cid': int, 'rep': str, 'members': list[str]}."""
    clusters: list[dict] = []
    cur_cid = -1
    cur_members: list[str] = []
    cur_rep: str | None = None
    id_re = re.compile(r">([^\.\s]+)")

    for raw in clstr_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">Cluster"):
            if cur_members:
                clusters.append({"cid": cur_cid, "rep": cur_rep or cur_members[0], "members": cur_members})
            cur_cid = int(line.split()[1])
            cur_members = []
            cur_rep = None
        else:
            m = id_re.search(line)
            if m:
                sid = m.group(1).strip()
                cur_members.append(sid)
                if line.endswith("*"):
                    cur_rep = sid
    if cur_members:
        clusters.append({"cid": cur_cid, "rep": cur_rep or cur_members[0], "members": cur_members})
    return clusters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clstr95",
        type=Path,
        default=PROC / "step1_cdhit95.fasta.clstr",
        help="Path to CD-HIT 95% .clstr file for step1_candidates_for_cdhit95.fasta",
    )
    parser.add_argument(
        "--clstr40",
        type=Path,
        default=PROC / "dataset_compare2026_cdhit40.fasta.clstr",
        help="Optional CD-HIT 40% .clstr file to attach cdhit40_cluster and homology40_5fold splits",
    )
    args = parser.parse_args()
    if not args.clstr95.is_file():
        raise FileNotFoundError(f"CD-HIT 95% .clstr file not found: {args.clstr95}")

    seqs = load_fasta_dict(CAND_FASTA)
    meta_df = pd.read_csv(CAND_META)
    meta = meta_df.set_index("cdhit_id").to_dict(orient="index")
    clusters = parse_clstr(args.clstr95)

    dropped_log: list[dict] = []
    pos_reps: list[str] = []
    neg_reps: list[str] = []
    cross_label_conflicts = 0

    for cl in clusters:
        members = [m for m in cl["members"] if m in meta]
        pos_m = [m for m in members if int(meta[m]["label"]) == 1]
        neg_m = [m for m in members if int(meta[m]["label"]) == 0]
        if pos_m and neg_m:
            cross_label_conflicts += len(neg_m)
            for nm in neg_m:
                dropped_log.append({"sample_id": nm, "stage": "cdhit95_cross_label_conflict", "reason": f"Cluster {cl['cid']} shares >=95% identity with positive {pos_m[0]}"})
            rep = cl["rep"] if cl["rep"] in pos_m else pos_m[0]
            pos_reps.append(rep)
            for pm in pos_m:
                if pm != rep:
                    dropped_log.append({"sample_id": pm, "stage": "cdhit95_redundant_pos", "reason": f"Redundant >=95% with {rep} in cluster {cl['cid']}"})
        elif pos_m:
            rep = cl["rep"] if cl["rep"] in pos_m else pos_m[0]
            pos_reps.append(rep)
            for pm in pos_m:
                if pm != rep:
                    dropped_log.append({"sample_id": pm, "stage": "cdhit95_redundant_pos", "reason": f"Redundant >=95% with {rep} in cluster {cl['cid']}"})
        elif neg_m:
            rep = cl["rep"] if cl["rep"] in neg_m else neg_m[0]
            neg_reps.append(rep)
            for nm in neg_m:
                if nm != rep:
                    dropped_log.append({"sample_id": nm, "stage": "cdhit95_redundant_neg", "reason": f"Redundant >=95% with {rep} in cluster {cl['cid']}"})

    n_pos = len(pos_reps)
    print(f"CD-HIT 95% parsed: {len(clusters)} clusters -> {n_pos} pos reps, {len(neg_reps)} neg reps, {cross_label_conflicts} cross-label negs dropped.")
    if len(neg_reps) < n_pos:
        raise RuntimeError(f"Not enough negative reps ({len(neg_reps)}) to balance {n_pos} positives!")

    # Length-matched + genus-prioritized 1-to-1 greedy matching (deterministic)
    pos_genus_freq = Counter(meta[p]["genus"] for p in pos_reps)
    # Process rarer positive genera first, tie-break by length then ID
    pos_order = sorted(pos_reps, key=lambda p: (pos_genus_freq[meta[p]["genus"]], int(meta[p]["length"]), p))
    available_negs = set(neg_reps)
    selected_negs: list[str] = []

    for pid in pos_order:
        p_len = int(meta[pid]["length"])
        p_log = math.log(p_len)
        p_gen = meta[pid]["genus"]
        best_nid = None
        best_cost = float("inf")
        for nid in sorted(available_negs):
            n_len = int(meta[nid]["length"])
            len_diff = abs(math.log(n_len) - p_log)
            # Soft genus bonus (-0.12) while still strictly enforcing tight length matching
            genus_bonus = -0.12 if meta[nid]["genus"] == p_gen else 0.0
            cost = len_diff + genus_bonus
            if cost < best_cost:
                best_cost = cost
                best_nid = nid
        assert best_nid is not None
        available_negs.remove(best_nid)
        selected_negs.append(best_nid)

    for unused in sorted(available_negs):
        dropped_log.append({"sample_id": unused, "stage": "length_matched_50_50_cap", "reason": f"Exact 50/50 balance ({n_pos}/{n_pos}) already reached"})

    selected_ids = sorted(pos_reps) + sorted(selected_negs)
    pos_lens = [int(meta[i]["length"]) for i in pos_reps]
    neg_lens = [int(meta[i]["length"]) for i in selected_negs]
    u_stat, u_p = mannwhitneyu(pos_lens, neg_lens, alternative="two-sided")
    print(f"Length matching check:")
    print(f"  Pos ({n_pos}): median={np.median(pos_lens):.0f} aa, IQR={np.percentile(pos_lens,25):.0f}-{np.percentile(pos_lens,75):.0f}")
    print(f"  Neg ({len(selected_negs)}): median={np.median(neg_lens):.0f} aa, IQR={np.percentile(neg_lens,25):.0f}-{np.percentile(neg_lens,75):.0f}")
    print(f"  Mann-Whitney U p-value = {u_p:.4f}")

    # Extract 79 features for every selected sequence
    records = []
    for sid in selected_ids:
        m = meta[sid]
        seq = seqs[sid]
        feats = extract_features(seq)
        row = {
            "sample_id": sid,
            "orig_id": m["orig_id"],
            "species": m["species"],
            "genus": m["genus"],
            "allergen_family": m["allergen_family"],
            "iuis_name": m["iuis_name"] if pd.notna(m["iuis_name"]) else "",
            "length": int(m["length"]),
            "source": m["source"],
            "allergen_label": int(m["label"]),
        }
        for col in FEATURE_COLUMNS:
            row[col] = feats[col]
        records.append(row)

    out_df = pd.DataFrame(records)
    assert out_df[list(FEATURE_COLUMNS)].isna().sum().sum() == 0, "NaNs found in features!"

    # Optionally attach CD-HIT 40% cluster IDs if .clstr40 exists
    hom_folds = None
    n_cdhit40_clusters = None
    n_cdhit40_mixed = None
    if args.clstr40 and args.clstr40.is_file():
        cluster_ids, _ = parse_cdhit_clstr(args.clstr40, out_df["sample_id"].tolist())
        out_df["cdhit40_cluster"] = cluster_ids
        n_cdhit40_clusters = int(out_df["cdhit40_cluster"].nunique())
        lbl_per_cl = out_df.groupby("cdhit40_cluster")["allergen_label"].nunique()
        n_cdhit40_mixed = int((lbl_per_cl > 1).sum())
        hom_sgkf = StratifiedGroupKFold(n_splits=5)
        hom_folds = [
            {"train": tr.tolist(), "test": te.tolist()}
            for tr, te in hom_sgkf.split(
                np.zeros(len(out_df)),
                out_df["allergen_label"].to_numpy(),
                out_df["cdhit40_cluster"].to_numpy(),
            )
        ]

    out_csv = PROC / "dataset_compare2026_fasta.csv"
    out_df.to_csv(out_csv, index=False)

    # Export clean FASTA for CD-HIT 40% (100% of final balanced dataset!)
    out_fasta = PROC / "dataset_compare2026_for_cdhit40.fasta"
    with out_fasta.open("w", encoding="utf-8", newline="\n") as fh:
        for sid in selected_ids:
            fh.write(f">{sid}\n")
            seq = seqs[sid]
            for j in range(0, len(seq), 60):
                fh.write(seq[j : j + 60] + "\n")

    # Export checklist & dropped audit log
    chk = (
        out_df.groupby(["species", "allergen_label"]).size().unstack(fill_value=0)
        .rename(columns={0: "non_allergen", 1: "allergen"})
    )
    chk["total"] = chk["allergen"] + chk["non_allergen"]
    chk = chk.sort_values("total", ascending=False).reset_index()
    chk.to_csv(PROC / "checklist_compare2026.csv", index=False)
    pd.DataFrame(dropped_log).to_csv(PROC / "dropped_log_compare2026.csv", index=False)

    # Deterministic splits (Repeated 5x5 Stratified + Species-Group 5-Fold)
    y = out_df["allergen_label"].to_numpy()
    species_groups = out_df["species"].to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_SEED)
    rep_folds = [{"train": tr.tolist(), "test": te.tolist()} for tr, te in rskf.split(np.zeros(len(y)), y)]
    sgkf = StratifiedGroupKFold(n_splits=5)
    sp_folds = [{"train": tr.tolist(), "test": te.tolist()} for tr, te in sgkf.split(np.zeros(len(y)), y, species_groups)]

    splits = {
        "n_samples": int(len(out_df)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "n_species": int(out_df["species"].nunique()),
        "n_genera": int(out_df["genus"].nunique()),
        "length_mwu_p": float(u_p),
        "stratified_5fold": rep_folds[:5],
        "repeated_stratified_5x5": rep_folds,
        "species_group_5fold": sp_folds,
    }
    if hom_folds is not None:
        splits["n_cdhit40_clusters"] = n_cdhit40_clusters
        splits["n_cdhit40_mixed_clusters"] = n_cdhit40_mixed
        splits["homology40_5fold"] = hom_folds
    (PROC / "splits_compare2026.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    print(f"\nFINALIZED 100% FASTA BALANCED DATASET:")
    print(f"  CSV   -> {out_csv} ({len(out_df)} rows: {n_pos} pos / {n_pos} neg)")
    print(f"  FASTA -> {out_fasta} (ready for CD-HIT 40%)")
    print(f"  Species: {out_df['species'].nunique()} | Genera: {out_df['genus'].nunique()}")
    print(f"  Shared genera between Pos & Neg: {len(set(out_df[out_df['allergen_label']==1]['genus']) & set(out_df[out_df['allergen_label']==0]['genus']))}")


if __name__ == "__main__":
    main()
