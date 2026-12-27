"""Contract & scientific integrity tests for the 100% FASTA COMPARE-2026 + Swiss-Prot dataset."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

from src.config import FEATURE_COLUMNS

PROC = Path(__file__).resolve().parent.parent / "data" / "processed"


def test_compare2026_dataset_schema_and_balance() -> None:
    df = pd.read_csv(PROC / "dataset_compare2026_fasta.csv")
    assert len(df) == 1398
    assert int((df["allergen_label"] == 1).sum()) == 699
    assert int((df["allergen_label"] == 0).sum()) == 699
    assert df[list(FEATURE_COLUMNS)].isna().sum().sum() == 0
    assert df["sample_id"].nunique() == 1398
    assert df["cdhit40_cluster"].notna().all()


def test_compare2026_no_length_confounding() -> None:
    df = pd.read_csv(PROC / "dataset_compare2026_fasta.csv")
    pos_len = df.loc[df["allergen_label"] == 1, "length"].to_numpy()
    neg_len = df.loc[df["allergen_label"] == 0, "length"].to_numpy()
    _, p_val = mannwhitneyu(pos_len, neg_len, alternative="two-sided")
    assert p_val > 0.05, f"Length confounding detected: Mann-Whitney U p={p_val:.4f}"


def test_compare2026_zero_homology40_and_species_leakage() -> None:
    df = pd.read_csv(PROC / "dataset_compare2026_fasta.csv")
    splits = json.loads((PROC / "splits_compare2026.json").read_text(encoding="utf-8"))

    # Zero CD-HIT 40% cluster overlap across all 5 homology folds
    for fold in splits["homology40_5fold"]:
        tr_c = set(df.iloc[fold["train"]]["cdhit40_cluster"])
        te_c = set(df.iloc[fold["test"]]["cdhit40_cluster"])
        assert tr_c.isdisjoint(te_c), "CD-HIT 40% cluster leakage detected!"

    # Zero species overlap across all 5 species-group folds
    for fold in splits["species_group_5fold"]:
        tr_s = set(df.iloc[fold["train"]]["species"])
        te_s = set(df.iloc[fold["test"]]["species"])
        assert tr_s.isdisjoint(te_s), "Species-group leakage detected!"
