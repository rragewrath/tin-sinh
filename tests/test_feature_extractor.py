"""Tests for src.feature_extractor aligned with Table S1 and UniProt CSV."""

from pathlib import Path
import pandas as pd
import pytest

from src.feature_extractor import (
    FEATURE_COLUMNS,
    extract_features,
    read_fasta,
)


def test_feature_count_and_column_order():
    feats = extract_features("ACDEFGHIKLMNPQRSTVWY")
    assert len(FEATURE_COLUMNS) == 79
    assert tuple(feats.keys()) == FEATURE_COLUMNS
    # Equal frequency for all 20 standard amino acids
    assert pytest.approx(sum(feats[f"AAC{i}"] for i in range(1, 21)), abs=1e-12) == 1.0
    assert pytest.approx(feats["HYD1"] + feats["HYD2"], abs=1e-12) == 1.0
    assert pytest.approx(sum(feats[f"ELC{i}"] for i in range(1, 7)), abs=1e-12) == 1.0


def test_rgr4_excludes_valine_and_matches_paper_table():
    # Sequence with only V: belongs to RGR1 (ALIV), NOT RGR4 (CNQST)
    feats = extract_features("VVVV")
    assert feats["RGR1"] == pytest.approx(1.0)
    assert feats["RGR4"] == pytest.approx(0.0)


def test_tgr5_is_epsilon_to_alpha():
    # epsilon={I,L,M,V}, alpha={K,H,R}; sequence "IK" has single pair (epsilon, alpha) -> TGR5 = 1.0
    feats = extract_features("IK")
    assert feats["TGR5"] == pytest.approx(1.0)
    assert sum(v for k, v in feats.items() if k.startswith("TGR")) == pytest.approx(1.0)


def test_asa1_includes_glycine():
    feats = extract_features("G")
    assert feats["ASA1"] == pytest.approx(52.6)
    assert feats["ASA2"] == pytest.approx(0.0)


def test_strips_terminal_stop_and_rejects_invalid_residues():
    feats_a = extract_features("ACDE*")
    feats_b = extract_features("ACDE")
    assert feats_a == feats_b
    with pytest.raises(ValueError, match="unsupported residue"):
        extract_features("ACDEX")


def test_parity_with_uniprot_model_input_csv():
    fasta_path = Path("data/raw/all_species_balanced_positive.fasta")
    csv_path = Path("data/raw/all_species_model_input.csv")
    df_csv = pd.read_csv(csv_path).set_index("accession")

    checked = 0
    for header, seq in read_fasta(fasta_path):
        parts = header.split("|")
        if len(parts) >= 2 and parts[0] in ("sp", "tr") and parts[1] in df_csv.index:
            acc = parts[1]
            feats = extract_features(seq)
            row = df_csv.loc[acc]
            max_diff = max(abs(feats[c] - float(row[c])) for c in FEATURE_COLUMNS)
            assert max_diff < 1e-8, f"Mismatch on {acc}: max_diff={max_diff}"
            checked += 1
            if checked >= 5:
                break
    assert checked == 5
