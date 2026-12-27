"""Tests for config, data_loader, and 01_prepare_data reproducibility & anti-leakage (1,426 balanced)."""

import importlib.util
from pathlib import Path

import pandas as pd


def test_config_defines_paths_seed_and_feature_groups():
    from src import config

    assert config.RANDOM_SEED == 42
    assert len(config.FEATURE_COLUMNS) == 79
    assert len(config.COMPOSITION_COLS) == 33
    assert len(config.TGR_COLS) == 36
    assert len(config.AAINDEX_COLS) == 10
    union = set(config.COMPOSITION_COLS) | set(config.TGR_COLS) | set(config.AAINDEX_COLS)
    assert len(union) == 79
    assert union == set(config.FEATURE_COLUMNS)
    assert config.RAW_PAPER_XLSX == config.DATA_RAW_DIR / "paper_dataset.xlsx"
    assert config.RAW_ALLERTOP_POS == config.DATA_RAW_DIR / "allergens_dataset.fasta"
    assert config.RAW_ALLERTOP_NEG == config.DATA_RAW_DIR / "non-allergens_dataset.fasta"
    assert config.RAW_PLANT_ALLERGENS_CLEANED == config.DATA_RAW_DIR / "plant_allergens_cleaned.fasta"
    assert config.CLEAN_DATASET_CSV == config.DATA_PROCESSED_DIR / "dataset_1426.csv"


def test_load_raw_paper_dataset_contract():
    from src.config import FEATURE_COLUMNS
    from src.data_loader import load_raw_paper_dataset

    df = load_raw_paper_dataset()
    assert len(df) == 954
    assert df["allergen_label"].value_counts().to_dict() == {1: 477, 0: 477}
    assert all(c in df.columns for c in FEATURE_COLUMNS)
    assert df[list(FEATURE_COLUMNS)].isna().sum().sum() == 0


def test_load_clean_dataset_contract():
    from src.config import FEATURE_COLUMNS
    from src.data_loader import load_clean_dataset

    df = load_clean_dataset()
    assert len(df) == 1426
    # Exact 50/50 balanced labels!
    assert df["allergen_label"].value_counts().to_dict() == {1: 713, 0: 713}
    assert df["Ten_goc"].nunique() >= 100
    assert set(df["source"].unique()) == {"paper", "uniprot", "allertop", "plant_allergens_cleaned"}
    assert df["source"].value_counts().to_dict() == {
        "paper": 628,
        "allertop": 299,
        "plant_allergens_cleaned": 273,
        "uniprot": 226,
    }
    assert df[list(FEATURE_COLUMNS)].isna().sum().sum() == 0
    assert df.duplicated(subset=list(FEATURE_COLUMNS)).sum() == 0


def test_prepare_data_pipeline_reproduces_1426_and_generates_audit_and_splits(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("prepare_data", Path("scripts/01_prepare_data.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    summary = mod.prepare_all_data(output_dir=tmp_path)

    out_ds = tmp_path / "dataset_1426.csv"
    out_check = tmp_path / "checklist_1426.csv"
    out_log = tmp_path / "dropped_samples_log.csv"
    out_splits = tmp_path / "splits.json"
    out_fasta = tmp_path / "external_test_798.fasta"

    assert out_ds.is_file()
    assert out_check.is_file()
    assert out_log.is_file()
    assert out_splits.is_file()
    assert out_fasta.is_file()

    df_out = pd.read_csv(out_ds)
    assert len(df_out) == 1426
    assert df_out["allergen_label"].value_counts().to_dict() == {1: 713, 0: 713}

    df_chk = pd.read_csv(out_check)
    tot_row = df_chk[df_chk["Ten_goc"] == "TỔNG CỘNG"].iloc[0]
    assert int(tot_row["so_nhan_1"]) == 713
    assert int(tot_row["so_nhan_0"]) == 713
    assert int(tot_row["tong_cong"]) == 1426

    df_log = pd.read_csv(out_log)
    assert {"sample_id", "source", "allergen_label", "stage", "reason"}.issubset(df_log.columns)
    stages = set(df_log["stage"].unique())
    for expected_stage in (
        "paper_rgr_error",
        "paper_non_plant_or_anomaly",
        "paper_internal_duplicate",
        "uniprot_overlap_paper",
        "uniprot_label_noise_pos",
        "uniprot_label_noise_neg",
        "uniprot_non_plant_mushroom",
        "feature_space_cluster_95",
        "allertop_allergen_family_neg_screen",
        "pac_invalid_aa",
        "feature_space_cross_label_conflict",
    ):
        assert expected_stage in stages
    assert summary["final_rows"] == 1426

    from src.feature_extractor import read_fasta
    fasta_count = sum(1 for _ in read_fasta(out_fasta))
    assert fasta_count == 798


def test_splits_integrity_and_no_leakage():
    from src.data_loader import load_clean_dataset, load_splits

    df = load_clean_dataset()
    splits = load_splits()
    n = len(df)
    all_idx = set(range(n))

    rep_folds = splits["repeated_stratified_5x5"]
    assert len(rep_folds) == 25
    for fold in rep_folds:
        tr, te = set(fold["train"]), set(fold["test"])
        assert tr.isdisjoint(te)
        assert tr | te == all_idx

    grp_folds = splits["species_group_5fold"]
    assert len(grp_folds) == 5
    species = df["Ten_goc"].values
    for fold in grp_folds:
        tr, te = set(fold["train"]), set(fold["test"])
        assert tr.isdisjoint(te)
        assert tr | te == all_idx
        tr_sp = set(species[list(tr)])
        te_sp = set(species[list(te)])
        assert tr_sp.isdisjoint(te_sp), f"Species leakage detected: {tr_sp & te_sp}"

    ext = splits["external_paper_to_external"]
    tr, te = set(ext["train"]), set(ext["test"])
    assert tr.isdisjoint(te)
    assert tr | te == all_idx
    assert len(tr) == 628
    assert len(te) == 798
    assert set(df.iloc[list(tr)]["source"]) == {"paper"}
    assert set(df.iloc[list(te)]["source"]) == {"uniprot", "allertop", "plant_allergens_cleaned"}
