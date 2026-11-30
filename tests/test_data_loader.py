from pathlib import Path
import pandas as pd
import pytest

from src.data_loader import load_raw_dataset, split_dev_holdout

DATA_PATH = Path("dataset.xlsx")


def test_load_raw_dataset_shape_and_labels():
    X, y, names, group_ids = load_raw_dataset(DATA_PATH)
    assert X.shape == (954, 79)
    assert X.isna().sum().sum() == 0
    assert (y == 1).sum() == 477
    assert (y == 0).sum() == 477
    assert len(names) == 954
    assert all(not c.startswith("'") and not c.endswith("'") for c in X.columns)


def test_duplicate_group_ids_count():
    X, y, _, group_ids = load_raw_dataset(DATA_PATH)
    counts = group_ids.value_counts()
    dup_clusters = counts[counts > 1]
    assert len(dup_clusters) == 73
    assert dup_clusters.sum() == 148
    df_check = pd.DataFrame({"group": group_ids, "y": y})
    assert (df_check.groupby("group")["y"].nunique() == 1).all()


def test_load_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_raw_dataset("non_existent.xlsx")


def test_split_dev_holdout_no_group_leakage_and_stratified():
    X, y, names, group_ids = load_raw_dataset(DATA_PATH)
    dev_df, holdout_df = split_dev_holdout(X, y, names, group_ids, seed=42)
    assert len(dev_df) + len(holdout_df) == 954
    assert 755 <= len(dev_df) <= 770
    assert 184 <= len(holdout_df) <= 199
    assert set(dev_df["group_id"]).isdisjoint(set(holdout_df["group_id"]))
    assert 0.48 <= dev_df["label"].mean() <= 0.52
    assert 0.48 <= holdout_df["label"].mean() <= 0.52

