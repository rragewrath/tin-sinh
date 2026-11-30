"""Dataset loading and leak-free Dev/Holdout splitting utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _infer_label(protein_name: str) -> int:
    """Infer binary allergenicity label from sample name prefix."""
    normalized = protein_name.strip().lower()
    if normalized.startswith("na"):
        return 0
    if normalized.startswith("a"):
        return 1
    raise ValueError(f"Unrecognized protein name prefix for label inference: {protein_name!r}")


def load_raw_dataset(
    xlsx_path: str | Path,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load dataset.xlsx and return (X, y, names, group_ids)."""
    path = Path(xlsx_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_excel(path, sheet_name="S1-TableS1", skiprows=2)
    df.columns = [str(col).strip().strip("'") for col in df.columns]

    if "names" not in df.columns:
        raise ValueError("Expected 'names' column in sheet 'S1-TableS1' after skipping 2 rows.")

    names_idx = list(df.columns).index("names")
    feature_cols = list(df.columns[names_idx + 1 :])
    if len(feature_cols) != 79:
        raise ValueError(f"Expected 79 feature columns after 'names', found {len(feature_cols)}.")

    names = df["names"].astype(str).str.strip()
    names.name = "name"

    y = pd.Series([_infer_label(n) for n in names], index=df.index, name="label", dtype="int64")
    X = df[feature_cols].astype("float64")

    hashes = pd.util.hash_pandas_object(X.round(10), index=False)
    codes, _ = pd.factorize(hashes, sort=False)
    group_ids = pd.Series(codes, index=df.index, name="group_id", dtype="int64")

    return X, y, names, group_ids


def split_dev_holdout(
    X: pd.DataFrame,
    y: pd.Series,
    names: pd.Series,
    group_ids: pd.Series,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset into ~80% Dev and ~20% Holdout Test grouped by duplicate_group_id."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    dev_idx, holdout_idx = next(sgkf.split(X, y, groups=group_ids))

    full_df = pd.concat([names.reset_index(drop=True), y.reset_index(drop=True), group_ids.reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    dev_df = full_df.iloc[dev_idx].reset_index(drop=True)
    holdout_df = full_df.iloc[holdout_idx].reset_index(drop=True)
    return dev_df, holdout_df

