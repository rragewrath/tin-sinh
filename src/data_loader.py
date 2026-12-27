"""Data loading and contract verification utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    CLEAN_DATASET_CSV,
    FEATURE_COLUMNS,
    RAW_PAPER_XLSX,
    SPLITS_JSON,
)

_PAPER_NAME_RE = re.compile(r"^(?:a|na)\d+")


def infer_source(name: str) -> str:
    """Return 'paper', 'allertop', 'plant_allergens_cleaned', or 'uniprot' from sample ID."""
    token = str(name).strip()
    if token.startswith("allertop_"):
        return "allertop"
    if token.startswith("pac_"):
        return "plant_allergens_cleaned"
    return "paper" if _PAPER_NAME_RE.match(token) else "uniprot"


def load_raw_paper_dataset(path: str | Path = RAW_PAPER_XLSX) -> pd.DataFrame:
    """Load the original 954-row Nedyalkova et al. (2023) Table S1 workbook."""
    xlsx_path = Path(path)
    if not xlsx_path.is_file():
        raise FileNotFoundError(f"Paper dataset workbook not found: {xlsx_path}")

    df_raw = pd.read_excel(xlsx_path, sheet_name="S1-TableS1")
    headers = [str(h).strip().strip("'") for h in df_raw.iloc[1].tolist()]
    headers[0] = "row_num"
    df = df_raw.iloc[2:].copy()
    df.columns = headers
    df = df[df["names"].notna()].reset_index(drop=True)

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature column(s) in workbook: {missing}")

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    df["allergen_label"] = df["names"].apply(lambda x: 0 if str(x).strip().startswith("na") else 1)
    ordered = ["names", "allergen_label", *FEATURE_COLUMNS]
    return df[ordered].copy()


def load_clean_dataset(path: str | Path = CLEAN_DATASET_CSV) -> pd.DataFrame:
    """Load the cleaned 854-row dataset and verify its numeric & schema contract."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Clean dataset CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = ["names", "Ten_goc", "allergen_label", *FEATURE_COLUMNS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Clean dataset missing required column(s): {missing}")

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")
    df["allergen_label"] = df["allergen_label"].astype(int)

    if df[list(FEATURE_COLUMNS)].isna().any().any():
        raise ValueError("Clean dataset contains NaN values in feature columns")

    if "source" not in df.columns:
        df["source"] = df["names"].map(infer_source)
    return df[["names", "Ten_goc", "source", "allergen_label", *FEATURE_COLUMNS]].copy()


def load_splits(path: str | Path = SPLITS_JSON) -> dict[str, Any]:
    """Load deterministic cross-validation and external evaluation splits."""
    splits_path = Path(path)
    if not splits_path.is_file():
        raise FileNotFoundError(
            f"Splits file not found: {splits_path}. Run `python scripts/01_prepare_data.py` first."
        )
    with splits_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
