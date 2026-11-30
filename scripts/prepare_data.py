"""Prepare leak-free Dev (~80%) and sealed Holdout Test (~20%) datasets."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_raw_dataset, split_dev_holdout


def main() -> None:
    raw_path = PROJECT_ROOT / "dataset.xlsx"
    out_dir = PROJECT_ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, names, group_ids = load_raw_dataset(raw_path)
    dev_df, holdout_df = split_dev_holdout(X, y, names, group_ids, seed=42)

    dev_path = out_dir / "dev.csv"
    holdout_path = out_dir / "holdout_test.csv"
    summary_path = out_dir / "split_summary.json"

    dev_df.to_csv(dev_path, index=False)
    holdout_df.to_csv(holdout_path, index=False)

    summary = {
        "total_samples": int(len(X)),
        "total_features": int(X.shape[1]),
        "total_unique_groups": int(group_ids.nunique()),
        "dev_samples": int(len(dev_df)),
        "dev_pos_rate": round(float(dev_df["label"].mean()), 4),
        "dev_unique_groups": int(dev_df["group_id"].nunique()),
        "holdout_samples": int(len(holdout_df)),
        "holdout_pos_rate": round(float(holdout_df["label"].mean()), 4),
        "holdout_unique_groups": int(holdout_df["group_id"].nunique()),
        "group_overlap": int(len(set(dev_df["group_id"]) & set(holdout_df["group_id"]))),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
