"""Kiểm tra CLI ``python -m tin_sinh data``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tin_sinh.__main__ import main

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "dataset.xlsx"

needs_dataset = pytest.mark.skipif(not DATASET.exists(), reason="thiếu dataset.xlsx cục bộ")


@needs_dataset
def test_data_command_prints_summary(capsys):
    assert main(["data", "--dataset", str(DATASET), "--lock"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["n_samples"] == 954
    assert len(payload["feature_names"]) == 79


def test_missing_dataset_exits_2_with_json_error(capsys, tmp_path):
    assert main(["data", "--dataset", str(tmp_path / "vang_mat.xlsx")]) == 2
    error = json.loads(capsys.readouterr().err)
    assert error["ok"] is False
    assert error["error"]["code"] == "DATA_IO"
