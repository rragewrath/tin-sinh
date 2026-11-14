"""Kiểm tra loader + audit trên workbook thật và các ca lỗi tổng hợp."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tin_sinh import AuditError, load_dataset, schema_checksum
from tin_sinh.data import EXPECTED_DATASET_SHA256, SHEET_NAME
from tin_sinh.schema import FEATURE_GROUPS, FEATURE_NAMES

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "dataset.xlsx"

needs_dataset = pytest.mark.skipif(not DATASET.exists(), reason="thiếu dataset.xlsx cục bộ")


# --- schema ---------------------------------------------------------------


def test_schema_has_79_ordered_unique_names():
    assert len(FEATURE_NAMES) == 79
    assert len(set(FEATURE_NAMES)) == 79
    assert FEATURE_NAMES[0] == "AAC1"
    assert FEATURE_NAMES[-1] == "RNG"


def test_hys_sits_between_groups_at_position_29():
    assert FEATURE_NAMES.index("HYS") == 28
    assert FEATURE_NAMES[27] == "HYD2"
    assert FEATURE_NAMES[29] == "RGR1"


def test_group_counts_match_design():
    counts: dict[str, int] = {}
    for group in FEATURE_GROUPS.values():
        counts[group] = counts.get(group, 0) + 1
    assert counts == {"TP": 33, "TGR": 36, "LH": 10}


def test_schema_checksum_is_stable():
    assert schema_checksum() == schema_checksum()
    assert len(schema_checksum()) == 64


# --- loader trên dữ liệu thật ---------------------------------------------


@needs_dataset
def test_loads_expected_shape_and_checksum():
    bundle = load_dataset(DATASET)
    assert bundle.dataset_sha256 == EXPECTED_DATASET_SHA256
    assert bundle.n_samples == 954
    assert bundle.n_features == 79
    assert bundle.X.dtype == np.float64
    assert bundle.y.dtype == np.int64
    assert np.isfinite(bundle.X).all()


@needs_dataset
def test_feature_order_matches_schema():
    bundle = load_dataset(DATASET)
    assert bundle.feature_names == FEATURE_NAMES


@needs_dataset
def test_labels_are_na_first_and_balanced():
    bundle = load_dataset(DATASET)
    assert set(np.unique(bundle.y)) == {0, 1}
    assert int((bundle.y == 0).sum()) == 477
    assert int((bundle.y == 1).sum()) == 477
    # na -> 0, a -> 1, không phải ngược lại
    assert bundle.y[bundle.sample_ids.index("na474_rice")] == 0
    assert bundle.y[bundle.sample_ids.index("a1_kiwi")] == 1


@needs_dataset
def test_sample_ids_unique_and_source_rows_track_excel():
    bundle = load_dataset(DATASET)
    assert len(set(bundle.sample_ids)) == 954
    assert bundle.source_rows[0] == 4
    assert bundle.source_rows[-1] == 957


@needs_dataset
def test_duplicate_vectors_are_grouped():
    bundle = load_dataset(DATASET)
    counts = pd.Series(bundle.duplicate_group_ids).value_counts()
    assert int((counts > 1).sum()) == 73
    assert int(counts[counts > 1].sum()) == 148
    assert bundle.audit_counts["n_conflicting_label_groups"] == 0
    # mỗi nhóm chỉ chứa một nhãn
    per_group = pd.Series(bundle.y).groupby(list(bundle.duplicate_group_ids)).nunique()
    assert bool((per_group <= 1).all())


@needs_dataset
def test_audit_summary_is_json_friendly():
    summary = load_dataset(DATASET).as_summary()
    assert summary["n_samples"] == 954
    assert summary["audit_counts"]["n_duplicate_groups"] == 73
    assert len(summary["feature_names"]) == 79


@needs_dataset
def test_rejects_changed_dataset_when_checksum_locked():
    with pytest.raises(AuditError) as excinfo:
        load_dataset(DATASET, expected_sha256="0" * 64)
    assert excinfo.value.code == "DATA_IO"


# --- các ca lỗi trên workbook tổng hợp -------------------------------------


def _write_workbook(tmp_path: Path, names: list[str], rows: list[list[float]], columns=None) -> Path:
    columns = list(columns or FEATURE_NAMES)
    frame = pd.DataFrame([row[: len(columns)] for row in rows], columns=columns)
    frame.insert(0, "names", names)
    frame.insert(0, "", list(range(1, len(names) + 1)))
    path = tmp_path / "dataset.xlsx"
    frame.to_excel(path, sheet_name=SHEET_NAME, index=False, header=True, startrow=2)
    return path


def _valid_rows(n: int) -> list[list[float]]:
    return [[float(10 * i + j) for j in range(79)] for i in range(n)]


def test_accepts_quoted_headers_and_drops_index_column(tmp_path):
    path = _write_workbook(
        tmp_path,
        ["a1_x", "na1_y"],
        _valid_rows(2),
        columns=[f"'{name}'" for name in FEATURE_NAMES],
    )
    bundle = load_dataset(path)
    assert bundle.feature_names == FEATURE_NAMES
    assert list(bundle.y) == [1, 0]


def test_rejects_swapped_feature_order(tmp_path):
    swapped = list(FEATURE_NAMES)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    path = _write_workbook(tmp_path, ["a1_x", "na1_y"], _valid_rows(2), columns=swapped)
    with pytest.raises(AuditError) as excinfo:
        load_dataset(path)
    assert excinfo.value.code == "SCHEMA_MISMATCH"


def test_rejects_missing_feature_column(tmp_path):
    path = _write_workbook(
        tmp_path, ["a1_x", "na1_y"], _valid_rows(2), columns=list(FEATURE_NAMES[:-1])
    )
    with pytest.raises(AuditError) as excinfo:
        load_dataset(path)
    assert excinfo.value.code == "SCHEMA_MISMATCH"


def test_rejects_unknown_label_prefix(tmp_path):
    path = _write_workbook(tmp_path, ["a1_x", "xyz"], _valid_rows(2))
    with pytest.raises(AuditError) as excinfo:
        load_dataset(path)
    assert excinfo.value.code == "INVALID_LABEL"


def test_rejects_duplicate_sample_ids(tmp_path):
    path = _write_workbook(tmp_path, ["a1_x", "a1_x"], _valid_rows(2))
    with pytest.raises(AuditError) as excinfo:
        load_dataset(path)
    assert excinfo.value.code == "DUPLICATE_ID"


def test_rejects_non_numeric_cell(tmp_path):
    rows = _valid_rows(2)
    rows[1][5] = None
    path = _write_workbook(tmp_path, ["a1_x", "na1_y"], rows)
    with pytest.raises(AuditError) as excinfo:
        load_dataset(path)
    assert excinfo.value.code == "NON_FINITE"

    rows = _valid_rows(2)
    path = _write_workbook(tmp_path, ["a1_x", "na1_y"], rows)
    frame = pd.read_excel(path, sheet_name=SHEET_NAME, header=2).astype(object)
    frame.iloc[1, 10] = "abc"  # cột 0 là index, 1 là names
    frame.to_excel(path, sheet_name=SHEET_NAME, index=False, header=True, startrow=2)
    with pytest.raises(AuditError) as excinfo:
        load_dataset(path)
    assert excinfo.value.code == "NON_NUMERIC"


def test_rejects_conflicting_labels_in_same_vector(tmp_path):
    rows = _valid_rows(2)
    rows[1] = list(rows[0])
    path = _write_workbook(tmp_path, ["a1_x", "na1_y"], rows)
    with pytest.raises(AuditError) as excinfo:
        load_dataset(path)
    assert excinfo.value.code == "CONFLICTING_LABELS"


def test_groups_identical_vectors_with_same_label(tmp_path):
    rows = _valid_rows(3)
    rows[2] = list(rows[1])
    path = _write_workbook(tmp_path, ["a1_x", "a2_y", "a3_z"], rows)
    bundle = load_dataset(path)
    assert bundle.duplicate_group_ids[1] == bundle.duplicate_group_ids[2]
    assert bundle.duplicate_group_ids[0] != bundle.duplicate_group_ids[1]
    assert bundle.audit_counts["n_rows_in_duplicate_groups"] == 2


def test_missing_file_reports_data_io(tmp_path):
    with pytest.raises(AuditError) as excinfo:
        load_dataset(tmp_path / "khong_ton_tai.xlsx")
    assert excinfo.value.code == "DATA_IO"
