"""Đọc và audit ``dataset.xlsx`` theo hợp đồng dữ liệu của Tin Sinh.

Module này gộp bước audit vào loader thay vì tách một CLI/artifact riêng:
mọi kiểm tra mang tính quyết định đều raise ``AuditError`` trước khi trả
``DatasetBundle``, nên không thể vô tình fit trên dữ liệu sai.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import AuditError
from .schema import FEATURE_NAMES, SCHEMA_VERSION, schema_checksum

DEFAULT_DATASET_PATH = Path("dataset.xlsx")
SHEET_NAME = "S1-TableS1"
HEADER_ROW = 2  # 0-based: dòng 3 của Excel
FIRST_DATA_ROW = 4  # dòng Excel của bản ghi đầu tiên
NAME_COLUMN = "names"

#: Tiền tố ``na`` phải được kiểm tra trước ``a``. Chỉ nhận tiền tố đứng trước
#: chữ số hoặc dấu gạch dưới để tên như ``abc`` không bị nhận nhầm là lớp 1.
_LABEL_PATTERN = re.compile(r"^(na|a)(?=\d|_)")
_LABEL_BY_PREFIX = {"na": 0, "a": 1}

#: Nhãn của dataset hiện tại; lệch số lượng là dấu hiệu đổi dữ liệu.
EXPECTED_DATASET_SHA256 = "4353f06e37cc595904c8feb9258a68d65a24f1475f0b02ef4a83f77863d8d20f"


@dataclass(frozen=True)
class DatasetBundle:
    """Bảng đặc trưng đã audit; mọi mảng cùng thứ tự hàng nguồn."""

    X: np.ndarray  # float64 [n, 79]
    y: np.ndarray  # int64 [n], thuộc {0, 1}
    sample_ids: tuple[str, ...]  # tên cột B, duy nhất
    source_rows: tuple[int, ...]  # dòng Excel gốc
    feature_names: tuple[str, ...]  # khớp schema
    duplicate_group_ids: tuple[str, ...]  # nhóm vector trùng, ổn định
    schema_version: str
    schema_checksum: str
    dataset_sha256: str
    audit_counts: dict[str, int]

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    def as_summary(self) -> dict[str, object]:
        """Thông tin gọn để ghi log/manifest; không chứa dữ liệu mẫu."""
        return {
            "dataset_sha256": self.dataset_sha256,
            "schema_version": self.schema_version,
            "schema_checksum": self.schema_checksum,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "feature_names": list(self.feature_names),
            "audit_counts": dict(self.audit_counts),
        }


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_header(raw: object) -> str:
    """Bóc đúng một cặp nháy đơn bao ngoài mà workbook dùng: ``'AAC1'`` -> ``AAC1``."""
    name = str(raw).strip()
    if len(name) >= 2 and name.startswith("'") and name.endswith("'"):
        name = name[1:-1]
    return name


def _read_frame(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_excel(path, sheet_name=SHEET_NAME, header=HEADER_ROW)
    except FileNotFoundError as exc:
        raise AuditError("DATA_IO", "không tìm thấy file dataset", path=str(path)) from exc
    except (ValueError, OSError) as exc:
        raise AuditError("DATA_IO", "không đọc được workbook/sheet", path=str(path)) from exc

    if frame.shape[1] < 2:
        raise AuditError("SCHEMA_MISMATCH", "workbook thiếu cột tên/đặc trưng")

    # Cột A chỉ là số thứ tự, không phải đặc trưng; bỏ theo vị trí.
    frame = frame.iloc[:, 1:]
    frame.attrs["raw_headers"] = [str(col) for col in frame.columns]
    frame.columns = [_normalize_header(col) for col in frame.columns]
    return frame


def _check_header(columns: list[str], raw_columns: list[str]) -> None:
    if columns[0] != NAME_COLUMN:
        raise AuditError(
            "SCHEMA_MISMATCH",
            f"cột B phải là '{NAME_COLUMN}'",
            found=columns[0],
        )

    features = columns[1:]
    if len(features) != len(FEATURE_NAMES):
        raise AuditError(
            "SCHEMA_MISMATCH",
            "số cột đặc trưng không đúng",
            expected=len(FEATURE_NAMES),
            found=len(features),
        )

    for index, (found, expected) in enumerate(zip(features, FEATURE_NAMES), start=1):
        if found != expected:
            raise AuditError(
                "SCHEMA_MISMATCH",
                f"cột đặc trưng thứ {index} sai thứ tự hoặc sai tên",
                position=index,
                expected=expected,
                found=found,
                raw_header=raw_columns[index],
            )


def _parse_labels(names: pd.Series) -> np.ndarray:
    labels = np.empty(len(names), dtype=np.int64)
    for position, name in enumerate(names):
        prefix = _LABEL_PATTERN.match(name)
        if prefix is None:
            raise AuditError(
                "INVALID_LABEL",
                "tên mẫu không có tiền tố 'na' hoặc 'a' hợp lệ",
                row=FIRST_DATA_ROW + position,
                sample_prefix=name[:3],
            )
        labels[position] = _LABEL_BY_PREFIX[prefix.group(1)]
    return labels


def _parse_features(frame: pd.DataFrame) -> np.ndarray:
    raw = frame.loc[:, list(FEATURE_NAMES)]

    missing = raw.isna()
    if bool(missing.to_numpy().any()):
        row, column = np.argwhere(missing.to_numpy())[0]
        raise AuditError(
            "NON_FINITE",
            "có ô đặc trưng bị thiếu giá trị",
            row=FIRST_DATA_ROW + int(row),
            column=str(column),
            count=int(missing.to_numpy().sum()),
        )

    numeric = raw.apply(pd.to_numeric, errors="coerce")
    bad = numeric.isna().to_numpy()
    if bool(bad.any()):
        row, column = np.argwhere(bad)[0]
        raise AuditError(
            "NON_NUMERIC",
            "có ô đặc trưng không phải số hợp lệ",
            row=FIRST_DATA_ROW + int(row),
            column=str(column),
            count=int(bad.sum()),
        )

    values = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        row, column = np.argwhere(~np.isfinite(values))[0]
        raise AuditError(
            "NON_FINITE",
            "có giá trị NaN/Inf trong đặc trưng",
            row=FIRST_DATA_ROW + int(row),
            column=str(column),
        )
    return values


def _check_sample_ids(sample_ids: pd.Series) -> None:
    if bool(sample_ids.eq("").any()):
        row = int(np.flatnonzero(sample_ids.eq("").to_numpy())[0])
        raise AuditError(
            "INVALID_LABEL",
            "tên mẫu bị rỗng nên không xác định được nhãn",
            row=FIRST_DATA_ROW + row,
        )

    duplicated = sample_ids[sample_ids.duplicated()].unique()
    if len(duplicated) > 0:
        raise AuditError(
            "DUPLICATE_ID",
            "tên mẫu bị lặp",
            count=int(len(duplicated)),
            example=str(duplicated[0]),
        )


def _group_duplicates(X: np.ndarray, y: np.ndarray, sample_ids: tuple[str, ...]) -> tuple[str, ...]:
    """Gán group ID cho vector trùng chính xác trên đủ 79 số (không làm tròn)."""
    _, inverse = np.unique(X, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)

    conflicts = pd.Series(y).groupby(inverse).nunique()
    conflicting = conflicts[conflicts > 1]
    if len(conflicting) > 0:
        group = int(conflicting.index[0])
        members = [sample_ids[i] for i in np.flatnonzero(inverse == group)]
        raise AuditError(
            "CONFLICTING_LABELS",
            "cùng một vector nhưng khác nhãn; cần xử lý thủ công, không tự xóa",
            group=group,
            members=members[:5],
            count=int(len(conflicting)),
        )

    return tuple(f"g{group:04d}" for group in inverse)


def load_dataset(
    path: str | Path = DEFAULT_DATASET_PATH,
    *,
    expected_sha256: str | None = None,
    expected_schema_checksum: str | None = None,
) -> DatasetBundle:
    """Đọc, audit và trả ``DatasetBundle``; raise ``AuditError`` nếu không đạt."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise AuditError("DATA_IO", "không tìm thấy file dataset", path=str(dataset_path))
    digest = file_sha256(dataset_path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise AuditError(
            "DATA_IO",
            "SHA-256 workbook không khớp giá trị đã khóa",
            expected=expected_sha256,
            found=digest,
        )

    frame = _read_frame(dataset_path)
    raw_columns: list[str] = frame.attrs["raw_headers"]
    columns = list(frame.columns)
    _check_header(columns, raw_columns)

    names = frame[NAME_COLUMN].astype(str).str.strip()
    _check_sample_ids(names)
    sample_ids = tuple(names.tolist())

    y = _parse_labels(names)
    X = _parse_features(frame)
    group_ids = _group_duplicates(X, y, sample_ids)

    checksum = schema_checksum()
    if expected_schema_checksum is not None and checksum != expected_schema_checksum:
        raise AuditError(
            "SCHEMA_MISMATCH",
            "schema checksum không khớp giá trị đã khóa",
            expected=expected_schema_checksum,
            found=checksum,
        )

    unique_groups, counts = np.unique(group_ids, return_counts=True)
    duplicate_rows = int(counts[counts > 1].sum())
    constant_columns = int((X.min(axis=0) == X.max(axis=0)).sum()) if len(X) else 0
    class_counts = np.bincount(y, minlength=2)

    return DatasetBundle(
        X=X,
        y=y,
        sample_ids=sample_ids,
        source_rows=tuple(FIRST_DATA_ROW + i for i in range(len(sample_ids))),
        feature_names=FEATURE_NAMES,
        duplicate_group_ids=group_ids,
        schema_version=SCHEMA_VERSION,
        schema_checksum=checksum,
        dataset_sha256=digest,
        audit_counts={
            "n_samples": len(sample_ids),
            "n_features": int(X.shape[1]),
            "n_non_allergen": int(class_counts[0]),
            "n_allergen": int(class_counts[1]),
            "n_groups": int(len(unique_groups)),
            "n_duplicate_groups": int((counts > 1).sum()),
            "n_rows_in_duplicate_groups": duplicate_rows,
            "n_conflicting_label_groups": 0,
            "n_constant_columns": constant_columns,
        },
    )
