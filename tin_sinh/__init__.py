"""Tin Sinh: chọn đặc trưng cho SVM dự đoán dị nguyên thực vật."""

from .data import DatasetBundle, load_dataset
from .errors import AuditError, TinSinhError
from .schema import FEATURE_GROUPS, FEATURE_NAMES, SCHEMA_VERSION, schema_checksum
from .split import SplitError, SplitPlan, build_split_plan, grouped_folds

__all__ = [
    "AuditError",
    "DatasetBundle",
    "FEATURE_GROUPS",
    "FEATURE_NAMES",
    "SCHEMA_VERSION",
    "SplitError",
    "SplitPlan",
    "TinSinhError",
    "build_split_plan",
    "grouped_folds",
    "load_dataset",
    "schema_checksum",
]

__version__ = "0.1.0"
