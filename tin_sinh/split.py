"""Chia dữ liệu theo nhóm vector trùng và đông lạnh manifest cho mọi tầng CV.

Cấu trúc 4 tầng theo protocol:

    root     : 954 mẫu        -> 1 phép chia: train = development, val = test
    dev      : development    -> 5 outer folds
    outer/i  : outer train    -> 3 inner folds
    inner/i/j: inner train    -> 3 wrapper folds (chỉ SFS/SFFS dùng)

Mọi tầng dùng ``StratifiedGroupKFold`` với ``groups = duplicate_group_ids`` để
nhóm vector trùng không bao giờ nằm hai phía. Vi phạm bất biến nào cũng raise
``SplitError('SPLIT_INFEASIBLE')`` chứ không tự giảm số fold.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .data import DatasetBundle
from .errors import TinSinhError

SPLITTER_NAME = "StratifiedGroupKFold"
GROUP_RULE = "exact-vector-79d-v1"
MANIFEST_VERSION = "1"

DEFAULT_SEED = 42
DEFAULT_FOLDS = {"holdout": 5, "outer": 5, "inner": 3, "wrapper": 3}


class SplitError(TinSinhError):
    """Không chia được dữ liệu theo nhóm/lớp với cấu hình fold đã khóa."""


@dataclass(frozen=True)
class Fold:
    """Một phép chia; ``train``/``val`` là index **cục bộ** trong scope chứa nó."""

    index: int
    seed: int
    train: np.ndarray
    val: np.ndarray

    @property
    def n_train(self) -> int:
        return int(self.train.size)

    @property
    def n_val(self) -> int:
        return int(self.val.size)


@dataclass(frozen=True)
class Scope:
    """Một tập mẫu (index toàn cục) và các fold được cắt bên trong nó."""

    scope_id: str
    kind: str  # root | dev | outer | inner
    parent_id: str | None
    indices: np.ndarray
    folds: tuple[Fold, ...] = ()


@dataclass(frozen=True)
class SplitPlan:
    """Manifest chia dữ liệu bất biến, dùng chung cho mọi phương pháp."""

    bundle: DatasetBundle
    seed: int
    n_splits: dict[str, int]
    splitter: str
    scopes: tuple[Scope, ...]
    group_rule: str
    group_rule_checksum: str

    # --- truy vấn ---------------------------------------------------------

    def scope(self, scope_id: str) -> Scope:
        for candidate in self.scopes:
            if candidate.scope_id == scope_id:
                return candidate
        raise KeyError(scope_id)

    @property
    def root(self) -> Scope:
        return self.scope("root")

    @property
    def dev(self) -> Scope:
        return self.scope("dev")

    def test_indices(self) -> np.ndarray:
        """Index toàn cục của tập test đã niêm phong."""
        return self.root.indices[self.root.folds[0].val]

    def dev_indices(self) -> np.ndarray:
        return self.dev.indices

    def outer_fold(self, index: int) -> Fold:
        return self.dev.folds[index]

    def inner_folds(self, outer_index: int) -> tuple[Fold, ...]:
        return self.scope(f"outer/{outer_index}").folds

    def wrapper_folds(self, outer_index: int, inner_index: int) -> tuple[Fold, ...]:
        return self.scope(f"inner/{outer_index}/{inner_index}").folds

    def split_indices(self, scope_id: str, fold_index: int) -> tuple[np.ndarray, np.ndarray]:
        """(train, val) theo index toàn cục cho một fold cụ thể."""
        scope = self.scope(scope_id)
        fold = scope.folds[fold_index]
        return scope.indices[fold.train], scope.indices[fold.val]

    def global_index(self, scope_id: str, local: np.ndarray) -> np.ndarray:
        return self.scope(scope_id).indices[np.asarray(local, dtype=np.int64)]

    def ids(self, scope_id: str, local: np.ndarray) -> list[str]:
        return [self.bundle.sample_ids[i] for i in self.global_index(scope_id, local)]

    def fold_ids(self, scope_id: str, fold_index: int) -> tuple[list[str], list[str]]:
        scope = self.scope(scope_id)
        fold = scope.folds[fold_index]
        train_ids = [self.bundle.sample_ids[i] for i in scope.indices[fold.train]]
        val_ids = [self.bundle.sample_ids[i] for i in scope.indices[fold.val]]
        return train_ids, val_ids

    # --- xuất manifest ----------------------------------------------------

    def to_manifest(self) -> dict[str, Any]:
        """Manifest tự chứa: bảng index -> ID/dòng Excel/nhóm, cộng mọi scope.

        Scope và fold lưu index (int) để không lặp chuỗi; bảng ``samples`` ánh xạ
        index sang sample ID, dòng Excel gốc và group ID, nên mọi tầng đều đọc
        được ID cụ thể mà không cần suy luận.
        """
        return {
            "manifest_version": MANIFEST_VERSION,
            "dataset": {
                "sha256": self.bundle.dataset_sha256,
                "schema_version": self.bundle.schema_version,
                "schema_checksum": self.bundle.schema_checksum,
                "n_samples": self.bundle.n_samples,
                "n_features": self.bundle.n_features,
            },
            "split": {
                "splitter": self.splitter,
                "seed": self.seed,
                "shuffle": True,
                "n_splits": dict(self.n_splits),
                "group_rule": self.group_rule,
                "group_rule_checksum": self.group_rule_checksum,
            },
            "samples": {
                "ids": list(self.bundle.sample_ids),
                "source_rows": list(self.bundle.source_rows),
                "group_ids": list(self.bundle.duplicate_group_ids),
                "labels": self.bundle.y.tolist(),
            },
            "scopes": [
                {
                    "id": scope.scope_id,
                    "kind": scope.kind,
                    "parent": scope.parent_id,
                    "indices": scope.indices.tolist(),
                    "folds": [
                        {
                            "index": fold.index,
                            "seed": fold.seed,
                            "train": fold.train.tolist(),
                            "val": fold.val.tolist(),
                        }
                        for fold in scope.folds
                    ],
                }
                for scope in self.scopes
            ],
        }

    def manifest_checksum(self) -> str:
        blob = json.dumps(self.to_manifest(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def write_manifest(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_manifest()
        payload["manifest_checksum"] = self.manifest_checksum()
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    def summary(self) -> dict[str, Any]:
        test = self.test_indices()
        test_y = self.bundle.y[test]
        dev_y = self.bundle.y[self.dev.indices]
        return {
            "seed": self.seed,
            "splitter": self.splitter,
            "n_splits": dict(self.n_splits),
            "n_samples": self.bundle.n_samples,
            "n_groups": len(set(self.bundle.duplicate_group_ids)),
            "n_test": int(test.size),
            "n_dev": int(self.dev.indices.size),
            "test_class_counts": {
                "non_allergen": int((test_y == 0).sum()),
                "allergen": int((test_y == 1).sum()),
            },
            "dev_class_counts": {
                "non_allergen": int((dev_y == 0).sum()),
                "allergen": int((dev_y == 1).sum()),
            },
            "outer_val_sizes": [fold.n_val for fold in self.dev.folds],
            "n_scopes": len(self.scopes),
            "group_rule_checksum": self.group_rule_checksum,
            "manifest_checksum": self.manifest_checksum(),
        }


def _derive_seed(base_seed: int, scope_id: str) -> int:
    """Seed dẫn xuất tất định từ seed gốc + scope, không phụ thuộc thứ tự chạy."""
    blob = f"{base_seed}|{SPLITTER_NAME}|{scope_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(blob).digest()[:4], "big")


def _group_rule_checksum(sample_ids: tuple[str, ...], group_ids: tuple[str, ...]) -> str:
    payload = [[sid, gid] for sid, gid in zip(sample_ids, group_ids)]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def grouped_folds(
    bundle: DatasetBundle,
    indices: np.ndarray,
    n_splits: int,
    seed: int,
    *,
    scope_id: str = "scope",
) -> tuple[Fold, ...]:
    """Cắt ``indices`` (index toàn cục) thành ``n_splits`` fold giữ nhóm.

    Trả về fold với index **cục bộ** trong ``indices`` để dùng trực tiếp cho
    ma trận con mà không phải đánh lại index hay làm mất groups.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if n_splits < 2:
        raise SplitError("SPLIT_INFEASIBLE", "số fold phải >= 2", scope=scope_id, n_splits=n_splits)

    X = bundle.X[indices]
    y = bundle.y[indices]
    groups = np.asarray([bundle.duplicate_group_ids[i] for i in indices])

    n_groups = int(np.unique(groups).size)
    if n_groups < n_splits:
        raise SplitError(
            "SPLIT_INFEASIBLE",
            "không đủ nhóm cho số fold đã khóa",
            scope=scope_id,
            n_groups=n_groups,
            n_splits=n_splits,
        )

    try:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y, groups))
    except ValueError as exc:  # sklearn từ chối khi lớp/nhóm không đủ
        raise SplitError(
            "SPLIT_INFEASIBLE",
            "StratifiedGroupKFold không chia được với dữ liệu này",
            scope=scope_id,
            n_splits=n_splits,
            reason=str(exc),
        ) from exc

    folds: list[Fold] = []
    for fold_index, (train, val) in enumerate(splits):
        train = np.sort(np.asarray(train, dtype=np.int64))
        val = np.sort(np.asarray(val, dtype=np.int64))
        _assert_fold(scope_id, fold_index, y, groups, train, val, indices.size)
        folds.append(Fold(index=fold_index, seed=seed, train=train, val=val))
    return tuple(folds)


def _assert_fold(
    scope_id: str,
    fold_index: int,
    y: np.ndarray,
    groups: np.ndarray,
    train: np.ndarray,
    val: np.ndarray,
    n: int,
) -> None:
    def fail(message: str, **context: Any) -> None:
        raise SplitError("SPLIT_INFEASIBLE", message, scope=scope_id, fold=fold_index, **context)

    if train.size == 0 or val.size == 0:
        fail("fold rỗng")
    overlap = np.intersect1d(train, val)
    if overlap.size:
        fail("mẫu nằm cả train và val", overlap=int(overlap.size))
    if train.size + val.size != n:
        fail("fold không phủ đúng scope", covered=int(train.size + val.size), expected=int(n))
    if np.setdiff1d(np.arange(n), np.union1d(train, val)).size:
        fail("fold bỏ sót mẫu của scope")

    shared = np.intersect1d(groups[train], groups[val])
    if shared.size:
        fail("nhóm vector trùng nằm hai phía", groups=[str(g) for g in shared[:5]])

    for part_name, part in (("train", train), ("val", val)):
        labels = np.unique(y[part])
        if labels.size < 2:
            fail(f"{part_name} chỉ có một lớp", labels=labels.tolist())


def build_split_plan(
    bundle: DatasetBundle,
    *,
    seed: int = DEFAULT_SEED,
    n_splits: dict[str, int] | None = None,
) -> SplitPlan:
    """Dựng và tự kiểm tra kế hoạch chia 4 tầng từ ``DatasetBundle`` đã audit."""
    configuration = dict(DEFAULT_FOLDS)
    if n_splits is not None:
        unknown = set(n_splits) - set(DEFAULT_FOLDS)
        if unknown:
            raise ValueError(f"khóa fold không hợp lệ: {sorted(unknown)}")
        configuration.update(n_splits)
    for name, value in configuration.items():
        if not isinstance(value, int) or value < 2:
            raise ValueError(f"n_splits[{name}] phải là số nguyên >= 2")

    all_indices = np.arange(bundle.n_samples, dtype=np.int64)
    root_fold = grouped_folds(
        bundle, all_indices, configuration["holdout"], _derive_seed(seed, "root"), scope_id="root"
    )[0]
    dev_local = root_fold.train  # val của fold 0 là test, đã niêm phong

    scopes: list[Scope] = [
        Scope(scope_id="root", kind="root", parent_id=None, indices=all_indices, folds=(root_fold,)),
    ]

    outer_folds = grouped_folds(
        bundle, dev_local, configuration["outer"], _derive_seed(seed, "dev"), scope_id="dev"
    )
    scopes.append(Scope(scope_id="dev", kind="dev", parent_id="root", indices=dev_local, folds=outer_folds))

    for outer_fold in outer_folds:
        outer_id = f"outer/{outer_fold.index}"
        outer_train = dev_local[outer_fold.train]
        inner_folds = grouped_folds(
            bundle,
            outer_train,
            configuration["inner"],
            _derive_seed(seed, outer_id),
            scope_id=outer_id,
        )
        scopes.append(
            Scope(scope_id=outer_id, kind="outer", parent_id="dev", indices=outer_train, folds=inner_folds)
        )

        for inner_fold in inner_folds:
            inner_id = f"inner/{outer_fold.index}/{inner_fold.index}"
            inner_train = outer_train[inner_fold.train]
            wrapper_folds = grouped_folds(
                bundle,
                inner_train,
                configuration["wrapper"],
                _derive_seed(seed, inner_id),
                scope_id=inner_id,
            )
            scopes.append(
                Scope(scope_id=inner_id, kind="inner", parent_id=outer_id, indices=inner_train, folds=wrapper_folds)
            )

    plan = SplitPlan(
        bundle=bundle,
        seed=seed,
        n_splits=configuration,
        splitter=SPLITTER_NAME,
        scopes=tuple(scopes),
        group_rule=GROUP_RULE,
        group_rule_checksum=_group_rule_checksum(bundle.sample_ids, bundle.duplicate_group_ids),
    )
    _assert_plan(plan)
    return plan


def _assert_plan(plan: SplitPlan) -> None:
    """Kiểm tra chéo giữa các tầng: phủ đúng, không giao nhóm, cha/con khớp."""
    bundle = plan.bundle
    test = plan.test_indices()
    dev = plan.dev_indices()

    if np.intersect1d(test, dev).size:
        raise SplitError("SPLIT_INFEASIBLE", "test và development giao mẫu")
    if np.union1d(test, dev).size != bundle.n_samples:
        raise SplitError("SPLIT_INFEASIBLE", "test + development không phủ toàn bộ dữ liệu")

    groups = np.asarray(bundle.duplicate_group_ids)
    if np.intersect1d(groups[test], groups[dev]).size:
        raise SplitError("SPLIT_INFEASIBLE", "test và development giao nhóm vector trùng")

    def check_coverage(scope: Scope) -> None:
        if not scope.folds:
            return
        stacked = np.concatenate([fold.val for fold in scope.folds])
        if stacked.size != scope.indices.size or np.unique(stacked).size != scope.indices.size:
            raise SplitError(
                "SPLIT_INFEASIBLE",
                "các fold không phủ đúng một lần mỗi mẫu của scope",
                scope=scope.scope_id,
            )
        for fold in scope.folds:
            if fold.train.size + fold.val.size != scope.indices.size:
                raise SplitError("SPLIT_INFEASIBLE", "fold không phủ hết scope", scope=scope.scope_id)

    check_coverage(plan.dev)

    # Root chỉ có một phép chia: train (development) + val (test) phủ toàn bộ.
    root_fold = plan.root.folds[0]
    if root_fold.train.size + root_fold.val.size != plan.root.indices.size:
        raise SplitError("SPLIT_INFEASIBLE", "holdout không phủ toàn bộ dữ liệu", scope="root")

    for scope in plan.scopes:
        if scope.kind not in {"outer", "inner"}:
            continue
        check_coverage(scope)
        parent = plan.scope(scope.parent_id)  # type: ignore[arg-type]
        index = int(scope.scope_id.split("/")[-1])
        expected = parent.indices[parent.folds[index].train]
        if not np.array_equal(np.sort(scope.indices), np.sort(expected)):
            raise SplitError(
                "SPLIT_INFEASIBLE",
                "scope không khớp train của parent fold",
                scope=scope.scope_id,
                parent=parent.scope_id,
            )
