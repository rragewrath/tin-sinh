"""Kiểm tra kế hoạch chia 4 tầng: giữ nhóm, phủ đúng, đủ lớp, tái lập."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tin_sinh import DatasetBundle, SplitError, build_split_plan, grouped_folds, load_dataset
from tin_sinh.schema import FEATURE_NAMES, SCHEMA_VERSION, schema_checksum

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "dataset.xlsx"

needs_dataset = pytest.mark.skipif(not DATASET.exists(), reason="thiếu dataset.xlsx cục bộ")


@pytest.fixture(scope="module")
def bundle() -> DatasetBundle:
    if not DATASET.exists():
        pytest.skip("thiếu dataset.xlsx cục bộ")
    return load_dataset(DATASET)


@pytest.fixture(scope="module")
def plan(bundle: DatasetBundle):
    return build_split_plan(bundle, seed=42)


def _make_bundle(X: np.ndarray, y: np.ndarray, groups: list[str]) -> DatasetBundle:
    y = np.asarray(y, dtype=np.int64)
    return DatasetBundle(
        X=np.asarray(X, dtype=np.float64),
        y=y,
        sample_ids=tuple(f"{'a' if label else 'na'}{i}_x" for i, label in enumerate(y)),
        source_rows=tuple(range(4, 4 + y.size)),
        feature_names=FEATURE_NAMES,
        duplicate_group_ids=tuple(groups),
        schema_version=SCHEMA_VERSION,
        schema_checksum=schema_checksum(),
        dataset_sha256="0" * 64,
        audit_counts={},
    )


# --- cấu trúc -------------------------------------------------------------


@needs_dataset
def test_holdout_is_about_twenty_percent(plan):
    summary = plan.summary()
    assert summary["n_test"] == int(plan.test_indices().size)
    assert 0.15 <= summary["n_test"] / 954 <= 0.25
    assert summary["n_test"] + summary["n_dev"] == 954


@needs_dataset
def test_test_and_dev_are_disjoint_and_group_disjoint(plan):
    test = plan.test_indices()
    dev = plan.dev_indices()
    assert np.intersect1d(test, dev).size == 0
    assert np.union1d(test, dev).size == 954
    groups = np.asarray(plan.bundle.duplicate_group_ids)
    assert np.intersect1d(groups[test], groups[dev]).size == 0


@needs_dataset
def test_outer_folds_cover_dev_exactly_once(plan):
    dev = plan.dev_indices()
    seen: list[np.ndarray] = []
    for fold in plan.dev.folds:
        seen.append(dev[fold.val])
    stacked = np.concatenate(seen)
    assert stacked.size == dev.size
    assert np.unique(stacked).size == dev.size
    assert len(plan.dev.folds) == 5


@needs_dataset
def test_inner_folds_cover_each_outer_train(plan):
    for outer_index in range(5):
        scope = plan.scope(f"outer/{outer_index}")
        assert len(scope.folds) == 3
        stacked = np.concatenate([scope.indices[fold.val] for fold in scope.folds])
        assert stacked.size == scope.indices.size
        assert np.unique(stacked).size == scope.indices.size


@needs_dataset
def test_wrapper_folds_cover_each_inner_train(plan):
    for outer_index in range(5):
        for inner_index in range(3):
            scope = plan.scope(f"inner/{outer_index}/{inner_index}")
            assert len(scope.folds) == 3
            stacked = np.concatenate([scope.indices[fold.val] for fold in scope.folds])
            assert stacked.size == scope.indices.size
            assert np.unique(stacked).size == scope.indices.size


@needs_dataset
def test_every_fold_has_both_classes_and_no_shared_groups(plan):
    bundle = plan.bundle
    groups = np.asarray(bundle.duplicate_group_ids)
    for scope in plan.scopes:
        for fold in scope.folds:
            train = scope.indices[fold.train]
            val = scope.indices[fold.val]
            assert np.intersect1d(groups[train], groups[val]).size == 0, scope.scope_id
            assert np.unique(bundle.y[train]).size == 2, scope.scope_id
            assert np.unique(bundle.y[val]).size == 2, scope.scope_id


@needs_dataset
def test_outer_train_is_dev_minus_val(plan):
    dev = plan.dev_indices()
    for index, fold in enumerate(plan.dev.folds):
        outer_train = plan.scope(f"outer/{index}").indices
        assert np.array_equal(np.sort(outer_train), np.sort(np.setdiff1d(dev, dev[fold.val])))


# --- tái lập và manifest --------------------------------------------------


@needs_dataset
def test_plan_is_deterministic_for_same_seed(bundle):
    first = build_split_plan(bundle, seed=42)
    second = build_split_plan(bundle, seed=42)
    assert first.manifest_checksum() == second.manifest_checksum()


@needs_dataset
def test_different_seed_changes_split(bundle):
    first = build_split_plan(bundle, seed=42)
    other = build_split_plan(bundle, seed=43)
    assert first.manifest_checksum() != other.manifest_checksum()
    assert not np.array_equal(first.test_indices(), other.test_indices())


@needs_dataset
def test_manifest_is_self_contained_and_json_serializable(plan, tmp_path):
    manifest = plan.to_manifest()
    text = json.dumps(manifest, ensure_ascii=False)
    assert len(text) > 0

    assert manifest["dataset"]["sha256"] == plan.bundle.dataset_sha256
    assert manifest["dataset"]["schema_checksum"] == plan.bundle.schema_checksum
    assert len(manifest["samples"]["ids"]) == 954
    assert manifest["samples"]["ids"] == list(plan.bundle.sample_ids)
    assert manifest["samples"]["source_rows"][0] == 4
    assert manifest["samples"]["group_ids"] == list(plan.bundle.duplicate_group_ids)

    scope_ids = [scope["id"] for scope in manifest["scopes"]]
    assert len(scope_ids) == len(set(scope_ids))
    assert {"root", "dev"} <= set(scope_ids)
    assert len([sid for sid in scope_ids if sid.startswith("outer/")]) == 5
    assert len([sid for sid in scope_ids if sid.startswith("inner/")]) == 15

    # fold lưu index; bảng samples ánh xạ index -> ID
    root = next(scope for scope in manifest["scopes"] if scope["id"] == "root")
    val = np.asarray(root["folds"][0]["val"])
    ids = [manifest["samples"]["ids"][i] for i in val]
    assert ids == plan.ids("root", val)

    target = plan.write_manifest(tmp_path / "manifest.json")
    written = json.loads(target.read_text(encoding="utf-8"))
    assert written["manifest_checksum"] == plan.manifest_checksum()


@needs_dataset
def test_fold_ids_match_fold_sizes(plan):
    for outer_index in range(5):
        train_ids, val_ids = plan.fold_ids("dev", outer_index)
        fold = plan.outer_fold(outer_index)
        assert len(train_ids) == fold.n_train
        assert len(val_ids) == fold.n_val
        assert len(set(train_ids) & set(val_ids)) == 0


# --- ca không chia được ---------------------------------------------------


def test_single_group_cannot_be_split():
    X = np.arange(40, dtype=np.float64).reshape(5, 8)
    y = np.array([0, 1, 0, 1, 0])
    bundle = _make_bundle(X, y, ["g1"] * 5)
    with pytest.raises(SplitError) as excinfo:
        grouped_folds(bundle, np.arange(5), 3, 42)
    assert excinfo.value.code == "SPLIT_INFEASIBLE"


def test_single_class_cannot_be_stratified():
    X = np.arange(80, dtype=np.float64).reshape(10, 8)
    y = np.zeros(10, dtype=np.int64)
    groups = [f"g{i//2}" for i in range(10)]
    bundle = _make_bundle(X, y, groups)
    with pytest.raises(SplitError) as excinfo:
        grouped_folds(bundle, np.arange(10), 5, 42)
    assert excinfo.value.code == "SPLIT_INFEASIBLE"


def test_too_few_groups_for_requested_folds():
    X = np.arange(16, dtype=np.float64).reshape(2, 8)
    y = np.array([0, 1])
    bundle = _make_bundle(X, y, ["g1", "g2"])
    with pytest.raises(SplitError) as excinfo:
        grouped_folds(bundle, np.arange(2), 5, 42)
    assert excinfo.value.code == "SPLIT_INFEASIBLE"


def test_invalid_fold_configuration_is_rejected(bundle):
    with pytest.raises(ValueError):
        build_split_plan(bundle, n_splits={"outer": 1})
    with pytest.raises(ValueError):
        build_split_plan(bundle, n_splits={"khong_ton_tai": 3})
