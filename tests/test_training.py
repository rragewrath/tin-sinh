"""Kiểm tra baseline: tuning inner, refit outer, không chạm test, tái lập."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tin_sinh import build_split_plan, load_dataset
from tin_sinh.data import DatasetBundle
from tin_sinh.training import (
    build_model,
    candidate_grid,
    run_baseline_development,
    write_run,
)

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


@pytest.fixture(scope="module")
def summary(bundle: DatasetBundle, plan):
    return run_baseline_development(bundle, plan, run_id="test-baseline")


def test_candidate_grid_order_is_locked():
    grid = candidate_grid()
    assert len(grid) == 6
    assert grid[0] == {"C": 0.1, "gamma": "scale"}
    assert grid[1] == {"C": 0.1, "gamma": 0.01}
    assert grid[-1] == {"C": 10.0, "gamma": 0.01}
    assert candidate_grid({"C": [1.0], "gamma": ["scale"]}) == [{"C": 1.0, "gamma": "scale"}]


def test_invalid_grid_is_rejected():
    with pytest.raises(ValueError):
        candidate_grid({"C": [1.0]})


def test_build_model_is_scaler_plus_svc():
    model = build_model({"C": 1.0, "gamma": "scale"})
    assert list(model.named_steps) == ["scaler", "svc"]
    assert model.named_steps["svc"].kernel == "rbf"
    assert model.named_steps["svc"].C == 1.0


# --- chạy thật trên development -------------------------------------------


@needs_dataset
def test_run_completes_five_outer_folds(summary):
    assert summary.status == "complete"
    assert len(summary.folds) == 5
    for fold in summary.folds:
        assert fold.status == "complete"
        assert fold.params is not None
        assert fold.params["C"] in (0.1, 1.0, 10.0)
        assert fold.params["gamma"] in ("scale", 0.01)
        assert len(fold.selected_names) == 79
        assert fold.confusion is not None
        assert sum(fold.confusion.values()) == len(fold.predictions["sample_ids"])


@needs_dataset
def test_metrics_are_defined_or_have_reason(summary):
    for fold in summary.folds:
        assert fold.metrics["mcc"] is not None
        assert -1.0 <= fold.metrics["mcc"] <= 1.0
        assert fold.metrics["roc_auc"] is not None
        for name, value in fold.metrics.items():
            if value is None:
                assert name in fold.metric_null_reasons


@needs_dataset
def test_each_development_sample_validated_exactly_once(summary, plan):
    seen: list[str] = []
    for fold in summary.folds:
        seen.extend(fold.predictions["sample_ids"])
        fold_val = plan.split_indices("dev", fold.outer_fold)[1]
        expected = [plan.bundle.sample_ids[i] for i in fold_val]
        assert fold.predictions["sample_ids"] == expected
    assert len(seen) == len(set(seen))
    assert set(seen) == {plan.bundle.sample_ids[i] for i in plan.dev_indices()}
    assert len(seen) == len(plan.dev_indices())


@needs_dataset
def test_test_set_is_not_evaluated(summary, plan):
    payload = summary.to_dict()
    assert payload["test_evaluated"] is False
    test_ids = {plan.bundle.sample_ids[i] for i in plan.test_indices()}
    for fold in summary.folds:
        assert not (set(fold.predictions["sample_ids"]) & test_ids)


@needs_dataset
def test_aggregate_has_five_valid_mcc(summary):
    aggregated = summary.to_dict()["aggregate"]
    assert aggregated["mcc"]["n_valid"] == 5
    assert aggregated["mcc"]["n_expected"] == 5
    assert aggregated["mcc"]["mean"] is not None
    assert aggregated["mcc"]["sd"] is not None


@needs_dataset
def test_inner_candidates_cover_full_grid(summary):
    for fold in summary.folds:
        assert len(fold.candidates) == 6
        assert [candidate.index for candidate in fold.candidates] == list(range(6))
        chosen = [c for c in fold.candidates if c.params == fold.params]
        assert len(chosen) == 1


@needs_dataset
def test_run_is_deterministic(bundle, plan, summary):
    again = run_baseline_development(bundle, plan, run_id="test-baseline-2")
    assert [fold.metrics["mcc"] for fold in again.folds] == [
        fold.metrics["mcc"] for fold in summary.folds
    ]
    assert [fold.params for fold in again.folds] == [fold.params for fold in summary.folds]


@needs_dataset
def test_tiny_budget_marks_timeout_without_ranking(bundle, plan):
    timed_out = run_baseline_development(bundle, plan, budget_seconds=1e-9, run_id="t")
    assert timed_out.status == "partial"
    assert all(fold.status == "timeout" for fold in timed_out.folds)
    assert all(fold.metrics == {} for fold in timed_out.folds)


@needs_dataset
def test_write_run_creates_summary_and_predictions(summary, tmp_path):
    out = write_run(summary, tmp_path / "run")
    payload = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert payload["run_id"] == summary.run_id
    assert payload["status"] == "complete"
    assert len(payload["folds"]) == 5
    assert payload["aggregate"]["mcc"]["n_valid"] == 5
    assert (out / "predictions.csv").exists()


def test_bundle_plan_mismatch_is_rejected(bundle, plan):
    mismatched = DatasetBundle(
        X=bundle.X,
        y=bundle.y,
        sample_ids=bundle.sample_ids,
        source_rows=bundle.source_rows,
        feature_names=bundle.feature_names,
        duplicate_group_ids=bundle.duplicate_group_ids,
        schema_version=bundle.schema_version,
        schema_checksum=bundle.schema_checksum,
        dataset_sha256="f" * 64,
        audit_counts={},
    )
    with pytest.raises(ValueError):
        run_baseline_development(mismatched, plan)
