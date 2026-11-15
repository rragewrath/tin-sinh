"""Kiểm tra baseline: tuning inner, refit outer, không chạm test, tái lập."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tin_sinh import build_split_plan, load_dataset
from tin_sinh.data import DatasetBundle
from tin_sinh.schema import FEATURE_NAMES
from tin_sinh.training import (
    build_model,
    candidate_grid,
    run_baseline_development,
    run_development,
    selector_params,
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
    assert candidate_grid("baseline", {"C": [1.0], "gamma": ["scale"]}) == [
        {"C": 1.0, "gamma": "scale"}
    ]


def test_invalid_grid_is_rejected():
    with pytest.raises(ValueError):
        candidate_grid("baseline", {"degree": [3]})


def test_partial_grid_falls_back_to_locked_defaults():
    grid = candidate_grid("baseline", {"C": [1.0]})
    assert len(grid) == 2
    assert {candidate["gamma"] for candidate in grid} == {"scale", 0.01}
    assert {candidate["C"] for candidate in grid} == {1.0}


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
    aggregated = timed_out.to_dict()["aggregate"]
    assert aggregated["mcc"]["n_valid"] == 0
    assert aggregated["mcc"]["n_expected"] == 5
    assert aggregated["mcc"]["mean"] is None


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


# --- ANOVA / MI -----------------------------------------------------------


def test_selector_grid_order_is_k_major():
    grid = candidate_grid("anova")
    assert len(grid) == 36
    assert grid[0] == {"k": 5, "C": 0.1, "gamma": "scale"}
    assert grid[1] == {"k": 5, "C": 0.1, "gamma": 0.01}
    assert grid[6] == {"k": 10, "C": 0.1, "gamma": "scale"}
    assert grid[-1] == {"k": 60, "C": 10.0, "gamma": 0.01}


def test_baseline_grid_rejects_k_key():
    with pytest.raises(ValueError):
        candidate_grid("baseline", {"k": [5]})


@pytest.mark.parametrize("method", ["anova", "mi"])
def test_selector_run_is_complete_and_respects_k(bundle, plan, method):
    summary = run_development(
        bundle,
        plan,
        method=method,
        grid={"k": [10], "C": [1.0], "gamma": ["scale"]},
        run_id=f"test-{method}",
    )
    assert summary.status == "complete"
    assert len(summary.folds) == 5
    test_ids = {bundle.sample_ids[i] for i in plan.test_indices()}
    for fold in summary.folds:
        assert fold.status == "complete"
        assert fold.params == {"k": 10, "C": 1.0, "gamma": "scale"}
        assert len(fold.selected_names) == 10
        assert set(fold.selected_names) <= set(FEATURE_NAMES)
        assert fold.metrics["mcc"] is not None
        assert not (set(fold.predictions["sample_ids"]) & test_ids)


@pytest.mark.parametrize("method", ["anova", "mi"])
def test_selector_run_keeps_timing_consistent(bundle, plan, method):
    summary = run_development(
        bundle,
        plan,
        method=method,
        grid={"k": [5], "C": [1.0], "gamma": ["scale"]},
        run_id=f"timing-{method}",
    )
    for fold in summary.folds:
        timing = fold.timing_seconds
        # selection nằm trong tuning/refit, không cộng thêm vào tổng
        assert timing["selection_tuning_wall_seconds"] <= timing["tuning_wall_seconds"] + 1e-6
        assert timing["selection_refit_wall_seconds"] <= timing["outer_refit_wall_seconds"] + 1e-6
        assert timing["outer_refit_wall_seconds"] <= timing["outer_total_wall_seconds"] + 1e-6


def test_selector_run_is_deterministic(bundle, plan):
    first = run_development(
        bundle, plan, method="anova", grid={"k": [20], "C": [0.1], "gamma": [0.01]}, run_id="a"
    )
    second = run_development(
        bundle, plan, method="anova", grid={"k": [20], "C": [0.1], "gamma": [0.01]}, run_id="b"
    )
    assert [fold.selected_names for fold in first.folds] == [fold.selected_names for fold in second.folds]
    assert [fold.metrics["mcc"] for fold in first.folds] == [fold.metrics["mcc"] for fold in second.folds]


def test_k_summary_is_reported_for_selectors(bundle, plan):
    summary = run_development(
        bundle, plan, method="anova", grid={"k": [5], "C": [1.0], "gamma": ["scale"]}, run_id="k"
    )
    payload = summary.to_dict()
    assert payload["k_summary"]["mean"] == 5
    assert payload["k_summary"]["min"] == 5
    assert payload["k_summary"]["max"] == 5
    assert payload["config"]["n_candidates"] == 1
    assert payload["config"]["selector"].startswith("anova")


def test_selector_params_are_recorded():
    assert selector_params("baseline", 42) is None
    assert selector_params("anova", 42) == {"score": "f_classif"}
    mi = selector_params("mi", 42)
    assert mi == {
        "score": "mutual_info_classif",
        "n_neighbors": 3,
        "discrete_features": False,
        "random_state": 42,
    }
