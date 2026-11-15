"""Huấn luyện trên development: baseline, ANOVA và MI (SVM RBF cuối).

Phạm vi hiện tại là **development only**: 5 outer fold trên manifest đã đông
lạnh. Tập test vẫn niêm phong cho tới khi mọi phương pháp chính hoàn tất và
phương pháp thắng được khóa (protocol mục 4).

Thứ tự mỗi outer fold:

    inner 3 fold -> chấm lưới (k,) C, gamma -> chọn theo MCC trung bình
    refit selector mới + scaler mới + SVM mới trên toàn outer train
    chấm outer validation đúng một lần
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import DatasetBundle
from .metrics import METRIC_NAMES, aggregate, classification_metrics, confusion_counts, mcc
from .schema import FEATURE_NAMES
from .selection import K_GRID, METHOD_ANOVA, SELECTOR_METHODS, SelectionResult, fit_selector
from .split import SplitPlan

METHOD_BASELINE = "baseline"
METHODS = (METHOD_BASELINE,) + SELECTOR_METHODS

DEFAULT_GRID: dict[str, tuple[float | str, ...]] = {"C": (0.1, 1.0, 10.0), "gamma": ("scale", 0.01)}
DEFAULT_BUDGET_SECONDS = 2 * 60 * 60


@dataclass(frozen=True)
class Candidate:
    index: int
    params: dict[str, float | str]
    inner_scores: tuple[float | None, ...]
    mean_mcc: float | None

    @property
    def complete(self) -> bool:
        """Chỉ ứng viên đủ mọi fold và MCC hợp lệ mới được xếp hạng."""
        return self.mean_mcc is not None and all(score is not None for score in self.inner_scores)


@dataclass
class FoldResult:
    method: str
    outer_fold: int
    status: str  # complete | timeout | failed
    selected_names: list[str]
    params: dict[str, float | str] | None
    confusion: dict[str, int] | None
    metrics: dict[str, float | None]
    metric_null_reasons: dict[str, str]
    timing_seconds: dict[str, float]
    n_constant_columns: int = 0
    candidates: list[Candidate] = field(default_factory=list)
    predictions: dict[str, list[Any]] | None = None
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "outer_fold": self.outer_fold,
            "status": self.status,
            "selected_names": self.selected_names,
            "k": len(self.selected_names),
            "params": self.params,
            "confusion": self.confusion,
            "metrics": self.metrics,
            "metric_null_reasons": self.metric_null_reasons,
            "n_constant_columns_in_train": self.n_constant_columns,
            "timing_seconds": self.timing_seconds,
            "inner_candidates": [
                {
                    "index": candidate.index,
                    "params": candidate.params,
                    "inner_mcc": list(candidate.inner_scores),
                    "mean_mcc": candidate.mean_mcc,
                    "complete": candidate.complete,
                }
                for candidate in self.candidates
            ],
            "predictions": self.predictions,
            "issues": self.issues,
        }


@dataclass
class RunSummary:
    run_id: str
    method: str
    status: str  # complete | partial | failed
    dataset: dict[str, Any]
    split: dict[str, Any]
    config: dict[str, Any]
    environment: dict[str, Any]
    folds: list[FoldResult]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        # Giữ đủ 8 metric và n_expected = số fold, kể cả khi fold timeout/failed
        # không có metrics; không để fold thiếu làm giảm mẫu số một cách âm thầm.
        metric_series: dict[str, list[float | None]] = {
            name: [fold.metrics.get(name) for fold in self.folds] for name in METRIC_NAMES
        }

        sizes = [len(fold.selected_names) for fold in self.folds if fold.status == "complete"]
        k_summary = (
            {
                "mean": float(np.mean(sizes)),
                "min": int(min(sizes)),
                "max": int(max(sizes)),
                "per_fold": [len(fold.selected_names) for fold in self.folds],
            }
            if sizes
            else None
        )

        timing_keys = (
            "tuning_wall_seconds",
            "selection_tuning_wall_seconds",
            "svm_tuning_wall_seconds",
            "outer_refit_wall_seconds",
            "selection_refit_wall_seconds",
            "svm_refit_wall_seconds",
            "outer_total_wall_seconds",
        )
        timing_totals = {
            key: float(sum(fold.timing_seconds.get(key, 0.0) for fold in self.folds))
            for key in timing_keys
        }

        return {
            "run_id": self.run_id,
            "method": self.method,
            "status": self.status,
            "created_at": self.created_at,
            "dataset": self.dataset,
            "split": self.split,
            "config": self.config,
            "environment": self.environment,
            "test_evaluated": False,
            "test_note": "test còn niêm phong; chỉ mở sau khi khóa phương pháp/cấu hình",
            "folds": [fold.to_dict() for fold in self.folds],
            "aggregate": aggregate(metric_series),
            "k_summary": k_summary,
            "timing_totals_seconds": timing_totals,
        }


def candidate_grid(
    method: str = METHOD_BASELINE,
    grid: dict[str, Iterable[float | str]] | None = None,
) -> list[dict[str, float | str]]:
    """Sinh lưới theo thứ tự khóa: baseline C×gamma; selector k→C→gamma."""
    if method not in METHODS:
        raise ValueError(f"method không hỗ trợ: {method}")

    values: dict[str, tuple[Any, ...]] = {}
    defaults: dict[str, tuple[Any, ...]] = dict(DEFAULT_GRID)
    if method == METHOD_BASELINE:
        allowed = {"C", "gamma"}
    else:
        allowed = {"k", "C", "gamma"}
        defaults["k"] = tuple(K_GRID)

    provided = {key: tuple(item) for key, item in (grid or {}).items()}
    unknown = set(provided) - allowed
    if unknown:
        raise ValueError(f"grid có khóa không hợp lệ cho {method}: {sorted(unknown)}")
    for key in ("k", "C", "gamma"):
        if key in allowed:
            values[key] = provided.get(key, defaults[key])

    if method == METHOD_BASELINE:
        return [{"C": C, "gamma": gamma} for C in values["C"] for gamma in values["gamma"]]
    return [
        {"k": k, "C": C, "gamma": gamma}
        for k in values["k"]
        for C in values["C"]
        for gamma in values["gamma"]
    ]


def build_model(params: dict[str, float | str]) -> Pipeline:
    """StandardScaler + SVC RBF; scaler luôn fit bên trong phần train."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=params["C"], gamma=params["gamma"], cache_size=500)),
        ]
    )


def selector_params(method: str, seed: int) -> dict[str, Any] | None:
    """Tham số selector được ghi vào config, không dựa vào default thư viện."""
    if method == METHOD_BASELINE:
        return None
    if method == METHOD_ANOVA:
        return {"score": "f_classif"}
    return {
        "score": "mutual_info_classif",
        "n_neighbors": 3,
        "discrete_features": False,
        "random_state": seed,
    }


@dataclass
class _FitOutcome:
    predictions: np.ndarray
    scores: np.ndarray
    selection: SelectionResult | None
    selection_seconds: float
    fit_seconds: float


def _fit_predict(
    bundle: DatasetBundle,
    train_index: np.ndarray,
    val_index: np.ndarray,
    method: str,
    params: dict[str, float | str],
    seed: int,
) -> _FitOutcome:
    started = time.perf_counter()
    X_train = bundle.X[train_index]
    y_train = bundle.y[train_index]
    X_val = bundle.X[val_index]

    selection: SelectionResult | None = None
    selection_seconds = 0.0
    if method != METHOD_BASELINE:
        selection = fit_selector(method, X_train, y_train, int(params["k"]), seed=seed)
        X_train = X_train[:, selection.selected_indices]
        X_val = X_val[:, selection.selected_indices]
        selection_seconds = time.perf_counter() - started

    fit_started = time.perf_counter()
    model = build_model(params)
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_started

    predictions = model.predict(X_val)
    scores = model.decision_function(X_val)
    return _FitOutcome(predictions, scores, selection, selection_seconds, fit_seconds)


def _score_candidates(
    bundle: DatasetBundle,
    plan: SplitPlan,
    outer_index: int,
    grid: list[dict[str, float | str]],
    method: str,
    seed: int,
    deadline: float,
) -> tuple[list[Candidate], dict[str, float], bool]:
    """Chấm từng ứng viên bằng 3 inner fold; trả (candidates, timing, hết giờ?)."""
    scope = plan.scope(f"outer/{outer_index}")
    started = time.perf_counter()
    timing = {"selection_seconds": 0.0, "svm_fit_seconds": 0.0}
    candidates: list[Candidate] = []

    for index, params in enumerate(grid):
        scores: list[float | None] = []
        for fold in scope.folds:
            if time.perf_counter() > deadline:
                timing["wall_seconds"] = time.perf_counter() - started
                return candidates, timing, True
            outcome = _fit_predict(
                bundle,
                scope.indices[fold.train],
                scope.indices[fold.val],
                method,
                params,
                seed,
            )
            timing["selection_seconds"] += outcome.selection_seconds
            timing["svm_fit_seconds"] += outcome.fit_seconds
            scores.append(mcc(bundle.y[scope.indices[fold.val]], outcome.predictions))

        complete = all(score is not None for score in scores)
        mean_mcc = float(np.mean(scores)) if complete else None  # type: ignore[arg-type]
        candidates.append(
            Candidate(index=index, params=dict(params), inner_scores=tuple(scores), mean_mcc=mean_mcc)
        )

    timing["wall_seconds"] = time.perf_counter() - started
    return candidates, timing, False


def _choose(candidates: list[Candidate]) -> Candidate | None:
    """MCC trung bình cao nhất; hòa thì giữ thứ tự lưới đã khóa."""
    eligible = [candidate for candidate in candidates if candidate.complete]
    if not eligible:
        return None
    return max(eligible, key=lambda candidate: (candidate.mean_mcc, -candidate.index))


def run_development(
    bundle: DatasetBundle,
    plan: SplitPlan,
    *,
    method: str = METHOD_BASELINE,
    grid: dict[str, Iterable[float | str]] | None = None,
    budget_seconds: float = DEFAULT_BUDGET_SECONDS,
    seed: int = 42,
    run_id: str | None = None,
) -> RunSummary:
    """Chạy một phương pháp trên 5 outer fold của development; không chạm test."""
    if method not in METHODS:
        raise ValueError(f"method không hỗ trợ: {method}. Chọn một trong {METHODS}")
    if plan.bundle.dataset_sha256 != bundle.dataset_sha256:
        raise ValueError("manifest và bundle không cùng dữ liệu")
    if budget_seconds <= 0:
        raise ValueError("budget_seconds phải dương")

    grid_list = candidate_grid(method, grid)
    resolved_grid: dict[str, list[Any]] = {"C": list(DEFAULT_GRID["C"]), "gamma": list(DEFAULT_GRID["gamma"])}
    if method != METHOD_BASELINE:
        resolved_grid["k"] = list(K_GRID)
    resolved_grid.update({key: list(values) for key, values in (grid or {}).items()})
    folds: list[FoldResult] = []

    for outer_index, outer_fold in enumerate(plan.dev.folds):
        fold_started = time.perf_counter()
        deadline = fold_started + budget_seconds
        result = FoldResult(
            method=method,
            outer_fold=outer_index,
            status="complete",
            selected_names=list(FEATURE_NAMES) if method == METHOD_BASELINE else [],
            params=None,
            confusion=None,
            metrics={},
            metric_null_reasons={},
            timing_seconds={},
        )

        candidates, tuning_timing, timed_out = _score_candidates(
            bundle, plan, outer_index, grid_list, method, seed, deadline
        )
        result.candidates = candidates
        result.timing_seconds["tuning_wall_seconds"] = tuning_timing["wall_seconds"]
        result.timing_seconds["selection_tuning_wall_seconds"] = tuning_timing["selection_seconds"]
        result.timing_seconds["svm_tuning_wall_seconds"] = tuning_timing["svm_fit_seconds"]

        if timed_out:
            result.status = "timeout"
            result.issues.append("hết budget trong inner tuning; fold không được xếp hạng")
            result.timing_seconds["outer_total_wall_seconds"] = time.perf_counter() - fold_started
            folds.append(result)
            continue

        chosen = _choose(candidates)
        if chosen is None:
            result.status = "failed"
            result.issues.append("không có ứng viên nào có MCC hợp lệ ở đủ inner folds")
            result.timing_seconds["outer_total_wall_seconds"] = time.perf_counter() - fold_started
            folds.append(result)
            continue

        train_index = plan.dev.indices[outer_fold.train]
        val_index = plan.dev.indices[outer_fold.val]

        refit_started = time.perf_counter()
        outcome = _fit_predict(bundle, train_index, val_index, method, chosen.params, seed)
        result.timing_seconds["outer_refit_wall_seconds"] = time.perf_counter() - refit_started
        result.timing_seconds["selection_refit_wall_seconds"] = outcome.selection_seconds
        result.timing_seconds["svm_refit_wall_seconds"] = outcome.fit_seconds

        if outcome.selection is not None:
            result.selected_names = list(outcome.selection.selected_names)
            result.n_constant_columns = outcome.selection.n_constant
            if outcome.selection.n_constant:
                result.issues.append(
                    f"{outcome.selection.n_constant} cột hằng trong train nhận điểm -inf"
                )

        y_true = bundle.y[val_index]
        result.params = dict(chosen.params)
        result.confusion = confusion_counts(y_true, outcome.predictions)
        result.metrics, result.metric_null_reasons = classification_metrics(
            y_true, outcome.predictions, outcome.scores
        )
        result.predictions = {
            "sample_ids": [bundle.sample_ids[i] for i in val_index],
            "y_true": y_true.tolist(),
            "y_pred": outcome.predictions.tolist(),
            "decision_score": outcome.scores.tolist(),
        }
        result.timing_seconds["outer_total_wall_seconds"] = time.perf_counter() - fold_started
        folds.append(result)

    status = "complete" if all(fold.status == "complete" for fold in folds) else "partial"
    if not folds:
        status = "failed"

    return RunSummary(
        run_id=run_id or _default_run_id(method),
        method=method,
        status=status,
        dataset={
            "sha256": bundle.dataset_sha256,
            "schema_version": bundle.schema_version,
            "schema_checksum": bundle.schema_checksum,
            "n_samples": bundle.n_samples,
            "n_features": bundle.n_features,
        },
        split={
            "manifest_checksum": plan.manifest_checksum(),
            "group_rule_checksum": plan.group_rule_checksum,
            "seed": plan.seed,
            "n_splits": dict(plan.n_splits),
        },
        config={
            "method": method,
            "grid": resolved_grid,
            "n_candidates": len(grid_list),
            "candidates": grid_list,
            "seed": seed,
            "budget_seconds": budget_seconds,
            "scorer": "mcc",
            "tie_break": "mean_mcc desc, grid order asc; cột hòa điểm theo thứ tự schema",
            "scaler": "StandardScaler fit on train only",
            "classifier": "SVC(kernel='rbf')",
            "selector": "none" if method == METHOD_BASELINE else f"{method} top-k (fit on train only)",
            "selector_params": selector_params(method, seed),
        },
        environment=_environment(),
        folds=folds,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def run_baseline_development(
    bundle: DatasetBundle,
    plan: SplitPlan,
    *,
    grid: dict[str, Iterable[float | str]] | None = None,
    budget_seconds: float = DEFAULT_BUDGET_SECONDS,
    run_id: str | None = None,
) -> RunSummary:
    """Tương thích: chạy baseline."""
    return run_development(
        bundle, plan, method=METHOD_BASELINE, grid=grid, budget_seconds=budget_seconds, run_id=run_id
    )


def write_run(summary: RunSummary, out_dir: str | Path) -> Path:
    """Ghi ``summary.json`` và ``predictions.csv`` (một dòng/mẫu/fold)."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    payload = summary.to_dict()
    (target / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = []
    for fold in summary.folds:
        if not fold.predictions:
            continue
        for sample_id, y_true, y_pred, score in zip(
            fold.predictions["sample_ids"],
            fold.predictions["y_true"],
            fold.predictions["y_pred"],
            fold.predictions["decision_score"],
        ):
            rows.append(
                {
                    "method": fold.method,
                    "outer_fold": fold.outer_fold,
                    "sample_id": sample_id,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "decision_score": score,
                }
            )
    if rows:
        import pandas as pd

        pd.DataFrame(rows).to_csv(target / "predictions.csv", index=False)
    return target


def _environment() -> dict[str, str]:
    import numpy
    import pandas

    return {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _default_run_id(method: str = METHOD_BASELINE) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{method}-dev-{stamp}"
