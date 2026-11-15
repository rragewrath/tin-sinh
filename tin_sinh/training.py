"""Huấn luyện baseline: SVM RBF trên đủ 79 cột, tune bên trong outer fold.

Phạm vi hiện tại là **development only**: 5 outer fold trên manifest đã đông
lạnh. Tập test vẫn niêm phong cho tới khi tất cả phương pháp chính hoàn tất và
phương pháp thắng được khóa (protocol mục 4).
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
from .metrics import aggregate, classification_metrics, confusion_counts, mcc
from .schema import FEATURE_NAMES
from .split import SplitPlan

METHOD_BASELINE = "baseline"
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
        metric_series: dict[str, list[float | None]] = {}
        for fold in self.folds:
            for name, value in fold.metrics.items():
                metric_series.setdefault(name, []).append(value)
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
        }


def candidate_grid(grid: dict[str, Iterable[float | str]] | None = None) -> list[dict[str, float | str]]:
    """Sinh lưới theo đúng thứ tự C ngoài, gamma trong; thứ tự là tie-break."""
    grid = {key: tuple(values) for key, values in (grid or DEFAULT_GRID).items()}
    if set(grid) != {"C", "gamma"}:
        raise ValueError("grid phải có đúng hai khóa 'C' và 'gamma'")
    return [{"C": C, "gamma": gamma} for C in grid["C"] for gamma in grid["gamma"]]


def build_model(params: dict[str, float | str]) -> Pipeline:
    """StandardScaler + SVC RBF; scaler luôn fit bên trong phần train."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", C=params["C"], gamma=params["gamma"], cache_size=500)),
        ]
    )


def _fit_predict(
    bundle: DatasetBundle,
    train_index: np.ndarray,
    val_index: np.ndarray,
    params: dict[str, float | str],
) -> tuple[np.ndarray, np.ndarray]:
    model = build_model(params)
    model.fit(bundle.X[train_index], bundle.y[train_index])
    scores = model.decision_function(bundle.X[val_index])
    predictions = model.predict(bundle.X[val_index])
    return predictions, scores


def _score_candidates(
    bundle: DatasetBundle,
    plan: SplitPlan,
    outer_index: int,
    grid: list[dict[str, float | str]],
    deadline: float,
) -> tuple[list[Candidate], float, bool]:
    """Chấm từng ứng viên bằng 3 inner fold; trả (candidates, giây, hết giờ?)."""
    scope = plan.scope(f"outer/{outer_index}")
    started = time.perf_counter()
    candidates: list[Candidate] = []

    for index, params in enumerate(grid):
        scores: list[float | None] = []
        for fold in scope.folds:
            if time.perf_counter() > deadline:
                return candidates, time.perf_counter() - started, True
            predictions, _ = _fit_predict(
                bundle,
                scope.indices[fold.train],
                scope.indices[fold.val],
                params,
            )
            scores.append(mcc(bundle.y[scope.indices[fold.val]], predictions))

        complete = all(score is not None for score in scores)
        mean_mcc = float(np.mean(scores)) if complete else None  # type: ignore[arg-type]
        candidates.append(
            Candidate(index=index, params=params, inner_scores=tuple(scores), mean_mcc=mean_mcc)
        )

    return candidates, time.perf_counter() - started, False


def _choose(candidates: list[Candidate]) -> Candidate | None:
    """MCC trung bình cao nhất; hòa thì giữ thứ tự lưới đã khóa."""
    eligible = [candidate for candidate in candidates if candidate.complete]
    if not eligible:
        return None
    return max(eligible, key=lambda candidate: (candidate.mean_mcc, -candidate.index))


def run_baseline_development(
    bundle: DatasetBundle,
    plan: SplitPlan,
    *,
    grid: dict[str, Iterable[float | str]] | None = None,
    budget_seconds: float = DEFAULT_BUDGET_SECONDS,
    run_id: str | None = None,
) -> RunSummary:
    """Chạy baseline trên 5 outer fold của development; không chạm test."""
    if plan.bundle.dataset_sha256 != bundle.dataset_sha256:
        raise ValueError("manifest và bundle không cùng dữ liệu")
    if budget_seconds <= 0:
        raise ValueError("budget_seconds phải dương")

    grid_list = candidate_grid(grid)
    folds: list[FoldResult] = []

    for outer_index, outer_fold in enumerate(plan.dev.folds):
        fold_started = time.perf_counter()
        deadline = fold_started + budget_seconds
        result = FoldResult(
            method=METHOD_BASELINE,
            outer_fold=outer_index,
            status="complete",
            selected_names=list(FEATURE_NAMES),
            params=None,
            confusion=None,
            metrics={},
            metric_null_reasons={},
            timing_seconds={},
        )

        candidates, tuning_seconds, timed_out = _score_candidates(
            bundle, plan, outer_index, grid_list, deadline
        )
        result.candidates = candidates
        result.timing_seconds["tuning_seconds"] = tuning_seconds

        if timed_out:
            result.status = "timeout"
            result.issues.append("hết budget trong inner tuning; fold không được xếp hạng")
            result.timing_seconds["outer_total_seconds"] = time.perf_counter() - fold_started
            folds.append(result)
            continue

        chosen = _choose(candidates)
        if chosen is None:
            result.status = "failed"
            result.issues.append("không có ứng viên nào có MCC hợp lệ ở đủ inner folds")
            result.timing_seconds["outer_total_seconds"] = time.perf_counter() - fold_started
            folds.append(result)
            continue

        train_index = plan.dev.indices[outer_fold.train]
        val_index = plan.dev.indices[outer_fold.val]

        refit_started = time.perf_counter()
        predictions, scores = _fit_predict(bundle, train_index, val_index, chosen.params)
        result.timing_seconds["outer_refit_seconds"] = time.perf_counter() - refit_started

        y_true = bundle.y[val_index]
        result.params = dict(chosen.params)
        result.confusion = confusion_counts(y_true, predictions)
        result.metrics, result.metric_null_reasons = classification_metrics(y_true, predictions, scores)
        result.predictions = {
            "sample_ids": [bundle.sample_ids[i] for i in val_index],
            "y_true": y_true.tolist(),
            "y_pred": predictions.tolist(),
            "decision_score": scores.tolist(),
        }
        result.timing_seconds["outer_total_seconds"] = time.perf_counter() - fold_started
        folds.append(result)

    status = "complete" if all(fold.status == "complete" for fold in folds) else "partial"
    if not folds:
        status = "failed"

    return RunSummary(
        run_id=run_id or _default_run_id(),
        method=METHOD_BASELINE,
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
            "method": METHOD_BASELINE,
            "grid": {key: list(values) for key, values in (grid or DEFAULT_GRID).items()},
            "candidates": grid_list,
            "budget_seconds": budget_seconds,
            "scorer": "mcc",
            "tie_break": "mean_mcc desc, grid order asc",
            "scaler": "StandardScaler fit on train only",
            "classifier": "SVC(kernel='rbf')",
        },
        environment=_environment(),
        folds=folds,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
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


def _default_run_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"baseline-dev-{stamp}"
