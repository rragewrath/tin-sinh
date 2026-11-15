"""CLI: ``python -m tin_sinh data|split|experiment``.

``experiment`` hiện chỉ chạy baseline trên development (test còn niêm phong);
các phương pháp chọn đặc trưng và lệnh ``predict`` còn là giao diện dự kiến.
"""

from __future__ import annotations

import argparse
import json
import sys

from .data import DEFAULT_DATASET_PATH, EXPECTED_DATASET_SHA256, load_dataset
from .errors import TinSinhError
from .split import DEFAULT_FOLDS, DEFAULT_SEED, build_split_plan
from .training import DEFAULT_BUDGET_SECONDS, run_development, write_run


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tin_sinh")
    subparsers = parser.add_subparsers(dest="command", required=True)

    data = subparsers.add_parser("data", help="đọc, audit và in summary JSON")
    data.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    data.add_argument("--lock", action="store_true", help="bắt buộc SHA-256 khớp dataset đã khóa")

    split = subparsers.add_parser("split", help="dựng manifest chia 4 tầng")
    split.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    split.add_argument("--seed", type=int, default=DEFAULT_SEED)
    split.add_argument("--out", default=None, help="đường dẫn ghi manifest JSON")
    split.add_argument("--outer", type=int, default=DEFAULT_FOLDS["outer"])
    split.add_argument("--inner", type=int, default=DEFAULT_FOLDS["inner"])
    split.add_argument("--wrapper", type=int, default=DEFAULT_FOLDS["wrapper"])

    experiment = subparsers.add_parser("experiment", help="chạy thí nghiệm trên development")
    experiment.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    experiment.add_argument("--method", default="baseline", choices=["baseline", "anova", "mi"])
    experiment.add_argument("--seed", type=int, default=DEFAULT_SEED)
    experiment.add_argument("--out", required=True, help="thư mục run (run ID riêng, không ghi đè)")
    experiment.add_argument("--budget-seconds", type=float, default=DEFAULT_BUDGET_SECONDS)
    experiment.add_argument("--lock", action="store_true", help="bắt buộc SHA-256 khớp dataset đã khóa")
    return parser


def _fail(exc: TinSinhError) -> int:
    json.dump(
        {"ok": False, "error": {"code": exc.code, "message": exc.message, "context": exc.context}},
        sys.stderr,
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    sys.stderr.write("\n")
    return 2


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command not in {"data", "split", "experiment"}:
        return 2

    try:
        bundle = load_dataset(
            args.dataset,
            expected_sha256=EXPECTED_DATASET_SHA256 if getattr(args, "lock", False) else None,
        )
        if args.command == "data":
            payload = {"ok": True, **bundle.as_summary()}
        elif args.command == "split":
            plan = build_split_plan(
                bundle,
                seed=args.seed,
                n_splits={"outer": args.outer, "inner": args.inner, "wrapper": args.wrapper},
            )
            if args.out:
                plan.write_manifest(args.out)
            payload = {"ok": True, **plan.summary()}
            if args.out:
                payload["manifest_path"] = args.out
        else:
            plan = build_split_plan(bundle, seed=args.seed)
            summary = run_development(
                bundle,
                plan,
                method=args.method,
                budget_seconds=args.budget_seconds,
                seed=args.seed,
            )
            out_dir = write_run(summary, args.out)
            report = summary.to_dict()
            payload = {
                "ok": True,
                "run_id": summary.run_id,
                "method": summary.method,
                "status": summary.status,
                "out": str(out_dir),
                "manifest_checksum": plan.manifest_checksum(),
                "folds": [
                    {
                        "outer_fold": fold.outer_fold,
                        "status": fold.status,
                        "params": fold.params,
                        "k": len(fold.selected_names),
                        "mcc": fold.metrics.get("mcc"),
                        "roc_auc": fold.metrics.get("roc_auc"),
                        "timing_seconds": fold.timing_seconds,
                    }
                    for fold in summary.folds
                ],
                "aggregate": report["aggregate"],
                "k_summary": report["k_summary"],
                "timing_totals_seconds": report["timing_totals_seconds"],
                "test_evaluated": False,
            }
    except TinSinhError as exc:
        return _fail(exc)

    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
