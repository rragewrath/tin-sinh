"""CLI: ``python -m tin_sinh data|split``.

Các lệnh ``experiment``/``summarize``/``predict`` còn là giao diện dự kiến
trong tài liệu kỹ thuật, chưa triển khai.
"""

from __future__ import annotations

import argparse
import json
import sys

from .data import DEFAULT_DATASET_PATH, EXPECTED_DATASET_SHA256, load_dataset
from .errors import TinSinhError
from .split import DEFAULT_FOLDS, DEFAULT_SEED, build_split_plan


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tin_sinh")
    subparsers = parser.add_subparsers(dest="command", required=True)

    data = subparsers.add_parser("data", help="đọc, audit và in summary JSON")
    data.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    data.add_argument(
        "--lock",
        action="store_true",
        help="bắt buộc SHA-256 khớp dataset đã khóa trong code",
    )

    split = subparsers.add_parser("split", help="dựng manifest chia 4 tầng")
    split.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH))
    split.add_argument("--seed", type=int, default=DEFAULT_SEED)
    split.add_argument("--out", default=None, help="đường dẫn ghi manifest JSON")
    split.add_argument(
        "--outer", type=int, default=DEFAULT_FOLDS["outer"], help="số outer fold trên development"
    )
    split.add_argument("--inner", type=int, default=DEFAULT_FOLDS["inner"], help="số inner fold")
    split.add_argument("--wrapper", type=int, default=DEFAULT_FOLDS["wrapper"], help="số wrapper fold")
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
    if args.command not in {"data", "split"}:
        return 2

    try:
        bundle = load_dataset(
            args.dataset,
            expected_sha256=EXPECTED_DATASET_SHA256 if getattr(args, "lock", False) else None,
        )
        if args.command == "data":
            payload = {"ok": True, **bundle.as_summary()}
        else:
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
    except TinSinhError as exc:
        return _fail(exc)

    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
