"""CLI tối thiểu: ``python -m tin_sinh data --dataset dataset.xlsx``.

Chỉ lệnh ``data`` được cài đặt; các lệnh ``experiment``/``summarize``/``predict``
còn là giao diện dự kiến trong tài liệu kỹ thuật.
"""

from __future__ import annotations

import argparse
import json
import sys

from .data import DEFAULT_DATASET_PATH, EXPECTED_DATASET_SHA256, load_dataset
from .errors import TinSinhError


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command != "data":
        return 2

    try:
        bundle = load_dataset(
            args.dataset,
            expected_sha256=EXPECTED_DATASET_SHA256 if args.lock else None,
        )
    except TinSinhError as exc:
        json.dump(
            {"ok": False, "error": {"code": exc.code, "message": exc.message, "context": exc.context}},
            sys.stderr,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        sys.stderr.write("\n")
        return 2

    json.dump({"ok": True, **bundle.as_summary()}, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
