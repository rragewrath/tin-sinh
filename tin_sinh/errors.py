"""Mã lỗi ổn định của Tin Sinh."""

from __future__ import annotations

from typing import Any


class TinSinhError(Exception):
    """Lỗi có mã ổn định; ``context`` không chứa toàn bộ chuỗi/ô đầu vào."""

    def __init__(self, code: str, message: str, **context: Any) -> None:
        self.code = code
        self.message = message
        self.context = context
        super().__init__(f"[{code}] {message}")


class AuditError(TinSinhError):
    """Dữ liệu không đạt audit; dừng trước khi fit, không trả bảng một phần."""
