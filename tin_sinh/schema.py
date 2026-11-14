"""Schema 79 đặc trưng của Tin Sinh.

Thứ tự ở đây là hợp đồng: phải khớp đúng thứ tự cột C–CC của workbook
``dataset.xlsx`` (sheet ``S1-TableS1``). Không sort, không đổi tên, không
nhóm lại — HYS nằm xen giữa các nhóm ở vị trí thứ 29 (cột AE).
"""

from __future__ import annotations

import hashlib
import json

SCHEMA_VERSION = "1.0"

_AAC = tuple(f"AAC{i}" for i in range(1, 21))
_ELC = tuple(f"ELC{i}" for i in range(1, 7))
_HYD = ("HYD1", "HYD2")
_HYS = ("HYS",)
_RGR = tuple(f"RGR{i}" for i in range(1, 6))
_TGR = tuple(f"TGR{i}" for i in range(1, 37))
_LH = ("ASA1", "ASA2", "VAN", "GYR", "HDN", "PRT", "FLX", "CHR", "RNG")

#: 79 tên đặc trưng theo đúng thứ tự workbook.
FEATURE_NAMES: tuple[str, ...] = _AAC + _ELC + _HYD + _HYS + _RGR + _TGR + _LH

#: Nhóm theo thiết kế project: TP = thành phần (33), TGR (36), LH = lý–hóa (10).
FEATURE_GROUPS: dict[str, str] = {
    **{name: "TP" for name in _AAC + _ELC + _HYD + _RGR},
    **{name: "TGR" for name in _TGR},
    **{name: "LH" for name in _HYS + _LH},
}

N_FEATURES = len(FEATURE_NAMES)

assert N_FEATURES == 79, f"schema phải có 79 đặc trưng, đang có {N_FEATURES}"
assert len(set(FEATURE_NAMES)) == N_FEATURES, "schema có tên trùng"
assert FEATURE_NAMES.index("HYS") == 28, "HYS phải ở vị trí thứ 29 (cột AE)"


def schema_checksum(version: str = SCHEMA_VERSION) -> str:
    """SHA-256 của JSON canonical (sort key, separator compact, không escape ASCII)."""
    payload = {
        "version": version,
        "names": list(FEATURE_NAMES),
        "groups": [FEATURE_GROUPS[name] for name in FEATURE_NAMES],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
