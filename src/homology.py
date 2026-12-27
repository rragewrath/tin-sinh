"""Parse CD-HIT .clstr files into sequence-aligned homology cluster IDs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_SEQ_ID_RE = re.compile(r">(\S+?)\.\.\.")


def parse_cdhit_clstr(
    clstr_path: str | Path,
    fasta_ids: list[str],
) -> tuple[list[int], dict[str, Any]]:
    """Map each sequence ID in `fasta_ids` to its CD-HIT cluster integer ID.

    Any sequence shorter than CD-HIT's default `-l 10` threshold (absent from `.clstr`)
    is assigned its own unique singleton cluster ID and logged in metadata.
    """
    path = Path(clstr_path)
    if not path.is_file():
        raise FileNotFoundError(f"CD-HIT .clstr file not found: {path}")

    id_to_cluster: dict[str, int] = {}
    cur_cid: int | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">Cluster"):
            cur_cid = int(line.split()[1])
        elif ">" in line and cur_cid is not None:
            m = _SEQ_ID_RE.search(line)
            if m:
                id_to_cluster[m.group(1)] = cur_cid

    if not id_to_cluster:
        raise ValueError(f"No cluster members parsed from {path}")

    max_cid = max(id_to_cluster.values())
    cdhit_unique = len(set(id_to_cluster.values()))

    cluster_ids: list[int] = []
    singleton_fallbacks: list[str] = []
    for fid in fasta_ids:
        if fid in id_to_cluster:
            cluster_ids.append(id_to_cluster[fid])
        else:
            max_cid += 1
            cluster_ids.append(max_cid)
            singleton_fallbacks.append(fid)

    meta = {
        "n_sequences": len(fasta_ids),
        "cdhit_matched": len(fasta_ids) - len(singleton_fallbacks),
        "cdhit_clusters": cdhit_unique,
        "total_clusters_with_singletons": len(set(cluster_ids)),
        "singleton_fallback_ids": singleton_fallbacks,
    }
    return cluster_ids, meta
