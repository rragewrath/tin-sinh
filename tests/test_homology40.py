"""Tests for CD-HIT 40% .clstr parser and zero-homology-leakage StratifiedGroupKFold splits."""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def test_parse_cdhit40_clstr_covers_all_798_sequences_and_zero_cluster_leakage():
    from src.config import CDHIT40_CLSTR, EXTERNAL_FASTA, RANDOM_SEED
    from src.feature_extractor import read_fasta
    from src.homology import parse_cdhit_clstr

    records = list(read_fasta(EXTERNAL_FASTA))
    fasta_ids = [h.split()[0] for h, _ in records]
    y = np.array([int(h.split("allergen_label=")[1].split()[0]) for h, _ in records], dtype=int)

    cluster_ids, meta = parse_cdhit_clstr(CDHIT40_CLSTR, fasta_ids)
    assert len(cluster_ids) == 798
    assert meta["cdhit_clusters"] == 414
    assert meta["singleton_fallback_ids"] == ["P58261"]
    assert len(set(cluster_ids)) == 415

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    groups = np.asarray(cluster_ids, dtype=int)
    for tr, te in sgkf.split(np.zeros((len(y), 1)), y, groups=groups):
        tr_clusters = set(groups[tr])
        te_clusters = set(groups[te])
        assert tr_clusters.isdisjoint(te_clusters), "Homology cluster leakage detected!"
        assert len(set(tr) | set(te)) == 798
