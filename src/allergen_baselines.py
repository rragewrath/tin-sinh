"""Reference sequence-descriptor extractors for AllerTOP v.2 (ACC) and AlgPred 2.0 (DPC)."""

from __future__ import annotations

import numpy as np

from src.feature_extractor import AMINO_ACID_ORDER

# Five orthogonal E-descriptors (Venkatarajan & Braun, 2001) used by AllerTOP v.2 (Dimitrov et al., 2014).
E_DESCRIPTORS: dict[str, tuple[float, float, float, float, float]] = {
    "A": ( 0.008,  0.134, -0.475, -0.039,  0.181),
    "R": ( 0.171, -0.361,  0.107, -0.258, -0.364),
    "N": ( 0.255,  0.038,  0.117,  0.118, -0.055),
    "D": ( 0.303, -0.057, -0.014,  0.225,  0.156),
    "C": (-0.132,  0.174,  0.070,  0.565, -0.374),
    "Q": ( 0.149, -0.184, -0.030,  0.035, -0.112),
    "E": ( 0.221, -0.280, -0.315,  0.157,  0.303),
    "G": ( 0.218,  0.562, -0.024,  0.018,  0.106),
    "H": ( 0.023, -0.177,  0.041,  0.280, -0.021),
    "I": (-0.353,  0.071, -0.088, -0.195, -0.107),
    "L": (-0.267,  0.018, -0.265, -0.274,  0.206),
    "K": ( 0.243, -0.339, -0.044, -0.325, -0.027),
    "M": (-0.239, -0.141, -0.155,  0.321,  0.077),
    "F": (-0.329, -0.023,  0.072, -0.002,  0.208),
    "P": ( 0.173,  0.286,  0.407, -0.215,  0.384),
    "S": ( 0.199,  0.238, -0.015, -0.068, -0.196),
    "T": ( 0.068,  0.147, -0.015, -0.132, -0.274),
    "W": (-0.296, -0.186,  0.389,  0.083,  0.297),
    "Y": (-0.141, -0.057,  0.425, -0.096, -0.091),
    "V": (-0.274,  0.136, -0.187, -0.196, -0.299),
}


def extract_acc_allertop(sequence: str, max_lag: int = 5) -> np.ndarray:
    """Compute Auto- and Cross-Covariance (ACC) over 5 E-descriptors (25 * max_lag features)."""
    seq = "".join(sequence.split()).upper().rstrip("*")
    mat = np.array([E_DESCRIPTORS[aa] for aa in seq], dtype=float)
    length = mat.shape[0]
    feats: list[float] = []
    for lag in range(1, max_lag + 1):
        if length <= lag:
            feats.extend([0.0] * 25)
            continue
        cov = (mat[:-lag].T @ mat[lag:]) / (length - lag)
        feats.extend(cov.ravel().tolist())
    return np.asarray(feats, dtype=float)


def extract_dpc(sequence: str) -> np.ndarray:
    """Compute 400-dim Dipeptide Composition (AlgPred 2.0 DPC representation)."""
    seq = "".join(sequence.split()).upper().rstrip("*")
    idx = {aa: i for i, aa in enumerate(AMINO_ACID_ORDER)}
    counts = np.zeros((20, 20), dtype=float)
    length = len(seq)
    if length > 1:
        for a, b in zip(seq[:-1], seq[1:]):
            counts[idx[a], idx[b]] += 1.0
        counts /= (length - 1)
    return counts.ravel()
