"""Extract sequence descriptors from protein FASTA.

The feature groups and residue assignments follow Nedyalkova et al. (2023),
"Sequence-Based Prediction of Plant Allergenic Proteins", aligned with the
published Supplementary Table S1 dataset (`dataset.xlsx`). Frequencies are
reported as proportions (0..1), not percentages and not z-scores.

Example:
    python -m src.feature_extractor input.fasta --output features.csv
    python -m src.feature_extractor input.fasta --output features.csv \
        --aaindex-table data/aaindex-scales.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import math
from pathlib import Path
from typing import Iterator, Mapping


# Standard amino-acid order used by the paper's AAC descriptors. In particular,
# AAC2=R, AAC5=C, and AAC6=Q, matching the paper's feature-selection discussion.
AMINO_ACID_ORDER = "ARNDCQEGHILKMFPSTWYV"

ELECTRONIC_GROUPS: tuple[tuple[str, str], ...] = (
    ("ELC1", "DEPA"),   # electron donor
    ("ELC2", "VLI"),    # weak electron donor
    ("ELC3", "KNR"),    # electron acceptor
    ("ELC4", "FYMTQ"),  # weak electron acceptor
    ("ELC5", "GHWS"),   # neutral
    ("ELC6", "C"),      # special amino acid
)

# Used for HYD1 and HYD2 frequency descriptors (matches dataset.xlsx)
HYDROPHOBIC_RESIDUES = "ACFILMPVWY"
HYDROPHILIC_RESIDUES = "DEGHKNQRST"

# Used for ASA1 and ASA2 descriptors in dataset.xlsx (split by HYD > 0 vs HYD < 0,
# which includes Glycine 'G' in ASA1)
ASA1_RESIDUES = "ACFGILMPVWY"
ASA2_RESIDUES = "DEHKNQRST"

# Residue-group frequencies, aligned with the exact groups present in
# dataset.xlsx (RGR4 excludes V: CNQST, not CNQSTV).
R_GROUPS: tuple[tuple[str, str], ...] = (
    ("RGR1", "ALIV"),
    ("RGR2", "G"),
    ("RGR3", "FMPW"),
    ("RGR4", "CNQST"),
    ("RGR5", "DEHKR"),
)

REDUCED_GROUPS: tuple[tuple[str, str], ...] = (
    ("α", "KHR"),
    ("β", "DENQ"),
    ("γ", "C"),
    ("δ", "AGPST"),
    ("ε", "ILMV"),
    ("ζ", "FYW"),
)
REDUCED_SYMBOL: dict[str, str] = {
    residue: symbol for symbol, residues in REDUCED_GROUPS for residue in residues
}

COMPOSITION_FEATURE_COLUMNS = (
    tuple(f"AAC{i}" for i in range(1, 21))
    + tuple(f"ELC{i}" for i in range(1, 7))
    + ("HYD1", "HYD2")
)
RGR_FEATURE_COLUMNS = tuple(name for name, _ in R_GROUPS)
TGR_FEATURE_COLUMNS = tuple(f"TGR{i}" for i in range(1, 37))
AAINDEX_FEATURE_COLUMNS = (
    "HYS", "ASA1", "ASA2", "VAN", "GYR", "HDN", "PRT", "FLX", "CHR", "RNG"
)

# 79 aligned features, in the same order as the sealed processed datasets:
# AAC/ELC/HYD, HYS, RGR1..RGR5, TGR1..TGR36, ASA1, ASA2, VAN, GYR, HDN, PRT,
# FLX, CHR, RNG.
FEATURE_COLUMNS = (
    COMPOSITION_FEATURE_COLUMNS
    + ("HYS",)
    + RGR_FEATURE_COLUMNS
    + TGR_FEATURE_COLUMNS
    + AAINDEX_FEATURE_COLUMNS[1:]
)

# Table S1 values supplied for this project. Each tuple follows
# AMINO_ACID_ORDER = ARNDCQEGHILKMFPSTWYV.
_TABLE_S1_VALUES: dict[str, tuple[float, ...]] = {
    "HYD": (0.62, -2.53, -0.78, -0.9, 0.29, -0.74, -0.85, 0.48, -0.4, 1.38,
            1.06, -1.5, 0.64, 1.19, 0.12, -0.18, -0.05, 0.81, 0.26, 1.08),
    "ASA": (93.7, 250.4, 146.3, 142.6, 135.2, 177.7, 182.9, 52.6, 188.1, 182.2,
            173.7, 215.2, 197.6, 228.6, 0.0, 109.5, 142.1, 271.6, 239.9, 157.2),
    "VAN": (1.0, 6.13, 2.95, 2.78, 2.43, 3.95, 3.78, 0.0, 4.66, 4.0,
            4.0, 4.77, 4.43, 5.89, 2.72, 1.6, 2.6, 8.08, 6.47, 3.0),
    "GYR": (0.77, 2.38, 1.45, 1.43, 1.22, 1.75, 1.77, 0.58, 1.78, 1.56,
            1.54, 2.08, 1.8, 1.9, 1.25, 1.08, 1.24, 2.21, 2.13, 1.29),
    "PRT": (0.28, 0.1, 0.25, 0.21, 0.28, 0.35, 0.33, 0.17, 0.21, 0.82,
            1.0, 0.09, 0.74, 2.18, 0.39, 0.12, 0.21, 5.7, 1.26, 0.6),
    "FLX": (0.357, 0.529, 0.463, 0.511, 0.346, 0.493, 0.497, 0.544, 0.323, 0.462,
            0.365, 0.466, 0.295, 0.314, 0.509, 0.507, 0.444, 0.305, 0.42, 0.386),
    "CHR": (0.0, 1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "RNG": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0),
}

# AAindex FAUJ880109: number of hydrogen-bond donors in the side chain.
_HDN_VALUES = {
    "A": 0, "R": 4, "N": 2, "D": 1, "C": 0, "Q": 2, "E": 1,
    "G": 0, "H": 1, "I": 0, "L": 0, "K": 2, "M": 0, "F": 0,
    "P": 0, "S": 1, "T": 1, "W": 1, "Y": 1, "V": 0,
}

DEFAULT_AAINDEX_SCALES: dict[str, dict[str, float]] = {
    "HYS": dict(zip(AMINO_ACID_ORDER, _TABLE_S1_VALUES["HYD"])),
    "ASA1": {aa: _TABLE_S1_VALUES["ASA"][i] for i, aa in enumerate(AMINO_ACID_ORDER)
             if aa in ASA1_RESIDUES},
    "ASA2": {aa: _TABLE_S1_VALUES["ASA"][i] for i, aa in enumerate(AMINO_ACID_ORDER)
             if aa in ASA2_RESIDUES},
    **{
        feature: dict(zip(AMINO_ACID_ORDER, values))
        for feature, values in _TABLE_S1_VALUES.items()
        if feature != "HYD"
    },
    "HDN": _HDN_VALUES,
}


def _normalize_sequence(sequence: str) -> str:
    """Uppercase a sequence and reject symbols not defined by these descriptors."""
    normalized = "".join(sequence.split()).upper()
    if normalized.endswith("*"):
        normalized = normalized[:-1]
    if not normalized:
        raise ValueError("protein sequence is empty after removing a terminal stop marker")

    invalid = sorted(set(normalized) - set(AMINO_ACID_ORDER))
    if invalid:
        raise ValueError(
            "unsupported residue or symbol(s): " + ", ".join(repr(symbol) for symbol in invalid)
        )
    return normalized


def extract_aac_elc_hyd(sequence: str) -> dict[str, float]:
    """Return the 28 AAC/ELC/HYD frequency descriptors for one sequence."""
    normalized = _normalize_sequence(sequence)
    length = len(normalized)
    counts = Counter(normalized)

    features = {
        f"AAC{index}": counts[residue] / length
        for index, residue in enumerate(AMINO_ACID_ORDER, start=1)
    }
    features.update(
        {
            name: sum(counts[residue] for residue in residues) / length
            for name, residues in ELECTRONIC_GROUPS
        }
    )
    features["HYD1"] = sum(counts[residue] for residue in HYDROPHOBIC_RESIDUES) / length
    features["HYD2"] = sum(counts[residue] for residue in HYDROPHILIC_RESIDUES) / length

    return features


def extract_tgr_features(sequence: str) -> dict[str, float]:
    """Return the 36 TGR dipeptide reduced-alphabet descriptors."""
    normalized = _normalize_sequence(sequence)
    length = len(normalized)
    reduced = [REDUCED_SYMBOL[residue] for residue in normalized]
    pair_counts = Counter(zip(reduced, reduced[1:]))

    features: dict[str, float] = {}
    pair_index = 1
    for second_symbol, _ in REDUCED_GROUPS:
        for first_symbol, _ in REDUCED_GROUPS:
            name = f"TGR{pair_index}"
            features[name] = pair_counts[(first_symbol, second_symbol)] / (length - 1) if length > 1 else 0.0
            pair_index += 1
    return features


def extract_rgr_features(sequence: str) -> dict[str, float]:
    """Return the 5 residue-group frequency descriptors (RGR1..RGR5)."""
    normalized = _normalize_sequence(sequence)
    length = len(normalized)
    counts = Counter(normalized)
    return {
        name: sum(counts[residue] for residue in residues) / length
        for name, residues in R_GROUPS
    }


def load_aaindex_table(path: str | Path) -> dict[str, dict[str, float]]:
    """Load per-residue values for the ten AAindex-based descriptors."""
    table_path = Path(path)
    if not table_path.is_file():
        raise FileNotFoundError(f"AAindex table not found: {table_path}")
    values: dict[str, dict[str, float]] = {name: {} for name in AAINDEX_FEATURE_COLUMNS}
    with table_path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"feature", "residue", "value"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("AAindex CSV must have columns: feature,residue,value")
        for row_number, row in enumerate(reader, start=2):
            feature = row["feature"].strip()
            residue = row["residue"].strip().upper()
            if feature not in values:
                raise ValueError(f"unknown AAindex feature {feature!r} at CSV row {row_number}")
            if residue not in AMINO_ACID_ORDER:
                raise ValueError(f"invalid residue {residue!r} at CSV row {row_number}")
            try:
                value = float(row["value"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid numeric value at CSV row {row_number}") from error
            if not math.isfinite(value):
                raise ValueError(f"non-finite value at CSV row {row_number}")
            if residue in values[feature]:
                raise ValueError(f"duplicate {feature}/{residue} at CSV row {row_number}")
            values[feature][residue] = value

    missing = [
        f"{feature}/{residue}"
        for feature, mapping in values.items()
        for residue in (ASA1_RESIDUES if feature == "ASA1"
                        else ASA2_RESIDUES if feature == "ASA2"
                        else AMINO_ACID_ORDER)
        if residue not in mapping
    ]
    if missing:
        raise ValueError("AAindex table is incomplete; missing " + ", ".join(missing))
    return values


def extract_aaindex_features(
    sequence: str, scales: Mapping[str, Mapping[str, float]]
) -> dict[str, float]:
    """Sum configured amino-acid scales using Table S1 / dataset.xlsx rules."""
    normalized = _normalize_sequence(sequence)
    counts = Counter(normalized)
    missing_features = set(AAINDEX_FEATURE_COLUMNS) - set(scales)
    if missing_features:
        raise ValueError("missing AAindex scale(s): " + ", ".join(sorted(missing_features)))
    features: dict[str, float] = {}
    for feature in AAINDEX_FEATURE_COLUMNS:
        scale = scales[feature]
        residues = (
            ASA1_RESIDUES if feature == "ASA1"
            else ASA2_RESIDUES if feature == "ASA2"
            else AMINO_ACID_ORDER
        )
        missing_residues = set(residues) - set(scale)
        if missing_residues:
            raise ValueError(f"{feature} scale is missing residue(s): {''.join(sorted(missing_residues))}")
        features[feature] = sum(counts[residue] * float(scale[residue]) for residue in residues)
    return features


def extract_features(
    sequence: str, aaindex_scales: Mapping[str, Mapping[str, float]] | None = None
) -> dict[str, float]:
    """Extract the 79 aligned descriptors (including RGR1..RGR5) for a sequence."""
    features = extract_aac_elc_hyd(sequence)
    features.update(extract_rgr_features(sequence))
    features.update(extract_tgr_features(sequence))
    features.update(extract_aaindex_features(
        sequence, aaindex_scales if aaindex_scales is not None else DEFAULT_AAINDEX_SCALES
    ))
    return {col: features[col] for col in FEATURE_COLUMNS}


def read_fasta(path: str | Path) -> Iterator[tuple[str, str]]:
    """Yield ``(header, sequence)`` pairs from a multiline FASTA file."""
    fasta_path = Path(path)
    if not fasta_path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    header: str | None = None
    sequence_parts: list[str] = []
    with fasta_path.open("r", encoding="utf-8-sig") as fasta_file:
        for line_number, raw_line in enumerate(fasta_file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(sequence_parts)
                header = line[1:].strip()
                if not header:
                    raise ValueError(f"empty FASTA header at line {line_number}")
                sequence_parts = []
            else:
                if header is None:
                    raise ValueError(f"sequence data before the first FASTA header at line {line_number}")
                sequence_parts.append(line)

    if header is None:
        raise ValueError(f"no FASTA records found in {fasta_path}")
    yield header, "".join(sequence_parts)


def extract_fasta_to_csv(
    input_path: str | Path, output_path: str | Path,
    aaindex_table: str | Path | None = None,
) -> int:
    """Extract descriptors for every FASTA record and write a CSV."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    aaindex_scales = load_aaindex_table(aaindex_table) if aaindex_table else DEFAULT_AAINDEX_SCALES

    record_count = 0
    with output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=("sequence_id", *FEATURE_COLUMNS))
        writer.writeheader()
        for header, sequence in read_fasta(input_path):
            try:
                features = extract_features(sequence, aaindex_scales)
            except ValueError as error:
                raise ValueError(f"Invalid FASTA record {header!r}: {error}") from error
            writer.writerow({"sequence_id": header, **features})
            record_count += 1

    return record_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract amino-acid composition and physicochemical descriptors from protein FASTA."
    )
    parser.add_argument("fasta", help="input protein FASTA file")
    parser.add_argument("--output", "-o", required=True, help="output CSV path")
    parser.add_argument(
        "--aaindex-table", help="CSV with feature,residue,value mappings for all ten AAindex descriptors"
    )
    args = parser.parse_args()

    count = extract_fasta_to_csv(args.fasta, args.output, args.aaindex_table)
    print(f"Wrote {count} records with {len(FEATURE_COLUMNS)} features to {args.output}")


if __name__ == "__main__":
    main()