"""Step 01: Clean, merge 4 sources (Paper + UniProt + AllerTOP v.2 + plant_allergens_cleaned.fasta),
deduplicate (~95% feature-space clustering + cross-label conflict check),
balance labels 50/50 using allergen-family-screened AllerTOP v.2 plant negatives distributed
round-robin across 5 plant species, and export audit log, checklist, external FASTA, and CV splits.

Outputs in `data/processed/`:
  - dataset_1426.csv          (713 pos / 713 neg = exact 50.0% / 50.0%)
  - checklist_1426.csv        (all plant species breakdown + total)
  - dropped_samples_log.csv   (complete per-stage audit log)
  - external_test_798.fasta   (exact amino-acid FASTA for all 798 non-paper samples)
  - splits.json               (deterministic Stratified 5x5, Species-Group 5F, External splits)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    FEATURE_COLUMNS,
    RANDOM_SEED,
    RAW_ALLERTOP_NEG,
    RAW_ALLERTOP_POS,
    RAW_FASTA_NEG,
    RAW_FASTA_POS,
    RAW_PAPER_XLSX,
    RAW_PLANT_ALLERGENS_CLEANED,
    RAW_UNIPROT_CSV,
    SPECIES_VIETNAMESE,
)
from src.data_loader import load_raw_paper_dataset  # noqa: E402
from src.feature_extractor import AMINO_ACID_ORDER, extract_features, read_fasta  # noqa: E402

VALID_AA = set(AMINO_ACID_ORDER)
RGR_DEFS = {"RGR1": "ALIV", "RGR2": "G", "RGR3": "FMPW", "RGR4": "CNQST", "RGR5": "DEHKR"}

DROP_PAPER_NAMES = {
    "a16_celery": "Anomalous record excluded in audit",
    "a24_peanut": "Anomalous record excluded in audit",
    "a75_mushrooms": "Non-plant species (mushroom)",
    "na78_mushrooms": "Non-plant species (mushroom)",
}

BAD_POS_STRICT = {
    "Q6ZLB0", "W5X2N3", "Q9FSY7",
    "Q0DHB7", "Q10G40", "Q2QP13", "Q4PNY1", "Q4PR43", "Q4PR48", "Q4PR51", "Q4PR53", "Q5Z980", "Q6ZGU9",
    "P35792", "P35793", "Q05968", "Q9FSI9", "Q9LEH8", "P25985",
    "P19417", "P19418", "P27538", "P13239", "P14710", "P27047",
    "Q06930", "Q06931", "P17641", "P17642", "Q08697",
}

BAD_NEG_STRICT = {
    "P83332", "P83004", "P04149", "Q647H2", "C0HJZ1", "Q9SMH2",
    "Q43019", "A0AT32", "P81929", "P02870", "P01543", "Q9ST58",
    "Q9FRV1", "P48981", "P48978", "P83218", "Q02437", "P49236",
    "Q03773", "P13240", "Q2A783",
}

MUSHROOMS_UNIPROT = {"D8Q9M3", "Q9UW02", "Q9UW00", "Q8J2V8", "P28313", "B2ZRS9"}

ORG_TO_SPECIES = {
    "Prunus dulcis": "almond",
    "Fragaria ananassa": "ananassa",
    "Ananas comosus": "ananas",
    "Malus domestica": "apple",
    "Prunus armeniaca": "apricot",
    "Persea americana": "avocado",
    "Musa acuminata": "banana",
    "Hordeum vulgare": "barley",
    "Phaseolus vulgaris": "bean / beans",
    "Bertholletia excelsa": "brazilnut",
    "Fagopyrum esculentum": "buckwheat",
    "Daucus carota": "carota",
    "Daucus carota subsp. sativus": "carota",
    "Apium graveolens": "celery",
    "Prunus avium": "cherry",
    "Castanea sativa": "chestnut",
    "Zea mays": "corn",
    "Zea mays subsp. huehuetenangensis": "corn",
    "Vitis vinifera": "grapes",
    "Corylus avellana": "hazelnut",
    "Armoracia rusticana": "horseradish",
    "Brassica juncea": "juncea",
    "Actinidia chinensis": "kiwi",
    "Actinidia chinensis var. chinensis": "kiwi",
    "Actinidia deliciosa": "kiwi",
    "Lens culinaris": "lentils",
    "Lupinus albus": "lupin",
    "Litchi chinensis": "lychee",
    "Cucumis melo": "melon",
    "Cucumis melo var. conomon": "melon",
    "Morus alba": "mulberry",
    "Morus nigra": "mulberry",
    "Brassica napus": "napus",
    "Olea europaea": "olive",
    "Citrus sinensis": "orange",
    "Carica papaya": "papaya",
    "Petroselinum crispum": "parsley",
    "Pisum sativum": "pea",
    "Prunus persica": "peach",
    "Arachis hypogaea": "peanut",
    "Pyrus communis": "pear",
    "Carya illinoinensis": "pecan",
    "Capsicum annuum": "pepper",
    "Pistacia vera": "pistachio",
    "Prunus domestica": "plum",
    "Solanum tuberosum": "potato",
    "Brassica campestris": "rapa",
    "Rubus idaeus": "raspberry",
    "Oryza sativa subsp. indica": "rice",
    "Oryza sativa subsp. japonica": "rice",
    "Secale cereale": "rye",
    "Crocus sativus": "saffron",
    "Sesamum indicum": "sesame",
    "Sinapis alba": "sinap / finap",
    "Glycine max": "soybean",
    "Helianthus annuus": "sunflower",
    "Solanum lycopersicum": "tomato",
    "Juglans nigra": "walnut",
    "Juglans regia": "walnut",
    "Triticum aestivum": "wheat",
    "Vicia lenticula": "vicia_lenticula",
    "Vicia orientalis": "vicia_orientalis",
}

ALLERTOP_FOOD_PLANT_MAP = {
    "prunus dulcis": "almond", "amygdalus communis": "almond",
    "fragaria ananassa": "ananassa", "fragaria x ananassa": "ananassa",
    "ananas comosus": "ananas",
    "malus domestica": "apple", "malus x domestica": "apple", "malus pumila": "apple",
    "prunus armeniaca": "apricot",
    "persea americana": "avocado",
    "musa acuminata": "banana", "musa x paradisiaca": "banana",
    "hordeum vulgare": "barley",
    "phaseolus vulgaris": "bean / beans", "vigna radiata": "bean / beans",
    "bertholletia excelsa": "brazilnut",
    "fagopyrum esculentum": "buckwheat", "fagopyrum tataricum": "buckwheat",
    "daucus carota": "carota",
    "anacardium occidentale": "cashew",
    "apium graveolens": "celery",
    "prunus avium": "cherry",
    "castanea sativa": "chestnut",
    "zea mays": "corn",
    "vitis vinifera": "grapes",
    "corylus avellana": "hazelnut",
    "armoracia rusticana": "horseradish",
    "brassica juncea": "juncea",
    "actinidia chinensis": "kiwi", "actinidia deliciosa": "kiwi",
    "lens culinaris": "lentils",
    "lupinus albus": "lupin", "lupinus angustifolius": "lupin", "lupinus luteus": "lupin",
    "litchi chinensis": "lychee",
    "cucumis melo": "melon",
    "morus alba": "mulberry", "morus nigra": "mulberry",
    "brassica napus": "napus",
    "olea europaea": "olive",
    "citrus sinensis": "orange", "citrus reticulata": "orange", "citrus limon": "orange",
    "carica papaya": "papaya",
    "petroselinum crispum": "parsley",
    "pisum sativum": "pea",
    "prunus persica": "peach",
    "arachis hypogaea": "peanut",
    "pyrus communis": "pear", "pyrus pyrifolia": "pear",
    "carya illinoinensis": "pecan",
    "capsicum annuum": "pepper", "capsicum chinense": "pepper",
    "pistacia vera": "pistachio",
    "prunus domestica": "plum",
    "solanum tuberosum": "potato",
    "brassica rapa": "rapa", "brassica campestris": "rapa",
    "rubus idaeus": "raspberry",
    "oryza sativa": "rice", "oryza glaberrima": "rice",
    "secale cereale": "rye",
    "crocus sativus": "saffron",
    "sesamum indicum": "sesame",
    "sinapis alba": "sinap / finap",
    "glycine max": "soybean",
    "helianthus annuus": "sunflower",
    "solanum lycopersicum": "tomato", "lycopersicon esculentum": "tomato",
    "juglans regia": "walnut", "juglans nigra": "walnut",
    "triticum aestivum": "wheat", "triticum turgidum": "wheat", "triticum durum": "wheat",
    "triticum monococcum": "wheat", "triticum dicoccoides": "wheat", "triticum kiharae": "wheat",
    "triticum sp.": "wheat", "aegilops longissima": "wheat",
}

ALLERTOP_IUIS_PREFIX_MAP = {
    "mal d": "apple", "pru p": "peach", "pru av": "cherry", "pru ar": "apricot", "pru du": "almond", "pru d": "plum",
    "ara h": "peanut", "gly m": "soybean", "tri a": "wheat", "hor v": "barley", "ory s": "rice", "zea m": "corn",
    "cor a": "hazelnut", "jug r": "walnut", "jug n": "walnut", "ana o": "cashew", "pis v": "pistachio", "ber e": "brazilnut",
    "car i": "pecan", "ses i": "sesame", "sin a": "sinap / finap", "bra j": "juncea", "bra n": "napus", "bra r": "rapa",
    "act d": "kiwi", "act c": "kiwi", "api g": "celery", "dau c": "carota", "fra a": "ananassa", "mus a": "banana", "mus xp": "banana",
    "pers a": "avocado", "ana c": "ananas", "cuc m": "melon", "cit s": "orange", "sol t": "potato", "sol l": "tomato", "lyc e": "tomato",
    "cap a": "pepper", "ole e": "olive", "fag e": "buckwheat", "len c": "lentils", "lup a": "lupin", "lup an": "lupin", "pis s": "pea",
    "pha v": "bean / beans", "vig r": "bean / beans", "pyr c": "pear", "cas s": "chestnut", "vit v": "grapes", "rub i": "raspberry",
    "sec c": "rye", "hel a": "sunflower", "car p": "papaya", "cro s": "saffron",
}

NEG_ALLERGEN_FAMILY_RE = re.compile(
    r"gliadin|glutenin|prolamin|lipid[- ]transfer|\bltp\b|amylase.{0,15}inhibitor|trypsin inhibitor|"
    r"profilin|thaumatin|peroxidase|serpin|thioredoxin|globulin|albumin|allergen|pathogenesis-related|"
    r"chitinase|defensin|vicilin|legumin|seed storage|puroindoline|tri a\s*\d|germin|pectinesterase|polygalacturonase",
    re.I,
)


def extract_paper_species(name: str) -> str:
    """Normalize species token from Nedyalkova Table S1 protein identifier."""
    s = re.sub(r"^(na|a)\d+_?\s*", "", str(name).strip()).lower()
    mapping = {
        "bean": "bean / beans",
        "beans": "bean / beans",
        "beans mung": "bean / beans",
        "chery": "cherry",
        "oringe": "orange",
        "olives": "olive",
        "peas": "pea",
        "potatos": "potato",
        "sinap": "sinap / finap",
        "finap": "sinap / finap",
        "hinap": "sinap / finap",
        "soy": "soybean",
        "soybeans": "soybean",
        "tomatot": "tomato",
        "vine": "grapes",
        "lici": "lychee",
        "leafy vegetables": "khac (leafy vegetables, ricin, sea tree, tropic plant)",
        "ricin": "khac (leafy vegetables, ricin, sea tree, tropic plant)",
        "sea tree": "khac (leafy vegetables, ricin, sea tree, tropic plant)",
        "tropic plant": "khac (leafy vegetables, ricin, sea tree, tropic plant)",
    }
    return mapping.get(s, s)


def detect_allertop_food_plant(header: str) -> str | None:
    """Detect whether a FASTA header belongs to one of the 55 canonical food plants."""
    h_low = header.lower()
    if "virus" in h_low:
        return None
    for sci, sp in ALLERTOP_FOOD_PLANT_MAP.items():
        if sci in h_low:
            return sp
    for pref, sp in ALLERTOP_IUIS_PREFIX_MAP.items():
        if re.search(r"\b" + re.escape(pref) + r"\s*\d", h_low):
            return sp
    return None


def parse_any_plant_species(header: str) -> str:
    """Resolve species name to canonical food plant if matched, else scientific species tag."""
    sp = detect_allertop_food_plant(header)
    if sp is not None:
        return sp
    m_os = re.search(r"OS=([A-Za-z]+ [a-z]+)", header)
    m_br = re.search(r"\[([^\]]+)\]\s*$", header)
    if m_os:
        return m_os.group(1).strip().lower()
    if m_br:
        return m_br.group(1).strip().lower()
    return "other_plant"


def make_prefixed_id(prefix: str, header: str, idx: int) -> str:
    """Create a clean unique sample identifier from FASTA header."""
    parts = header.split("|")
    if len(parts) >= 4 and parts[0] == "gi":
        token = parts[3].split(".")[0]
    elif len(parts) >= 2 and parts[0] in ("sp", "tr"):
        token = parts[1].split(".")[0]
    else:
        token = header.split()[0].replace("|", "_")
    token = re.sub(r"[^A-Za-z0-9_.-]+", "", token)[:24]
    return f"{prefix}_{token}_{idx}"


def cluster_feature_space_95(
    df: pd.DataFrame,
    aac_l1_thresh: float = 0.10,
    van_rel_thresh: float = 0.05,
    conflict_aac_thresh: float = 0.04,
    conflict_van_thresh: float = 0.02,
    conflict_mode: str = "keep_first",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Approximate feature-space redundancy reduction (~95% similarity) with cross-label check."""
    aac_cols = [f"AAC{i}" for i in range(1, 21)]
    aac_m = df[aac_cols].to_numpy(dtype=float)
    van_v = df["VAN"].to_numpy(dtype=float)
    lbl_v = df["allergen_label"].to_numpy(dtype=int)
    names_v = df["names"].to_numpy()
    species_v = df["Ten_goc"].to_numpy()
    sources_v = df["source"].to_numpy()

    keep_idx: list[int] = []
    drop_from_keep: set[int] = set()
    dropped_records: list[dict[str, Any]] = []

    for i in range(len(df)):
        is_redundant = False
        for k in keep_idx:
            if k in drop_from_keep:
                continue

            van_diff = abs(van_v[i] - van_v[k]) / max(van_v[i], van_v[k], 1e-8)
            aac_l1 = float(np.sum(np.abs(aac_m[i] - aac_m[k])))

            if lbl_v[i] == lbl_v[k]:
                if van_diff <= van_rel_thresh and aac_l1 <= aac_l1_thresh:
                    dropped_records.append({
                        "sample_id": names_v[i],
                        "source": sources_v[i],
                        "species": species_v[i],
                        "protein_name": "",
                        "allergen_label": int(lbl_v[i]),
                        "stage": "feature_space_cluster_95",
                        "reason": (
                            f"Redundant same-label cluster with {names_v[k]} "
                            f"(aac_L1={aac_l1:.5f}, van_diff={van_diff:.5f})"
                        ),
                    })
                    is_redundant = True
                    break
            else:
                if van_diff <= conflict_van_thresh and aac_l1 <= conflict_aac_thresh:
                    dropped_records.append({
                        "sample_id": names_v[i],
                        "source": sources_v[i],
                        "species": species_v[i],
                        "protein_name": "",
                        "allergen_label": int(lbl_v[i]),
                        "stage": "feature_space_cross_label_conflict",
                        "reason": (
                            f"Cross-label conflict with {names_v[k]} (label={int(lbl_v[k])}, "
                            f"aac_L1={aac_l1:.5f}, van_diff={van_diff:.5f}, action={conflict_mode})"
                        ),
                    })
                    if conflict_mode == "drop_both":
                        drop_from_keep.add(k)
                    is_redundant = True
                    break

        if not is_redundant:
            keep_idx.append(i)

    final_idx = [idx for idx in keep_idx if idx not in drop_from_keep]
    return df.iloc[final_idx].reset_index(drop=True), dropped_records


def build_splits(df_final: pd.DataFrame, seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Generate deterministic stratified, species-grouped, and cross-source splits."""
    y = df_final["allergen_label"].to_numpy(dtype=int)
    groups = df_final["Ten_goc"].to_numpy()
    sources = df_final["source"].to_numpy()

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    rep_folds = [
        {"fold_id": idx, "repeat": idx // 5, "fold": idx % 5, "train": tr.tolist(), "test": te.tolist()}
        for idx, (tr, te) in enumerate(rskf.split(df_final, y))
    ]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    grp_folds = [
        {"fold": idx, "train": tr.tolist(), "test": te.tolist()}
        for idx, (tr, te) in enumerate(sgkf.split(df_final, y, groups=groups))
    ]

    paper_idx = np.where(sources == "paper")[0].tolist()
    uniprot_idx = np.where(sources == "uniprot")[0].tolist()
    allertop_idx = np.where(sources == "allertop")[0].tolist()
    pac_idx = np.where(sources == "plant_allergens_cleaned")[0].tolist()
    external_idx = np.where(sources != "paper")[0].tolist()

    return {
        "seed": seed,
        "n_samples": int(len(df_final)),
        "stratified_5fold": rep_folds[:5],
        "repeated_stratified_5x5": rep_folds,
        "species_group_5fold": grp_folds,
        "external_paper_to_external": {
            "train": paper_idx,
            "test": external_idx,
            "n_train": len(paper_idx),
            "n_test": len(external_idx),
        },
        "external_paper_to_uniprot": {
            "train": paper_idx,
            "test": uniprot_idx,
            "n_train": len(paper_idx),
            "n_test": len(uniprot_idx),
        },
        "external_paper_to_allertop": {
            "train": paper_idx,
            "test": allertop_idx,
            "n_train": len(paper_idx),
            "n_test": len(allertop_idx),
        },
        "external_paper_to_pac": {
            "train": paper_idx,
            "test": pac_idx,
            "n_train": len(paper_idx),
            "n_test": len(pac_idx),
        },
    }


def _export_external_fasta(
    df_final: pd.DataFrame,
    known_seqs: dict[str, str],
    out_fasta_path: Path,
    uniprot_fasta_pos: Path = RAW_FASTA_POS,
    uniprot_fasta_neg: Path = RAW_FASTA_NEG,
) -> int:
    """Export exact amino-acid FASTA for all non-paper samples."""
    feature_cols = list(FEATURE_COLUMNS)
    uni_records: list[tuple[str, str, np.ndarray]] = []
    for p in (uniprot_fasta_pos, uniprot_fasta_neg):
        for hdr, seq in read_fasta(p):
            f = extract_features(seq)
            uni_records.append((hdr, seq, np.array([f[c] for c in feature_cols], dtype=float)))
    uni_mat = np.vstack([v for _, _, v in uni_records])

    count = 0
    with out_fasta_path.open("w", encoding="utf-8", newline="\n") as fh:
        for _, row in df_final[df_final["source"] != "paper"].iterrows():
            name = str(row["names"])
            sp = str(row["Ten_goc"])
            src = str(row["source"])
            lbl = int(row["allergen_label"])
            if name in known_seqs:
                seq = known_seqs[name]
            else:
                vec = row[feature_cols].to_numpy(dtype=float)
                diffs = np.max(np.abs(uni_mat - vec), axis=1)
                best = int(np.argmin(diffs))
                if diffs[best] >= 1e-5:
                    raise RuntimeError(f"Could not recover FASTA sequence for sample {name}")
                seq = uni_records[best][1]
            fh.write(f">{name} source={src} species={sp} allergen_label={lbl}\n")
            for start in range(0, len(seq), 80):
                fh.write(seq[start:start + 80] + "\n")
            count += 1
    return count


def prepare_all_data(
    paper_xlsx: str | Path = RAW_PAPER_XLSX,
    uniprot_csv: str | Path = RAW_UNIPROT_CSV,
    allertop_pos_fasta: str | Path = RAW_ALLERTOP_POS,
    allertop_neg_fasta: str | Path = RAW_ALLERTOP_NEG,
    pac_fasta: str | Path = RAW_PLANT_ALLERGENS_CLEANED,
    output_dir: str | Path = DATA_PROCESSED_DIR,
    min_seq_len: int = 30,
) -> dict[str, Any]:
    """Execute end-to-end 4-source cleaning, deduplication, 50/50 balancing, audit, and split export."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = list(FEATURE_COLUMNS)
    aac_cols = [f"AAC{i}" for i in range(1, 21)]
    base_cols = ["names", "Ten_goc", "source", "allergen_label", *feature_cols]
    audit_log: list[dict[str, Any]] = []
    known_seqs: dict[str, str] = {}

    # 1. Clean paper_dataset.xlsx (954 -> 854)
    df_xls = load_raw_paper_dataset(paper_xlsx)
    bad_rgr = np.zeros(len(df_xls), dtype=bool)
    for rgr, aas in RGR_DEFS.items():
        pred = sum(df_xls[f"AAC{AMINO_ACID_ORDER.index(aa) + 1}"] for aa in aas)
        bad_rgr |= np.abs(df_xls[rgr] - pred) > 1e-4

    for _, row in df_xls[bad_rgr].iterrows():
        audit_log.append({
            "sample_id": row["names"],
            "source": "paper",
            "species": extract_paper_species(row["names"]),
            "protein_name": "",
            "allergen_label": int(row["allergen_label"]),
            "stage": "paper_rgr_error",
            "reason": "RGR column disagrees with sum of constituent AAC columns (>1e-4)",
        })

    is_drop_name = df_xls["names"].isin(DROP_PAPER_NAMES) & ~bad_rgr
    for _, row in df_xls[is_drop_name].iterrows():
        audit_log.append({
            "sample_id": row["names"],
            "source": "paper",
            "species": extract_paper_species(row["names"]),
            "protein_name": "",
            "allergen_label": int(row["allergen_label"]),
            "stage": "paper_non_plant_or_anomaly",
            "reason": DROP_PAPER_NAMES[row["names"]],
        })

    df_xls_filtered = df_xls[~bad_rgr & ~df_xls["names"].isin(DROP_PAPER_NAMES)].copy()
    dup_mask_xls = df_xls_filtered.duplicated(subset=feature_cols, keep="first")
    for _, row in df_xls_filtered[dup_mask_xls].iterrows():
        audit_log.append({
            "sample_id": row["names"],
            "source": "paper",
            "species": extract_paper_species(row["names"]),
            "protein_name": "",
            "allergen_label": int(row["allergen_label"]),
            "stage": "paper_internal_duplicate",
            "reason": "Exact duplicate 79-feature vector within paper_dataset.xlsx",
        })
    df_xls_clean = df_xls_filtered[~dup_mask_xls].reset_index(drop=True)
    df_xls_clean["Ten_goc"] = df_xls_clean["names"].apply(extract_paper_species)
    df_xls_clean["source"] = "paper"

    # 2. Clean all_species_model_input.csv (473 -> 285)
    df_new = pd.read_csv(uniprot_csv)
    for col in feature_cols:
        df_new[col] = pd.to_numeric(df_new[col], errors="raise")

    overlap = pd.merge(
        df_new[["accession"] + feature_cols].round(5),
        df_xls[feature_cols].round(5).drop_duplicates(subset=feature_cols),
        on=feature_cols,
        how="inner",
    )
    overlap_accs = set(overlap["accession"])
    for _, row in df_new[df_new["accession"].isin(overlap_accs)].iterrows():
        audit_log.append({
            "sample_id": row["accession"],
            "source": "uniprot",
            "species": ORG_TO_SPECIES.get(row["organism"], str(row["organism"])),
            "protein_name": row.get("protein_name", ""),
            "allergen_label": int(row["allergen_label"]),
            "stage": "uniprot_overlap_paper",
            "reason": "Exact 5-decimal 79-feature match with paper_dataset.xlsx",
        })

    df_new_no_ov = df_new[~df_new["accession"].isin(overlap_accs)].copy()
    dup_mask_new = df_new_no_ov.duplicated(subset=feature_cols, keep="first")
    for _, row in df_new_no_ov[dup_mask_new].iterrows():
        audit_log.append({
            "sample_id": row["accession"],
            "source": "uniprot",
            "species": ORG_TO_SPECIES.get(row["organism"], str(row["organism"])),
            "protein_name": row.get("protein_name", ""),
            "allergen_label": int(row["allergen_label"]),
            "stage": "uniprot_internal_duplicate",
            "reason": "Exact duplicate 79-feature vector within UniProt dataset",
        })
    df_new_342 = df_new_no_ov[~dup_mask_new].copy()

    for _, row in df_new_342.iterrows():
        acc = row["accession"]
        sp = ORG_TO_SPECIES.get(row["organism"], str(row["organism"]))
        pname = row.get("protein_name", "")
        if acc in BAD_POS_STRICT:
            audit_log.append({
                "sample_id": acc,
                "source": "uniprot",
                "species": sp,
                "protein_name": pname,
                "allergen_label": int(row["allergen_label"]),
                "stage": "uniprot_label_noise_pos",
                "reason": "Excluded positive label noise (generic keyword match without confirmed allergen status)",
            })
        elif acc in BAD_NEG_STRICT:
            audit_log.append({
                "sample_id": acc,
                "source": "uniprot",
                "species": sp,
                "protein_name": pname,
                "allergen_label": int(row["allergen_label"]),
                "stage": "uniprot_label_noise_neg",
                "reason": "Excluded negative label noise (belongs to known allergenic protein family)",
            })
        elif acc in MUSHROOMS_UNIPROT:
            audit_log.append({
                "sample_id": acc,
                "source": "uniprot",
                "species": sp,
                "protein_name": pname,
                "allergen_label": int(row["allergen_label"]),
                "stage": "uniprot_non_plant_mushroom",
                "reason": "Non-plant species (mushroom)",
            })

    df_new_clean = df_new_342[
        ~df_new_342["accession"].isin(BAD_POS_STRICT | BAD_NEG_STRICT | MUSHROOMS_UNIPROT)
    ].copy()
    df_new_clean["Ten_goc"] = df_new_clean["organism"].map(ORG_TO_SPECIES)
    df_new_clean["source"] = "uniprot"
    df_new_out = df_new_clean.rename(columns={"accession": "names"})

    df_merged_base = pd.concat([df_xls_clean[base_cols], df_new_out[base_cols]], ignore_index=True)
    df_854, drops_base = cluster_feature_space_95(df_merged_base)
    audit_log.extend(drops_base)

    # 3. Integrate AllerTOP v.2 food-plant positives (len >= 30) -> +115
    allertop_pos_rows: list[dict[str, Any]] = []
    pos_idx = 0
    for hdr, seq in read_fasta(allertop_pos_fasta):
        sp = detect_allertop_food_plant(hdr)
        if sp is None:
            continue
        pos_idx += 1
        sid = make_prefixed_id("allertop_pos", hdr, pos_idx)
        seq_clean = "".join(seq.split()).upper().rstrip("*")
        if len(seq_clean) < min_seq_len:
            audit_log.append({
                "sample_id": sid,
                "source": "allertop",
                "species": sp,
                "protein_name": hdr[:120],
                "allergen_label": 1,
                "stage": "allertop_short_fragment",
                "reason": f"Sequence length {len(seq_clean)} < {min_seq_len} aa",
            })
            continue
        feats = extract_features(seq_clean)
        known_seqs[sid] = seq_clean
        allertop_pos_rows.append({
            "names": sid,
            "Ten_goc": sp,
            "source": "allertop",
            "allergen_label": 1,
            **feats,
        })

    df_plus_at_pos, drops_at_pos = cluster_feature_space_95(
        pd.concat([df_854, pd.DataFrame(allertop_pos_rows, columns=base_cols)], ignore_index=True)
    )
    audit_log.extend(drops_at_pos)

    # 4. Balance wheat 1:1 with clean AllerTOP wheat negatives -> +34 (reaches 1,003)
    wheat_pos_cnt = int(((df_plus_at_pos["Ten_goc"] == "wheat") & (df_plus_at_pos["allergen_label"] == 1)).sum())
    wheat_neg_cnt = int(((df_plus_at_pos["Ten_goc"] == "wheat") & (df_plus_at_pos["allergen_label"] == 0)).sum())
    need_wheat_neg = max(0, wheat_pos_cnt - wheat_neg_cnt)

    keep_aac = df_plus_at_pos[aac_cols].to_numpy(dtype=float).tolist()
    keep_van = df_plus_at_pos["VAN"].to_numpy(dtype=float).tolist()
    keep_lbl = df_plus_at_pos["allergen_label"].to_numpy(dtype=int).tolist()
    keep_names = df_plus_at_pos["names"].to_numpy().tolist()

    used_allertop_neg_indices: set[int] = set()
    accepted_wheat_neg_rows: list[dict[str, Any]] = []
    all_allertop_neg_candidates: dict[str, list[tuple[int, str, str]]] = {}

    for neg_idx, (hdr, seq) in enumerate(read_fasta(allertop_neg_fasta), start=1):
        sp = detect_allertop_food_plant(hdr)
        if sp is None:
            continue
        seq_clean = "".join(seq.split()).upper().rstrip("*")
        sid = make_prefixed_id("allertop_neg", hdr, neg_idx)
        if len(seq_clean) < min_seq_len:
            audit_log.append({
                "sample_id": sid,
                "source": "allertop",
                "species": sp,
                "protein_name": hdr[:120],
                "allergen_label": 0,
                "stage": "allertop_short_fragment",
                "reason": f"Sequence length {len(seq_clean)} < {min_seq_len} aa",
            })
            continue
        if set(seq_clean) - VALID_AA:
            audit_log.append({
                "sample_id": sid,
                "source": "allertop",
                "species": sp,
                "protein_name": hdr[:120],
                "allergen_label": 0,
                "stage": "allertop_invalid_aa",
                "reason": "Contains non-standard amino acid symbol",
            })
            continue
        if NEG_ALLERGEN_FAMILY_RE.search(hdr):
            audit_log.append({
                "sample_id": sid,
                "source": "allertop",
                "species": sp,
                "protein_name": hdr[:120],
                "allergen_label": 0,
                "stage": "allertop_allergen_family_neg_screen",
                "reason": "Excluded potential hidden plant allergen family member from negative pool",
            })
            continue

        all_allertop_neg_candidates.setdefault(sp, []).append((neg_idx, hdr, seq_clean))

        if sp == "wheat" and len(accepted_wheat_neg_rows) < need_wheat_neg:
            feats = extract_features(seq_clean)
            a_vec = np.array([feats[c] for c in aac_cols], dtype=float)
            v_val = float(feats["VAN"])
            A_arr = np.asarray(keep_aac, dtype=float)
            V_arr = np.asarray(keep_van, dtype=float)
            L_arr = np.asarray(keep_lbl, dtype=int)
            l1 = np.sum(np.abs(A_arr - a_vec), axis=1)
            vd = np.abs(V_arr - v_val) / np.maximum(np.maximum(V_arr, v_val), 1e-8)

            same_hit = np.where((L_arr == 0) & (l1 <= 0.10) & (vd <= 0.05))[0]
            if len(same_hit) > 0:
                k = int(same_hit[0])
                audit_log.append({
                    "sample_id": sid,
                    "source": "allertop",
                    "species": sp,
                    "protein_name": hdr[:120],
                    "allergen_label": 0,
                    "stage": "feature_space_cluster_95",
                    "reason": f"Redundant same-label cluster with {keep_names[k]} (aac_L1={l1[k]:.5f}, van_diff={vd[k]:.5f})",
                })
                used_allertop_neg_indices.add(neg_idx)
                continue

            conf_hit = np.where((L_arr == 1) & (l1 <= 0.04) & (vd <= 0.02))[0]
            if len(conf_hit) > 0:
                k = int(conf_hit[0])
                audit_log.append({
                    "sample_id": sid,
                    "source": "allertop",
                    "species": sp,
                    "protein_name": hdr[:120],
                    "allergen_label": 0,
                    "stage": "feature_space_cross_label_conflict",
                    "reason": f"Cross-label conflict with {keep_names[k]} (label=1, aac_L1={l1[k]:.5f}, van_diff={vd[k]:.5f})",
                })
                used_allertop_neg_indices.add(neg_idx)
                continue

            used_allertop_neg_indices.add(neg_idx)
            keep_aac.append(a_vec.tolist())
            keep_van.append(v_val)
            keep_lbl.append(0)
            keep_names.append(sid)
            known_seqs[sid] = seq_clean
            accepted_wheat_neg_rows.append({
                "names": sid,
                "Ten_goc": sp,
                "source": "allertop",
                "allergen_label": 0,
                **feats,
            })

    df_1003 = pd.concat(
        [df_plus_at_pos, pd.DataFrame(accepted_wheat_neg_rows, columns=base_cols)],
        ignore_index=True,
    )

    # 5. Integrate plant_allergens_cleaned.fasta (+273 non-redundant plant allergens)
    pac_rows: list[dict[str, Any]] = []
    for pac_idx, (hdr, seq) in enumerate(read_fasta(pac_fasta), start=1):
        sid = make_prefixed_id("pac", hdr, pac_idx)
        sp = parse_any_plant_species(hdr)
        seq_clean = "".join(seq.split()).upper().rstrip("*")
        if len(seq_clean) < min_seq_len:
            audit_log.append({
                "sample_id": sid,
                "source": "plant_allergens_cleaned",
                "species": sp,
                "protein_name": hdr[:120],
                "allergen_label": 1,
                "stage": "pac_short_fragment",
                "reason": f"Sequence length {len(seq_clean)} < {min_seq_len} aa",
            })
            continue
        if set(seq_clean) - VALID_AA:
            audit_log.append({
                "sample_id": sid,
                "source": "plant_allergens_cleaned",
                "species": sp,
                "protein_name": hdr[:120],
                "allergen_label": 1,
                "stage": "pac_invalid_aa",
                "reason": "Contains non-standard amino acid symbol",
            })
            continue

        feats = extract_features(seq_clean)
        a_vec = np.array([feats[c] for c in aac_cols], dtype=float)
        v_val = float(feats["VAN"])
        A_arr = np.asarray(keep_aac, dtype=float)
        V_arr = np.asarray(keep_van, dtype=float)
        L_arr = np.asarray(keep_lbl, dtype=int)
        l1 = np.sum(np.abs(A_arr - a_vec), axis=1)
        vd = np.abs(V_arr - v_val) / np.maximum(np.maximum(V_arr, v_val), 1e-8)

        same_hit = np.where((L_arr == 1) & (l1 <= 0.10) & (vd <= 0.05))[0]
        if len(same_hit) > 0:
            k = int(same_hit[0])
            audit_log.append({
                "sample_id": sid,
                "source": "plant_allergens_cleaned",
                "species": sp,
                "protein_name": hdr[:120],
                "allergen_label": 1,
                "stage": "feature_space_cluster_95",
                "reason": f"Redundant same-label cluster with {keep_names[k]} (aac_L1={l1[k]:.5f}, van_diff={vd[k]:.5f})",
            })
            continue

        conf_hit = np.where((L_arr == 0) & (l1 <= 0.04) & (vd <= 0.02))[0]
        if len(conf_hit) > 0:
            k = int(conf_hit[0])
            audit_log.append({
                "sample_id": sid,
                "source": "plant_allergens_cleaned",
                "species": sp,
                "protein_name": hdr[:120],
                "allergen_label": 1,
                "stage": "feature_space_cross_label_conflict",
                "reason": f"Cross-label conflict with {keep_names[k]} (label=0, aac_L1={l1[k]:.5f}, van_diff={vd[k]:.5f})",
            })
            continue

        keep_aac.append(a_vec.tolist())
        keep_van.append(v_val)
        keep_lbl.append(1)
        keep_names.append(sid)
        known_seqs[sid] = seq_clean
        pac_rows.append({
            "names": sid,
            "Ten_goc": sp,
            "source": "plant_allergens_cleaned",
            "allergen_label": 1,
            **feats,
        })

    df_plus_pac = pd.concat([df_1003, pd.DataFrame(pac_rows, columns=base_cols)], ignore_index=True)

    # 6. Balance labels 50/50 by drawing clean AllerTOP plant negatives round-robin across all 5 species
    total_pos = int((df_plus_pac["allergen_label"] == 1).sum())
    total_neg = int((df_plus_pac["allergen_label"] == 0).sum())
    need_bal_neg = max(0, total_pos - total_neg)

    sp_order = ["wheat", "tomato", "potato", "pepper", "rice"]
    ptrs = {sp: 0 for sp in sp_order}
    bal_neg_rows: list[dict[str, Any]] = []
    bal_neg_by_sp: dict[str, int] = {}

    while len(bal_neg_rows) < need_bal_neg:
        progressed = False
        for sp in sp_order:
            if len(bal_neg_rows) >= need_bal_neg:
                break
            lst = all_allertop_neg_candidates.get(sp, [])
            while ptrs[sp] < len(lst):
                neg_idx, hdr, seq_clean = lst[ptrs[sp]]
                ptrs[sp] += 1
                if neg_idx in used_allertop_neg_indices:
                    continue
                used_allertop_neg_indices.add(neg_idx)
                sid = make_prefixed_id("allertop_bal_neg", hdr, neg_idx)

                feats = extract_features(seq_clean)
                a_vec = np.array([feats[c] for c in aac_cols], dtype=float)
                v_val = float(feats["VAN"])
                A_arr = np.asarray(keep_aac, dtype=float)
                V_arr = np.asarray(keep_van, dtype=float)
                L_arr = np.asarray(keep_lbl, dtype=int)
                l1 = np.sum(np.abs(A_arr - a_vec), axis=1)
                vd = np.abs(V_arr - v_val) / np.maximum(np.maximum(V_arr, v_val), 1e-8)

                same_hit = np.where((L_arr == 0) & (l1 <= 0.10) & (vd <= 0.05))[0]
                if len(same_hit) > 0:
                    k = int(same_hit[0])
                    audit_log.append({
                        "sample_id": sid,
                        "source": "allertop",
                        "species": sp,
                        "protein_name": hdr[:120],
                        "allergen_label": 0,
                        "stage": "feature_space_cluster_95",
                        "reason": f"Redundant same-label cluster with {keep_names[k]} (aac_L1={l1[k]:.5f}, van_diff={vd[k]:.5f})",
                    })
                    continue

                conf_hit = np.where((L_arr == 1) & (l1 <= 0.04) & (vd <= 0.02))[0]
                if len(conf_hit) > 0:
                    k = int(conf_hit[0])
                    audit_log.append({
                        "sample_id": sid,
                        "source": "allertop",
                        "species": sp,
                        "protein_name": hdr[:120],
                        "allergen_label": 0,
                        "stage": "feature_space_cross_label_conflict",
                        "reason": f"Cross-label conflict with {keep_names[k]} (label=1, aac_L1={l1[k]:.5f}, van_diff={vd[k]:.5f})",
                    })
                    continue

                keep_aac.append(a_vec.tolist())
                keep_van.append(v_val)
                keep_lbl.append(0)
                keep_names.append(sid)
                known_seqs[sid] = seq_clean
                bal_neg_rows.append({
                    "names": sid,
                    "Ten_goc": sp,
                    "source": "allertop",
                    "allergen_label": 0,
                    **feats,
                })
                bal_neg_by_sp[sp] = bal_neg_by_sp.get(sp, 0) + 1
                progressed = True
                break
        if not progressed:
            break

    # Log remaining unused clean AllerTOP negatives as balance-capped
    for sp in sp_order:
        for neg_idx, hdr, _ in all_allertop_neg_candidates.get(sp, []):
            if neg_idx not in used_allertop_neg_indices:
                audit_log.append({
                    "sample_id": make_prefixed_id("allertop_neg", hdr, neg_idx),
                    "source": "allertop",
                    "species": sp,
                    "protein_name": hdr[:120],
                    "allergen_label": 0,
                    "stage": "allertop_50_50_balance_cap",
                    "reason": f"Dataset 50/50 balance target ({total_pos}/{total_pos}) already reached",
                })

    df_final = pd.concat([df_plus_pac, pd.DataFrame(bal_neg_rows, columns=base_cols)], ignore_index=True)

    # Export cleaned dataset
    out_ds = out_dir / f"dataset_{len(df_final)}.csv"
    df_final.to_csv(out_ds, index=False)

    # Export audit log
    df_log = pd.DataFrame(audit_log)
    out_log = out_dir / "dropped_samples_log.csv"
    df_log.to_csv(out_log, index=False, encoding="utf-8-sig")

    # Export updated species checklist (55 canonical food plants + new plant/pollen species)
    counts = (
        df_final.groupby("Ten_goc")["allergen_label"]
        .agg(so_nhan_1=lambda s: int((s == 1).sum()), so_nhan_0=lambda s: int((s == 0).sum()), tong_cong="count")
        .reset_index()
    )
    canonical_rows = pd.DataFrame(
        [{"Ten_goc": k, "Ten_tieng_Viet": v} for k, v in SPECIES_VIETNAMESE.items()]
    ).merge(counts, on="Ten_goc", how="left").fillna({"so_nhan_1": 0, "so_nhan_0": 0, "tong_cong": 0})

    extra_species = counts[~counts["Ten_goc"].isin(SPECIES_VIETNAMESE)].copy()
    extra_species["Ten_tieng_Viet"] = "Thực vật bổ sung (phấn hoa / cây / khác)"
    extra_species = extra_species.sort_values(["tong_cong", "Ten_goc"], ascending=[False, True])
    extra_species = extra_species[["Ten_goc", "Ten_tieng_Viet", "so_nhan_1", "so_nhan_0", "tong_cong"]]

    res_check = pd.concat([canonical_rows, extra_species], ignore_index=True)
    for c in ["so_nhan_1", "so_nhan_0", "tong_cong"]:
        res_check[c] = res_check[c].astype(int)
    res_check.insert(0, "STT", range(1, len(res_check) + 1))
    tot_row = pd.DataFrame([{
        "STT": "",
        "Ten_goc": "TỔNG CỘNG",
        "Ten_tieng_Viet": "",
        "so_nhan_1": int(res_check["so_nhan_1"].sum()),
        "so_nhan_0": int(res_check["so_nhan_0"].sum()),
        "tong_cong": int(res_check["tong_cong"].sum()),
    }])
    checklist_final = pd.concat([res_check, tot_row], ignore_index=True)
    out_check = out_dir / f"checklist_{len(df_final)}.csv"
    checklist_final.to_csv(out_check, index=False, encoding="utf-8-sig")

    # Export exact external FASTA (all non-paper samples)
    n_ext = int((df_final["source"] != "paper").sum())
    out_fasta = out_dir / f"external_test_{n_ext}.fasta"
    _export_external_fasta(df_final, known_seqs, out_fasta)

    # Export deterministic CV & external splits
    splits = build_splits(df_final, seed=RANDOM_SEED)
    out_splits = out_dir / "splits.json"
    with out_splits.open("w", encoding="utf-8") as fh:
        json.dump(splits, fh, indent=2)

    return {
        "paper_raw": int(len(df_xls)),
        "paper_clean": int(len(df_xls_clean)),
        "uniprot_raw": int(len(df_new)),
        "uniprot_clean": int(len(df_new_clean)),
        "after_paper_uniprot_allertop_base": int(len(df_1003)),
        "pac_pos_added": int(len(pac_rows)),
        "allertop_bal_neg_added": int(len(bal_neg_rows)),
        "allertop_bal_neg_by_species": bal_neg_by_sp,
        "final_rows": int(len(df_final)),
        "label_counts": df_final["allergen_label"].value_counts().to_dict(),
        "source_counts": df_final["source"].value_counts().to_dict(),
        "unique_species": int(df_final["Ten_goc"].nunique()),
        "external_fasta_count": n_ext,
        "total_logged_drops": int(len(df_log)),
        "drop_stage_counts": df_log["stage"].value_counts().to_dict(),
    }


def main() -> None:
    summary = prepare_all_data()
    print("=== 4-Source Balanced Data Preparation Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
