"""Central project configuration: paths, random seed, and feature groups."""

from __future__ import annotations

from pathlib import Path

from src.feature_extractor import (
    AAINDEX_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    RGR_FEATURE_COLUMNS,
    TGR_FEATURE_COLUMNS,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

DOCS_DIR = PROJECT_ROOT / "docs"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# Canonical data files
RAW_PAPER_XLSX = DATA_RAW_DIR / "paper_dataset.xlsx"
RAW_UNIPROT_CSV = DATA_RAW_DIR / "all_species_model_input.csv"
RAW_FASTA_POS = DATA_RAW_DIR / "all_species_balanced_positive.fasta"
RAW_FASTA_NEG = DATA_RAW_DIR / "all_species_balanced_negative.fasta"
RAW_ALLERTOP_POS = DATA_RAW_DIR / "allergens_dataset.fasta"
RAW_ALLERTOP_NEG = DATA_RAW_DIR / "non-allergens_dataset.fasta"
RAW_PLANT_ALLERGENS_CLEANED = DATA_RAW_DIR / "plant_allergens_cleaned.fasta"

CLEAN_DATASET_CSV = DATA_PROCESSED_DIR / "dataset_1426.csv"
CHECKLIST_CSV = DATA_PROCESSED_DIR / "checklist_1426.csv"
DROPPED_LOG_CSV = DATA_PROCESSED_DIR / "dropped_samples_log.csv"
SPLITS_JSON = DATA_PROCESSED_DIR / "splits.json"
EXTERNAL_FASTA = DATA_PROCESSED_DIR / "external_test_798.fasta"
CDHIT40_CLSTR = DATA_PROCESSED_DIR / "external_798_cdhit40.fasta.clstr"

RANDOM_SEED = 42

# Feature groups (total = 33 + 36 + 10 = 79, disjoint partition of FEATURE_COLUMNS)
AAC_COLS: tuple[str, ...] = tuple(f"AAC{i}" for i in range(1, 21))
ELC_COLS: tuple[str, ...] = tuple(f"ELC{i}" for i in range(1, 7))
HYD_COLS: tuple[str, ...] = ("HYD1", "HYD2")
RGR_COLS: tuple[str, ...] = RGR_FEATURE_COLUMNS

COMPOSITION_COLS: tuple[str, ...] = AAC_COLS + ELC_COLS + HYD_COLS + RGR_COLS
TGR_COLS: tuple[str, ...] = TGR_FEATURE_COLUMNS
AAINDEX_COLS: tuple[str, ...] = AAINDEX_FEATURE_COLUMNS

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "composition": COMPOSITION_COLS,
    "evolution_tgr": TGR_COLS,
    "physicochemical_aaindex": AAINDEX_COLS,
    "all_79": FEATURE_COLUMNS,
}

# Canonical species display names (Vietnamese) for reporting checklists
SPECIES_VIETNAMESE: dict[str, str] = {
    "almond": "Hạnh nhân",
    "ananassa": "Dâu tây",
    "ananas": "Dứa / Thơm",
    "apple": "Táo",
    "apricot": "Mơ",
    "avocado": "Bơ",
    "banana": "Chuối",
    "barley": "Lúa mạch",
    "bean / beans": "Đậu",
    "brazilnut": "Hạt điều Brazil",
    "buckwheat": "Kiều mạch",
    "carota": "Cà rốt",
    "cashew": "Hạt điều",
    "celery": "Cần tây",
    "cherry": "Anh đào",
    "chestnut": "Hạt dẻ",
    "corn": "Ngô / Bắp",
    "grapes": "Nho",
    "hazelnut": "Hạt phỉ",
    "horseradish": "Cải ngựa",
    "juncea": "Cải bẹ xanh",
    "kiwi": "Kiwi",
    "lentils": "Đậu lăng",
    "lupin": "Đậu Lupin",
    "lychee": "Vải thiều",
    "melon": "Dưa",
    "mulberry": "Dâu tằm",
    "napus": "Cải dầu",
    "olive": "Ô liu",
    "orange": "Cam",
    "papaya": "Đu đủ",
    "parsley": "Mùi tây",
    "pea": "Đậu Hà Lan",
    "peach": "Đào",
    "peanut": "Đậu phộng / Lạc",
    "pear": "Lê",
    "pecan": "Hồ đào",
    "pepper": "Tiêu / Ớt",
    "pistachio": "Hạt dẻ cười",
    "plum": "Mận",
    "potato": "Khoai tây",
    "rapa": "Cải củ / Cải thìa",
    "raspberry": "Mâm xôi",
    "rice": "Lúa / Gạo",
    "rye": "Lúa mạch đen",
    "saffron": "Nghệ tây",
    "sesame": "Mè / Vừng",
    "sinap / finap": "Mù tạt trắng",
    "soybean": "Đậu nành",
    "sunflower": "Hướng dương",
    "tomato": "Cà chua",
    "walnut": "Óc chó",
    "wheat": "Lúa mì",
    "vicia_lenticula": "Đậu Vicia lenticula",
    "vicia_orientalis": "Đậu Vicia orientalis",
    "khac (leafy vegetables, ricin, sea tree, tropic plant)": "Thực vật khác trong dataset gốc",
}
