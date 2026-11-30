# Phase 0 & 1 (Setup & Data Splitting) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thiết lập môi trường Python thuần module, nạp chuẩn xác dữ liệu từ `dataset.xlsx`, sinh `duplicate_group_id` cho 73 cụm trùng lặp, và tách cố định Dev (~80%) / Holdout Test (~20% niêm phong) không rò rỉ dữ liệu.

**Architecture:** Tách rõ module nạp/xử lý dữ liệu (`src/data_loader.py`) khỏi script thực thi (`scripts/prepare_data.py`). Dữ liệu sau khi tách được lưu thành các file `.parquet` hoặc `.csv` cố định trong `data/processed/` kèm metadata tóm tắt (`split_summary.json`) để mọi giai đoạn sau đọc lại mà không chạm vào Holdout Test.

**Tech Stack:** Python 3.10+, `pandas`, `openpyxl`, `scikit-learn`, `mlxtend`, `scipy`, `joblib`, `pytest`.

**Spec:** [spec.md](../spec.md) | **Overall Plan:** [PLAN.md](../PLAN.md)

## Global Constraints

- Đọc `dataset.xlsx` tại sheet `S1-TableS1`, `skiprows=2` (bỏ 2 dòng chú thích đầu).
- Tổng dữ liệu gốc: `954` mẫu (`477` dị nguyên tiền tố `a*` -> nhãn `1`, `477` không dị nguyên tiền tố `na*` -> nhãn `0`), `79` đặc trưng số (`'AAC1'` đến `'RNG'`), `0` giá trị thiếu.
- Chuẩn hóa tên cột đặc trưng (loại bỏ dấu nháy đơn `'` bao quanh nếu có, giữ nguyên thứ tự 79 đặc trưng).
- Sinh `duplicate_group_id` từ vector 79 đặc trưng (làm tròn 10 chữ số thập phân để tránh sai số float): phải phát hiện đúng `73` cụm trùng lặp (`148` dòng trong cụm, `0` cụm mâu thuẫn nhãn).
- Chia Dev / Holdout Test bằng `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` (chọn fold 0 làm Holdout Test ~20%, 4 fold còn lại làm Dev ~80%).

## Review Focus

- **Tên cột có dấu nháy đơn:** `dataset.xlsx` lưu header dạng `'AAC1'`; code phải strip dấu `'` nhất quán để tránh `KeyError` ở `Feature Extractor` và `CLI` sau này.
- **Tiền tố nhãn `a*` vs `na*`:** Kiểm tra bắt buộc `startswith('na')` trước `startswith('a')` (vì `'na...'` không bắt đầu bằng `'a'`, nhưng mọi chuỗi không khớp `a`/`na` phải raise `ValueError`).
- **Cắt đôi cụm trùng lặp:** Tập Dev và Holdout Test tuyệt đối không được giao nhau bất kỳ `duplicate_group_id` nào.
- **Tỷ lệ nhãn khi chia theo nhóm:** Do chia theo `duplicate_group_id`, kích thước Dev/Holdout có thể lệch nhẹ ±1–2 mẫu quanh `763 / 191`, nhưng tỷ lệ nhãn `1/0` ở cả hai tập phải giữ cân bằng (~48–52%).
- **Thiếu file đầu vào hoặc sai sheet:** Nếu truyền sai đường dẫn hoặc thiếu sheet `S1-TableS1`, hàm phải báo lỗi rõ ràng thay vì đọc nhầm dòng chú thích làm dữ liệu.

---

### Task 1: Thiết lập môi trường, cấu trúc thư mục và `requirements.txt`

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`
- Create: `.gitignore`

**Interfaces:**
- Produces: Môi trường Python `.venv` đã cài đủ thư viện và cấu trúc thư mục `src/`, `scripts/`, `tests/`, `data/processed/`, `artifacts/`, `results/`.

- [ ] **Step 1: Tạo `requirements.txt` và `.gitignore`**

`requirements.txt`:
```text
pandas>=2.1
openpyxl>=3.1
scikit-learn>=1.4
mlxtend>=0.23
scipy>=1.11
joblib>=1.3
pytest>=8.0
```
`.gitignore` loại trừ `.venv/`, `__pycache__/`, `data/processed/`, `artifacts/`, `.pytest_cache/`.

- [ ] **Step 2: Khởi tạo `.venv` và cài đặt thư viện**

Run:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Expected: Thoát với code `0`, `pytest --version` chạy được từ `.\.venv\Scripts\pytest.exe`.

- [ ] **Step 3: Tạo thư mục `src/`, `scripts/`, `tests/`, `data/processed/`, `artifacts/`, `results/`**

Tạo `src/__init__.py` và `tests/__init__.py` rỗng.

- [ ] **Step 4: Commit**

```bash
git add requirements.txt .gitignore src/__init__.py tests/__init__.py
git commit -m "chore: setup python environment and project structure"
```

---

### Task 2: Xây dựng `src/data_loader.py` (Nạp `dataset.xlsx`, gán nhãn & `duplicate_group_id`)

**Files:**
- Create: `src/data_loader.py`
- Test: `tests/test_data_loader.py`

**Interfaces:**
- Consumes: `dataset.xlsx`
- Produces:
  - `load_raw_dataset(xlsx_path: str | Path) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]` trả về `(X, y, names, group_ids)` với `X` shape `(954, 79)`, `y` nhãn `{0, 1}`, `names` chuỗi tên protein, `group_ids` ID cụm trùng lặp.
  - `FEATURE_NAMES: list[str]` (đúng 79 tên đặc trưng chuẩn hóa).

- [ ] **Step 1: Viết failing tests trong `tests/test_data_loader.py`**

```python
from pathlib import Path
import pandas as pd
import pytest
from src.data_loader import load_raw_dataset

DATA_PATH = Path("dataset.xlsx")

def test_load_raw_dataset_shape_and_labels():
    X, y, names, group_ids = load_raw_dataset(DATA_PATH)
    assert X.shape == (954, 79)
    assert X.isna().sum().sum() == 0
    assert (y == 1).sum() == 477
    assert (y == 0).sum() == 477
    assert len(names) == 954
    assert all(not c.startswith("'") and not c.endswith("'") for c in X.columns)

def test_duplicate_group_ids_count():
    X, y, _, group_ids = load_raw_dataset(DATA_PATH)
    counts = group_ids.value_counts()
    dup_clusters = counts[counts > 1]
    assert len(dup_clusters) == 73
    assert dup_clusters.sum() == 148
    # Không có cụm trùng lặp nào bị mâu thuẫn nhãn
    df_check = pd.DataFrame({"group": group_ids, "y": y})
    assert (df_check.groupby("group")["y"].nunique() == 1).all()

def test_load_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_raw_dataset("non_existent.xlsx")
```

- [ ] **Step 2: Chạy test để xác nhận fail**

Run: `.\.venv\Scripts\pytest.exe tests/test_data_loader.py -v`
Expected: FAIL với `ModuleNotFoundError: No module named 'src.data_loader'`.

- [ ] **Step 3: Cài đặt `load_raw_dataset` trong `src/data_loader.py`**

- Đọc `pd.read_excel(xlsx_path, sheet_name="S1-TableS1", skiprows=2)`.
- Kiểm tra sự tồn tại file (`FileNotFoundError`) và cột `names`.
- Suy ra `y`: `na*` -> `0`, `a*` -> `1`, khác -> raise `ValueError`.
- Lấy 79 cột đặc trưng (bỏ cột index không tên đầu tiên và cột `names`), strip dấu `'` ở tên cột, ép kiểu `float64`.
- Sinh `group_ids` bằng `pd.util.hash_pandas_object(X.round(10), index=False)` rồi chuyển sang số nguyên liên tiếp (`pd.factorize(...)[0]`).

- [ ] **Step 4: Chạy test để xác nhận pass**

Run: `.\.venv\Scripts\pytest.exe tests/test_data_loader.py -v`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/data_loader.py tests/test_data_loader.py
git commit -m "feat: add dataset loader and duplicate_group_id generator"
```

---

### Task 3: Tách Dev / Holdout Test niêm phong & lưu dữ liệu chuẩn hóa (`scripts/prepare_data.py`)

**Files:**
- Modify: `src/data_loader.py` (thêm `split_dev_holdout`)
- Create: `scripts/prepare_data.py`
- Test: `tests/test_data_loader.py` (bổ sung test cho `split_dev_holdout`)

**Interfaces:**
- Consumes: `load_raw_dataset` từ Task 2.
- Produces:
  - `split_dev_holdout(X: pd.DataFrame, y: pd.Series, names: pd.Series, group_ids: pd.Series, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]` trả về `(dev_df, holdout_df)` gồm cột `name`, `label`, `group_id` + 79 cột đặc trưng.
  - Files xuất ra bởi CLI: `data/processed/dev.csv`, `data/processed/holdout_test.csv`, `data/processed/split_summary.json`.

- [ ] **Step 1: Viết failing tests cho `split_dev_holdout` trong `tests/test_data_loader.py`**

```python
from src.data_loader import load_raw_dataset, split_dev_holdout

def test_split_dev_holdout_no_group_leakage_and_stratified():
    X, y, names, group_ids = load_raw_dataset(Path("dataset.xlsx"))
    dev_df, holdout_df = split_dev_holdout(X, y, names, group_ids, seed=42)
    assert len(dev_df) + len(holdout_df) == 954
    assert 755 <= len(dev_df) <= 770
    assert 184 <= len(holdout_df) <= 199
    # Tuyệt đối không giao nhau group_id
    assert set(dev_df["group_id"]).isdisjoint(set(holdout_df["group_id"]))
    # Tỷ lệ nhãn cân bằng quanh 50%
    assert 0.48 <= dev_df["label"].mean() <= 0.52
    assert 0.48 <= holdout_df["label"].mean() <= 0.52
```

- [ ] **Step 2: Chạy test để xác nhận fail**

Run: `.\.venv\Scripts\pytest.exe tests/test_data_loader.py::test_split_dev_holdout_no_group_leakage_and_stratified -v`
Expected: FAIL với `ImportError: cannot import name 'split_dev_holdout'`.

- [ ] **Step 3: Cài đặt `split_dev_holdout` trong `src/data_loader.py` và CLI `scripts/prepare_data.py`**

- Dùng `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`, lấy fold đầu tiên làm `holdout_df`, 4 fold còn lại làm `dev_df`.
- `scripts/prepare_data.py` gọi `load_raw_dataset` -> `split_dev_holdout`, lưu `data/processed/dev.csv`, `data/processed/holdout_test.csv` và `data/processed/split_summary.json` (ghi rõ số mẫu, tỷ lệ nhãn, số `group_id` mỗi tập), đồng thời in tóm tắt ra terminal.

- [ ] **Step 4: Chạy test và chạy thử `scripts/prepare_data.py`**

Run:
```powershell
.\.venv\Scripts\pytest.exe tests/test_data_loader.py -v
.\.venv\Scripts\python.exe scripts\prepare_data.py
```
Expected: `4 passed` và tạo thành công 3 file trong `data/processed/`.

- [ ] **Step 5: Commit**

```bash
git add src/data_loader.py scripts/prepare_data.py tests/test_data_loader.py
git commit -m "feat: add StratifiedGroupKFold dev/holdout split script"
```
