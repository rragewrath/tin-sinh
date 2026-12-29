# Dự đoán Protein Thực vật Gây Dị ứng Dựa trên Đặc trưng Trình tự bằng Extremely Randomized Trees (Extra Trees)

Kho mã nguồn và bộ dữ liệu chuẩn phục vụ dự án cuối kỳ học phần **Tin sinh học ứng dụng** (*Bioinformatics and Its Applications*), Khoa Công nghệ Thông tin, Trường Đại học Công nghệ -- ĐHQGHN (UET--VNU).

- **Tác giả:** Vũ Tuấn Minh (MSV: `24021574`)
- **Mô hình chính:** Extremely Randomized Trees (`Extra Trees`, 400 cây) trên 79 đặc trưng trình tự và lý--hóa không phụ thuộc gióng hàng (`33 Comp` + `36 TGR PAM250` + `10 AAindex`).
- **Bộ dữ liệu chuẩn (100% FASTA):** `1,398` protein thực vật cân bằng tuyệt đối `699 (+)` / `699 (-)` từ **HESI COMPARE 2026** và **UniProtKB/Swiss-Prot Reviewed**, khử dư thừa thực bằng **CD-HIT 95%**, cân bằng chiều dài--chi thực vật (Mann--Whitney U $p = 0.491$), và phân cụm đồng đẳng thực bằng **CD-HIT 40%** thành `496` cụm độc lập.

---

## 1. Kết quả tóm tắt trên 3 trục chống rò rỉ

| Mô hình & Biểu diễn | Repeated 5×5 CV (AUC / MCC) | Species-Group 193 loài (AUC / MCC) | CD-HIT 40% 496 cụm (AUC / PR-AUC / MCC) |
| :--- | :---: | :---: | :---: |
| **Extra Trees (79F -- Chính)** | **0.966** / **0.794** | **0.960** / 0.779 | **0.889** / **0.876** / 0.538 (**0.601** ở $\tau=0.40$) |
| SVM-RBF (79F) | 0.960 / 0.792 | 0.950 / **0.781** | 0.883 / 0.861 / **0.593** |
| CatBoost (79F) | 0.960 / 0.778 | 0.949 / 0.764 | 0.875 / 0.857 / 0.566 |
| Random Forest (79F) | 0.959 / 0.768 | 0.951 / 0.761 | 0.875 / 0.859 / 0.526 |
| LightGBM (79F) | 0.958 / 0.775 | 0.947 / 0.736 | 0.874 / 0.853 / 0.563 |
| AlgPred 2.0 ML: RF (400 DPC) | — | — | 0.853 / 0.844 / 0.493 |
| AllerTOP v.2: kNN ($k=5$, 125 ACC) | — | — | 0.753 / 0.752 / 0.396 |

---

## 2. Cấu trúc kho lưu trữ (Chỉ gồm Mã nguồn, Dữ liệu & Kết quả số)

```text
tin-sinh/
├── data/
│   ├── raw/                        # Dữ liệu gốc (COMPARE-2026 FASTA, Swiss-Prot plant negatives, paper_dataset.xlsx)
│   └── processed/                  # Tập chuẩn dataset_compare2026_fasta.csv (1,398 mẫu), FASTA, tệp .clstr CD-HIT 95%/40%,
│                                   # splits_compare2026.json, checklist_compare2026.csv, dropped_log_compare2026.csv
├── src/                            # Mã nguồn lõi tái sử dụng
│   ├── config.py                   # Danh sách 79 đặc trưng chuẩn, phân nhóm và seed cố định
│   ├── feature_extractor.py        # Trích xuất 79 đặc trưng (AAC1-20 chuẩn IUPAC 3 chữ cái, ELC, HYD, RGR, TGR PAM250, AAindex)
│   ├── models.py                   # Định nghĩa 10 mô hình phân loại & Pipeline tiền xử lý trong-fold
│   ├── allergen_baselines.py       # Tái lập trung thực AlgPred 2.0 ML (400 DPC / 20 AAC) & AllerTOP v.2 (125 ACC)
│   ├── feature_selection.py        # 6 phương pháp chọn lọc đặc trưng khớp hoàn toàn bên trong fold
│   ├── evaluation.py               # Độ đo Sn, Sp, NER, MCC, ROC-AUC, PR-AUC và kiểm định Wilcoxon
│   ├── homology.py                 # Đọc tệp phân cụm CD-HIT .clstr và tạo StratifiedGroupKFold
│   └── data_loader.py              # Đọc và kiểm toán bộ dữ liệu lịch sử của Nedyalkova et al. (2023)
├── scripts/                        # Pipeline xây dựng dữ liệu & chạy thực nghiệm
│   ├── 00_fetch_swissprot_plant_negatives.py   # Truy vấn tự động lớp âm từ UniProtKB/Swiss-Prot REST API
│   ├── 01a_export_cdhit95_candidates.py        # Xuất 3,665 chuỗi ứng viên chuẩn hóa đầu vào cho CD-HIT 95%
│   ├── 01b_finalize_from_cdhit95.py            # Đọc kết quả CD-HIT 95%, cân bằng 1:1 theo chi & chiều dài, trích xuất 79F
│   ├── 01_prepare_data.py                      # Kiểm toán dữ liệu lịch sử bài báo gốc (954 -> 854 -> 628)
│   ├── 11_compare2026_core_experiments.py      # Exp 2 (Ablation), Exp 3 (In-fold FS), Exp 4 (10 mô hình 5x5 CV + Wilcoxon)
│   ├── 12_compare2026_generalization_xai_shap.py # Exp 5A/5E (Species 193, CD-HIT 40%), TreeSHAP, 8 họ, Calibration & Threshold
│   ├── 13_compare2026_nested_cv.py             # Exp 4B (Nested CV công bằng n_iter=20 trên cả 3 trục)
│   ├── 17_group_combinations_ablation.py       # Exp 2B (Tổ hợp đầy đủ 1/3 - 2/3 - 3/3 nhóm và ghép Top-k)
│   ├── 18_backward_elimination_rfe.py          # Exp 3B (Loại bỏ lùi đệ quy RFE 79 -> 35F)
│   ├── 19_multimodel_fs_fairness.py            # Exp 3C (Kiểm định công bằng FS trên 5 mô hình hàng đầu)
│   └── quick_demo.py                           # Chạy nhanh tái lập 3 trục + Dự đoán mù trực tiếp từ FASTA (8/8 đúng)
├── results/
│   ├── metrics/                    # Kết quả JSON Exp 1 (kiểm toán bài báo gốc)
│   └── metrics_v2/                 # Toàn bộ kết quả JSON thực nghiệm chính thức trên tập 1,398 FASTA
├── tests/                          # Bộ kiểm thử tự động pytest (20/20 test đạt)
└── requirements.txt                # Danh sách thư viện Python
```

*(Lưu ý: Các slide thuyết trình `.pptx`, script sinh slide/biểu đồ, tệp `.png` và mã nguồn/PDF báo cáo LaTeX đã được loại trừ qua `.gitignore` để giữ kho Git gọn nhẹ, chỉ chứa mã nguồn, dữ liệu và kết quả định lượng.)*

---

## 3. Cài đặt môi trường Python

Yêu cầu Python 3.10+.

```powershell
git clone https://github.com/rragewrath/tin-sinh.git
cd tin-sinh

python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Trên Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Vị trí tệp dữ liệu trong repo & Hướng dẫn tái lập quy trình với CD-HIT

> **Lưu ý quan trọng về dữ liệu HESI COMPARE 2026:** Khi tải trực tiếp từ cổng chính thức [comparedatabase.org](https://comparedatabase.org/), người dùng cần điền biểu mẫu đăng ký xin quyền sử dụng dữ liệu và chờ HESI xét duyệt gửi tệp FASTA qua email. Để đảm bảo người chấm/người dùng có thể **chạy tái lập ngay lập tức mà không phải chờ email từ HESI**, bản gốc FASTA nhận từ HESI COMPARE 2026 đã được lưu sẵn ngay trong kho Git này:
>
> | Nguồn dữ liệu | Đường dẫn tệp trong repo | Mô tả |
> | :--- | :--- | :--- |
> | **HESI COMPARE 2026 (Gốc)** | [`data/raw/COMPARE-2026-FastA_Seq-01-27-2026.fasta`](data/raw/COMPARE-2026-FastA_Seq-01-27-2026.fasta) | Tệp FASTA gốc bản phát hành 27/01/2026 do HESI gửi qua email (2,881 trình tự đa giới, trước khi lọc thực vật) |
> | **UniProtKB/Swiss-Prot Reviewed (Gốc)** | [`data/raw/swissprot_plant_negatives.fasta`](data/raw/swissprot_plant_negatives.fasta) | 2,420 protein thực vật không gây dị ứng truy vấn từ UniProt REST API (kèm metadata tại `data/raw/swissprot_plant_negatives_meta.csv`) |
> | **Tập chuẩn đã xử lý (1,398 mẫu)** | [`data/processed/dataset_compare2026_fasta.csv`](data/processed/dataset_compare2026_fasta.csv) | Bộ chuẩn 699 (+)/699 (-) đầy đủ 79 đặc trưng, đi kèm `dataset_compare2026_for_cdhit40.fasta` và `dataset_compare2026_cdhit40.fasta.clstr` (496 cụm) |

Nếu muốn **tự xin/tải mới dữ liệu gốc từ đầu và tái lập toàn bộ quy trình tiền xử lý**:

### Bước 1: Chuẩn bị dữ liệu nguồn gốc
1. **Lớp dương -- Dị nguyên thực vật (HESI COMPARE 2026):**
   - **Dùng luôn tệp có sẵn trong repo:** `data/raw/COMPARE-2026-FastA_Seq-01-27-2026.fasta` (không cần tải lại).
   - **Hoặc tự xin bản mới từ HESI:** Truy cập **https://comparedatabase.org/** $\rightarrow$ vào mục **Download COMPARE Database** $\rightarrow$ điền biểu mẫu gửi yêu cầu xin sử dụng dữ liệu tới HESI; sau khi HESI gửi liên kết/tệp FASTA (`COMPARE-2026-FastA_Seq-01-27-2026.fasta`, phát hành 27/01/2026) qua email, lưu tệp vào đúng đường dẫn `data/raw/COMPARE-2026-FastA_Seq-01-27-2026.fasta`.
2. **Lớp âm -- Protein thực vật không gây dị ứng (UniProtKB/Swiss-Prot Reviewed):**
   - Có thể dùng luôn tệp sẵn tại `data/raw/swissprot_plant_negatives.fasta`, hoặc chạy lại script truy vấn trực tiếp **UniProt REST API** (`https://rest.uniprot.org/uniprotkb/search`) với bộ lọc `reviewed:true`, giới `Viridiplantae`, cùng bộ chi thực vật khớp với COMPARE 2026 và biểu thức chính quy loại bỏ các họ dị nguyên ẩn:
   ```powershell
   python scripts/00_fetch_swissprot_plant_negatives.py
   ```
   - Đầu ra: `data/raw/swissprot_plant_negatives.fasta` và `data/raw/swissprot_plant_negatives_meta.csv`.

### Bước 2: Lọc riêng protein thực vật từ HESI COMPARE 2026 và xuất tập ứng viên CD-HIT 95%
```powershell
python scripts/01a_export_cdhit95_candidates.py
```
Tệp gốc `COMPARE-2026-FastA_Seq-01-27-2026.fasta` chứa 2,881 trình tự thuộc nhiều giới sinh vật (động vật, nấm, côn trùng, thực vật). Lệnh trên lọc riêng giới **Thực vật (*Viridiplantae*)**, chuẩn hóa chiều dài $\ge 50$ aa và đúng 20 amino acid chuẩn, sau đó ghép cùng lớp âm Swiss-Prot để xuất `3,665` chuỗi ứng viên (`1,245` dị nguyên thực vật + `2,420` mẫu âm) kèm mã định danh ngắn an toàn với CD-HIT (`POS_xxxx`, `NEG_xxxx`) ra `data/processed/step1_candidates_for_cdhit95.fasta`.

### Bước 3: Cài đặt và chạy CD-HIT 95% (Khử dư thừa & Xung đột nhãn chéo)
CD-HIT hỗ trợ gốc trên **Linux / WSL (Ubuntu) / Google Colab** hoặc cài qua **Bioconda**:

```bash
# Cách 1: Cài trên Ubuntu / WSL / Google Colab
sudo apt-get update && sudo apt-get install -y cd-hit

# Cách 2: Cài qua Conda (Bioconda)
conda install -c bioconda cd-hit
```

Chạy **CD-HIT 95%** để loại đồng phân $\ge 95\%$ và phát hiện xung đột nhãn chéo:
```bash
cd-hit -i data/processed/step1_candidates_for_cdhit95.fasta \
       -o data/processed/step1_cdhit95.fasta \
       -c 0.95 -n 5 -M 4000 -T 4 -d 0
```
- `-c 0.95`: Ngưỡng độ tương đồng trình tự 95%.
- `-n 5`: Kích thước từ khóa (*word length*) tiêu chuẩn của CD-HIT cho ngưỡng $0.70 \le c \le 1.00$.
- `-d 0`: Giữ nguyên toàn bộ tên định danh chuỗi trong tệp `.clstr` (tránh cắt ngắn ở ký tự thứ 20).
- `-M 4000 -T 4`: Giới hạn bộ nhớ 4 GB và chạy 4 luồng CPU.

### Bước 4: Cân bằng 1-đối-1 theo chi & chiều dài và trích xuất 79 đặc trưng
```powershell
python scripts/01b_finalize_from_cdhit95.py --clstr95 data/processed/step1_cdhit95.fasta.clstr
```
Bước này đọc tệp `.clstr` ở Bước 3, loại `546` mẫu dương dư thừa, `439` mẫu âm dư thừa và `14` mẫu âm xung đột nhãn chéo $\ge 95\%$, ghép cặp 1-đối-1 theo chi thực vật và chiều dài chuỗi (đạt `699 (+)` / `699 (-)`, MWU $p = 0.491$), trích xuất 79 đặc trưng và tạo tệp `data/processed/dataset_compare2026_for_cdhit40.fasta`.

### Bước 5: Chạy CD-HIT 40% trên toàn bộ 1,398 chuỗi (Chống rò rỉ đồng đẳng liên loài)
```bash
cd-hit -i data/processed/dataset_compare2026_for_cdhit40.fasta \
       -o data/processed/dataset_compare2026_cdhit40.fasta \
       -c 0.40 -n 2 -M 4000 -T 4 -d 0
```
- `-c 0.40`: Ngưỡng đồng đẳng nghiêm ngặt 40% (gom cả các dị nguyên liên loài cùng siêu họ như *Bet v 1* và *Mal d 1* vào chung cụm).
- `-n 2`: **Bắt buộc** chọn *word length* bằng 2 theo quy chuẩn thuật toán CD-HIT khi $0.40 \le c < 0.50$.
- Đầu ra: `data/processed/dataset_compare2026_cdhit40.fasta.clstr` chứa **496 cụm độc lập** (136 thuần dương, 333 thuần âm, 27 cụm pha trộn âm--dương). Sau khi có tệp `.clstr` 40%, chạy lại lệnh sau để gắn cột `cdhit40_cluster` và tạo `homology40_5fold` trong `splits_compare2026.json`:
```powershell
python scripts/01b_finalize_from_cdhit95.py --clstr95 data/processed/step1_cdhit95.fasta.clstr --clstr40 data/processed/dataset_compare2026_cdhit40.fasta.clstr
```

---

## 5. Chạy tái lập thực nghiệm, dự đoán mù & kiểm thử

### Chạy nhanh kiểm chứng 3 trục + Dự đoán mù FASTA (~20–30 giây)
```powershell
# Tái lập Extra Trees, Random Forest, SVM-RBF trên cả 3 trục + Dự đoán mù 8 protein (loại sạch 146 chuỗi thuộc 8 cụm CD-HIT 40%)
python scripts/quick_demo.py

# Chỉ chạy dự đoán mù (~2 giây)
python scripts/quick_demo.py --skip-cv

# Dự đoán trực tiếp trên một tệp FASTA tùy chọn của bạn
python scripts/quick_demo.py --skip-cv --fasta path/to/your_proteins.fasta
```

### Tái lập toàn bộ các thực nghiệm trong báo cáo
```powershell
python scripts/11_compare2026_core_experiments.py          # Exp 2, Exp 3, Exp 4 (10 mô hình 25 fold + Wilcoxon)
python scripts/12_compare2026_generalization_xai_shap.py   # Exp 5A, Exp 5E (CD-HIT 40% vs AlgPred/AllerTOP), TreeSHAP, Calibration
python scripts/13_compare2026_nested_cv.py                 # Exp 4B (Nested CV công bằng n_iter=20)
python scripts/17_group_combinations_ablation.py           # Exp 2B (Tổ hợp 1/3 - 2/3 - 3/3 & Top-k)
python scripts/18_backward_elimination_rfe.py              # Exp 3B (Loại bỏ lùi RFE 79 -> 35F)
python scripts/19_multimodel_fs_fairness.py                # Exp 3C (Kiểm định công bằng FS đa mô hình)
```

### Chạy bộ kiểm thử tự động (`pytest`)
```powershell
pytest -v
```
Toàn bộ 20 bài kiểm thử (`tests/test_*.py`) kiểm tra tính chính xác của công thức trích xuất 79 đặc trưng, tính không rò rỉ của CD-HIT 40%, cân bằng chiều dài ($p > 0.05$) và chuẩn dữ liệu đầu vào.
