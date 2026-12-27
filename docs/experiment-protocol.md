# Đặc tả Kiểm toán Dữ liệu và Quy trình Thực nghiệm

Tài liệu này cố định các quy ước dữ liệu, chống rò rỉ (anti-leakage) và ma trận thí nghiệm cho dự án cuối kỳ học phần **Tin sinh học ứng dụng** (UET – VNU), bám sát 4 chuẩn đầu ra (CLO1–CLO4) trong [rubric.docx](rubric.docx) và bài báo gốc Nedyalkova et al. (2023) ([paper.pdf](paper.pdf)).

---

## 1. Kiểm toán dữ liệu (Data Audit Trail)

### 1.1. Bốn nguồn dữ liệu thô (`data/raw/`)
1. **`paper_dataset.xlsx` (sheet `S1-TableS1`):** 954 mẫu (477 nhãn 1, 477 nhãn 0), 79 đặc trưng số, không có tệp FASTA gốc → loại 23 lỗi `RGR`, 2 nấm, 2 mẫu bất thường, 73 trùng lặp nội bộ → còn 854.
2. **`all_species_model_input.csv` & FASTA UniProt:** 473 protein thực vật → loại 130 trùng paper, 1 trùng nội bộ, 51 nhiễu nhãn nghiêm ngặt, 6 nấm → còn 285. Gộp nguồn 1+2 và lọc cụm 95% → nền **854 mẫu** (628 paper + 226 UniProt).
3. **`allergens_dataset.fasta` & `non-allergens_dataset.fasta` (AllerTOP v.2):** Lọc 528 ứng viên dương thực vật thực phẩm (`len ≥ 30`) → qua lọc cụm 95% thêm **+115 dương**; cân bằng lúa mì 1:1 bằng **+34 âm** lúa mì sạch (đã lọc bỏ 19 protein họ dị nguyên tiềm ẩn) → **1.003 mẫu**.
4. **`plant_allergens_cleaned.fasta` (1.111 dị nguyên thực vật toàn diện: thực phẩm + phấn hoa + cây):** Loại 17 chuỗi chứa AA không chuẩn, 819 trùng cụm 95%, 2 xung đột chéo nhãn (`P85524`, `Q945K2`) → thêm **+273 dị nguyên mới** (nâng tổng dương lên **713**).
5. **Cân bằng tuyệt đối 50 : 50 (`713 dương / 713 âm`):** Bù đúng **+150 mẫu âm sạch** từ AllerTOP v.2 (đã sàng lọc loại họ dị nguyên tiềm ẩn + lọc cụm 95%) **rải đều round-robin qua 5 loài thực vật** (`wheat +34`, `tomato +34`, `potato +34`, `rice +33`, `pepper +15`).

### 1.2. Tập sạch cân bằng cuối cùng (`data/processed/dataset_1426.csv`)
- **1.426 mẫu × 83 cột** (`names`, `Ten_goc`, `source`, `allergen_label`, 79 đặc trưng), 0 giá trị thiếu, 0 vector trùng lặp.
- **Phân bố nhãn:** **713 dị ứng (`50.0%`)** và **713 không dị ứng (`50.0%`)**.
- **Phân bố 4 nguồn:** **628 paper** (282 dương / 346 âm) + **226 UniProt** (43 dương / 183 âm) + **299 AllerTOP v.2** (115 dương / 184 âm) + **273 `plant_allergens_cleaned`** (273 dương).
- **Tệp kiểm thử ngoài FASTA (`data/processed/external_test_798.fasta`):** Toàn bộ **798 mẫu ngoài paper** (`431 dương / 367 âm`, 100% có chuỗi FASTA gốc).
- **Độ phủ loài:** **116 loài/nhóm thực vật** (chi tiết tại `data/processed/checklist_1426.csv`, toàn bộ mẫu bị loại lưu tại `data/processed/dropped_samples_log.csv`).

> **Lưu ý thuật ngữ cho báo cáo & slide:** Luôn gọi chính xác bước khử trùng lặp là *khử dư thừa xấp xỉ trên không gian đặc trưng (feature-space redundancy reduction, ngưỡng tương đương ~95%: `AAC L1 ≤ 0.10`, `VAN diff ≤ 0.05`; kiểm tra xung đột chéo nhãn `AAC L1 ≤ 0.04`, `VAN diff ≤ 0.02`)* thay vì nói chạy CD-HIT trực tiếp trên trình tự, đồng thời ghi nhận giới hạn khách quan do 628 mẫu paper gốc không công bố FASTA.

---

## 2. Quy tắc chống rò rỉ dữ liệu (Anti-Leakage Contract)

1. `RANDOM_SEED = 42` cố định cho mọi phép chia fold và mô hình.
2. Mọi phép biến đổi học từ dữ liệu (`StandardScaler`, chọn đặc trưng SFS/MI/RF-Embedded, tinh chỉnh siêu tham số `GridSearchCV`, tối ưu ngưỡng xác suất) **chỉ được `fit` trên tập huấn luyện của từng fold**, tuyệt đối không `fit` trước trên toàn bộ tập 854.
3. Chỉ số chia fold (Repeated 5×5 Stratified CV, StratifiedGroupKFold theo loài `Ten_goc`, và External Split Paper→UniProt) được lưu cố định trong `data/processed/splits.json` để mọi mô hình so sánh công bằng trên đúng cùng các tập fold.

---

## 3. Ma trận 5 trục thực nghiệm (bám sát CLO4)

| Thí nghiệm | Tập dữ liệu & Split | Mục tiêu khoa học | Đầu ra cho LaTeX / Slide |
|---|---|---|---|
| **Exp 1: Tái hiện bài báo & Chứng minh rò rỉ** | `paper_dataset.xlsx` (954 thô) vs bản đã khử 75 bản sao + lỗi RGR/nấm (854 nội bộ paper); 5-fold CV | Đối chứng Table 5 của Nedyalkova (2023) và đo lường định lượng mức "ảo hóa" của KNN ($k=1$) và SVM khi còn bản sao trùng lặp. | `tab_exp1_leakage.tex`, `fig_exp1_leakage_drop.pdf/.png` |
| **Exp 2: Ablation theo nhóm đặc trưng** | `dataset_1003.csv`; Stratified 5-fold CV | So sánh 4 tập đặc trưng: (1) Composition (`AAC+ELC+HYD+RGR`), (2) Evolution (`TGR`), (3) Physicochemical (`AAindex`), (4) Full 79 đặc trưng. | `tab_exp2_ablation.tex`, `fig_exp2_ablation.pdf/.png` |
| **Exp 3: So sánh chọn đặc trưng không leakage** | `dataset_1003.csv`; Nested 5-fold CV | So sánh Full 79 vs SFS (wrapper) vs RF/ET-Embedded vs Mutual Information / ANOVA F-test; vẽ đường cong MCC theo số lượng đặc trưng $k$. | `tab_exp3_fs.tex`, `fig_exp3_fs_curve.pdf/.png` |
| **Exp 4: Benchmark đa mô hình** | `dataset_1003.csv`; Repeated 5×5 Stratified CV | So sánh mô hình chính **Extra Trees** với Baseline bài báo gốc (SVM-RBF, RF, KNN, GaussianNB) và các mô hình mở rộng (**CatBoost, LightGBM**, MLP, LogReg) trên 8 chỉ số (`Sn`, `Sp`, `Acc`, `NER`, `F1`, `MCC`, `ROC-AUC`, `PR-AUC`) + kiểm định Wilcoxon. | `tab_exp4_models.tex`, `fig_exp4_roc_pr.pdf/.png`, `fig_exp4_cm.pdf/.png` |
| **Exp 5: Tổng quát hóa & Giải thích sinh học** | (a) External: Train 628 paper → Test 375 ngoài (226 UniProt + 149 AllerTOP, kèm đối chứng phương pháp AlgPred 2.0 ML & AllerTOP v.2)<br>(b) `StratifiedGroupKFold` theo `Ten_goc` (55 loài) | Kiểm tra khả năng dự đoán trên nguồn mới & loài chưa gặp; tối ưu ngưỡng xác suất; phân tích tầm quan trọng đặc trưng (Permutation Importance), trực quan hóa PCA cụm A / NA / Mixed và phân tích lỗi (FP/FN). | `tab_exp5_generalization.tex`, `fig_exp5_importance.pdf/.png`, `fig_exp5_clusters.pdf/.png` |
