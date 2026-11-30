# Abstract Plan Tổng Quát Dự Án

Tài liệu này mô tả lộ trình tổng thể từ khâu chuẩn bị dữ liệu đến đánh giá, demo thực tế và viết báo cáo dựa trên [spec.md](spec.md) và [rubric_requirements.md](rubric_requirements.md). Chi tiết kỹ thuật của từng phần sẽ được tách thành các plan riêng khi triển khai.

---

## Thứ tự thực hiện tổng quan

```text
[0. Môi trường & Cấu trúc]
        │
        ▼
[1. Data Loader & Chia Dev / Holdout Test (niêm phong)]
        │
        ├──────────────────────────────────────┐
        ▼                                      ▼
[2. Baseline (79) & Filter (ANOVA/MI)]   (Có thể làm song song)
        │                                [5a. Xác minh công thức 79 đặc trưng]
        ▼                                      │
[3. Chọn đặc trưng 2 tầng: ANOVA -> SFFS]      │
        │                                      │
        ▼                                      │
[4. Train 50 lượt, Ensemble & Mở Holdout Test] │
        │                                      │
        └──────────────────┬───────────────────┘
                           ▼
             [5b. CLI Predict & External Blind Test]
                           │
                           ▼
             [6. Phân tích mở rộng & Báo cáo khoa học]
```

---

## Mô tả sơ lược từng giai đoạn

### Giai đoạn 0: Thiết lập môi trường & Cấu trúc dự án
- **Làm gì:** Khởi tạo môi trường Python (`venv`), cài đặt thư viện (`pandas`, `openpyxl`, `scikit-learn`, `mlxtend`, `scipy`, `joblib`), tạo cấu trúc thư mục rõ ràng cho code, dữ liệu trung gian, model lưu trữ và kết quả thí nghiệm.
- **Đầu ra:** Môi trường chạy ổn định, `requirements.txt` và khung thư mục dự án.

### Giai đoạn 1: Nạp dữ liệu, Gán nhóm trùng lặp & Chia Dev / Holdout Test
- **Làm gì:** Đọc [dataset.xlsx](dataset.xlsx) (`S1-TableS1`, `skiprows=2`), tách nhãn từ tiền tố `a*`/`na*`, tự sinh `duplicate_group_id` từ 79 đặc trưng (73 cụm trùng lặp), sau đó tách ~80% Dev (~763 mẫu) và ~20% Holdout Test (~191 mẫu) bằng `StratifiedGroupKFold(n_splits=5)`.
- **Đầu ra:** Bộ dữ liệu Dev và Holdout Test sạch leakage; Holdout Test được **niêm phong** hoàn toàn cho đến Giai đoạn 4.

### Giai đoạn 2: Baseline (79 đặc trưng), Paper Baseline & Các nhánh lọc đối chiếu (ANOVA, MI)
- **Làm gì:**
  - Xây dựng khung đánh giá chuẩn `StratifiedGroupKFold` (50 lượt: 10 seeds × 5 folds) cho 3 nhánh `RF`, `SVM`, `LR` trên đủ 79 đặc trưng, cùng 2 nhánh đối chiếu `ANOVA` và `Mutual Information (MI)`.
  - Tái hiện **Paper Baseline** ([paper.pdf](paper.pdf) — Nedyalkova et al., 2023): chạy `KNN (k=1)` và `SVM (RBF)` theo `5-fold CV` thông thường (không gom nhóm trùng) vs `StratifiedGroupKFold` để đo mức độ chênh lệch do rò rỉ từ 73 cụm trùng lặp.
- **Đầu ra:** Bảng kết quả mốc (`MCC`, `ROC-AUC`, `Brier Score`) và bằng chứng thực nghiệm về ảnh hưởng của cụm trùng lặp.

### Giai đoạn 3: Chọn đặc trưng 2 tầng (`ANOVA Top-K -> SFFS`) & Stability Selection
- **Làm gì:** Chạy độc quyền trên tập Dev qua 25 lượt (`seed = 0..4`, 5 folds): `Imputer -> ANOVA F-test (Top-K 35–40) -> SFFS (SVC RBF)`. Thống kê tần suất xuất hiện của từng đặc trưng qua 25 lượt để chốt 1 tập đặc trưng cốt lõi ($\ge 50\%$) dùng chung cho cả 3 nhánh.
- **Đầu ra:** Danh sách tập đặc trưng cốt lõi cuối cùng + biểu đồ/bảng tần suất ổn định của đặc trưng.

### Giai đoạn 4: Huấn luyện 50 lượt CV-Bagging, Tối ưu Ensemble & Mở khóa Holdout Test
- **Làm gì:** Train 3 nhánh `RF`, `SVM`, `LR` qua 50 lượt trên tập đặc trưng cốt lõi; gộp xác suất OOF qua 10 seeds cho từng mẫu Dev để tối ưu bộ trọng số `(w_RF, w_SVM, w_LR)` theo `Brier Score`. Sau khi chốt toàn bộ cấu hình, mở khóa **Holdout Test 1 lần duy nhất** để đánh giá đối chiếu cuối cùng (`Baseline 79`, `Paper Baseline KNN k=1 & SVM`, `ANOVA`, `MI`, `SFFS`, `Ensemble`) và lưu 50 bộ model.
- **Đầu ra:** Bộ model CV-Bagging Ensemble hoàn chỉnh + bảng kết quả đối chiếu không leak trên Holdout Test.

### Giai đoạn 5: Feature Extractor (FASTA $\rightarrow$ 79 đặc trưng), CLI Predict & External Blind Test
- **Làm gì:**
  - *5a (có thể làm song song sớm):* Xác minh bảng phân nhóm (`ELC`, `RGR`, `TGR`, `HYD`) & thang đo lý hóa gốc (AAindex 9.2) của 79 đặc trưng từ [paper.pdf](paper.pdf), viết module `Feature Extractor` từ chuỗi FASTA và kiểm chứng sai số $\approx 0$ trên các mẫu đối chiếu có sẵn trong [dataset.xlsx](dataset.xlsx).
  - *5b:* Thu thập 30–40 chuỗi protein thực vật từ `allergen.org` và `uniprot.org` (cân bằng 15–20 dị nguyên / 15–20 không dị nguyên, đã lọc trùng với 954 mẫu gốc), xây dựng `CLI predict` dùng CV-Bagging Ensemble và chạy External Blind Test **so sánh trực tiếp với Paper Baseline (`KNN k=1`, `SVM RBF` đơn lẻ)**.
- **Đầu ra:** Tool `CLI predict` nhận file FASTA + báo cáo kết quả Blind Test thực tế.

### Giai đoạn 6: Phân tích mở rộng & Hoàn thiện báo cáo khoa học
- **Làm gì:** Tổng hợp số liệu thực nghiệm, giải thích ý nghĩa sinh học của tập đặc trưng cốt lõi, đối chiếu lý thuyết với `Multiplicative Weights Update (MWU / Hedge)` và phân tích ưu thế hội tụ của `Brier Soft Voting + CV-Bagging` trên tập dữ liệu nhỏ (< 1.000 mẫu). Biên soạn báo cáo và slide thuyết trình bám sát 4 tiêu chí trong [rubric_requirements.md](rubric_requirements.md) (kèm trích dẫn nguồn đầy đủ).
- **Đầu ra:** Báo cáo khoa học hoàn chỉnh và slide trình bày dự án.
