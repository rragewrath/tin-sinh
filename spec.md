dữ liệu đầu vào = dataset.xlsx (sheet `S1-TableS1`, `skiprows=2`, 954 mẫu cân bằng: 477 dị nguyên tiền tố `a*` / 477 không dị nguyên tiền tố `na*`, 79 đặc trưng lý hóa & trình tự từ `'AAC1'` đến `'RNG'`, 0 giá trị thiếu)
chia dữ liệu = tự sinh `duplicate_group_id` từ vector 79 đặc trưng (73 cụm trùng lặp, tổng 148 dòng, 0 cụm mâu thuẫn nhãn); tách ~80% Dev (~763 mẫu) và ~20% Holdout Test (~191 mẫu niêm phong) bằng `StratifiedGroupKFold(n_splits=5)` để giữ cân bằng nhãn và chống rò rỉ dữ liệu theo cụm trùng lặp
chọn đặc trưng = chạy độc quyền trên tập Dev theo chiến lược 2 tầng + Stability Selection qua `StratifiedGroupKFold(n_splits=5, shuffle=True)` với `seed = 0..4` (tổng 25 lượt):
  - Trong từng lượt: `Imputer` -> `ANOVA F-test` (lọc Top-K = 35–40 đặc trưng) -> `SFFS` (`mlxtend SequentialFeatureSelector`, `n_jobs=-1`) bằng `Pipeline(StandardScaler + SVC(kernel='rbf', probability=False))` với inner `StratifiedGroupKFold` đánh giá theo MCC / ROC-AUC
  - Tổng hợp 25 lượt bằng tần suất xuất hiện (Stability Selection): giữ các đặc trưng xuất hiện >= 50% số lượt để chốt 1 tập đặc trưng cốt lõi cố định dùng chung cho cả 3 nhánh; đối chiếu công bằng với Baseline (79 đặc trưng), ANOVA và Mutual Information (MI) trên Holdout Test (tránh selection bias trên Dev)
chiến lược huấn luyện = `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` với `seed = 0..9` (tổng 50 lượt), tách 3 nhánh Pipeline độc lập trong từng lượt trên tập đặc trưng SFFS đã chốt để chống rò rỉ
dùng các mô hình = 3 nhánh độc lập trên cùng tập đặc trưng SFFS cốt lõi:
  - Nhánh 1 (RF): `Imputer` -> Chọn tập đặc trưng SFFS -> `RandomForestClassifier` (hãm độ sâu `max_depth=6..10`, bỏ qua `StandardScaler` để giữ nguyên thang đo sinh học gốc)
  - Nhánh 2 (SVM): `Imputer` -> `StandardScaler` -> Chọn tập đặc trưng SFFS -> `SVC(kernel='rbf', probability=True)`
  - Nhánh 3 (LR): `Imputer` -> `StandardScaler` -> Chọn tập đặc trưng SFFS -> `LogisticRegression` (điều chuẩn L2)
output của các mô hình = xác suất dự đoán thuộc lớp dị nguyên trong khoảng [0, 1]
thuật toán ensemble = Weighted Soft Voting (lấy trung bình cộng xác suất OOF qua 10 seeds cho từng mẫu Dev để thu được tập OOF hợp nhất ~763 mẫu, tối ưu bộ trọng số `w_RF`, `w_SVM`, `w_LR` với `w >= 0` và `sum(w) = 1` theo Brier Score) kết hợp CV-Bagging (lấy trung bình cộng xác suất của cả 50 lượt mô hình khi suy luận)
ngưỡng chốt nhãn = 0.5 (`P_tổng_hợp >= 0.5` -> nhãn 1, ngược lại -> nhãn 0)
đánh giá = Brier Score (tìm bộ trọng số trộn xác suất mượt nhất), MCC và ROC-AUC trên 50 lượt Validation (báo cáo mean ± std và điểm trên OOF hợp nhất)
đánh giá cuối cùng = MCC và ROC-AUC trên ~191 mẫu Holdout Test niêm phong (chỉ mở khóa đánh giá 1 lần sau khi chốt mô hình; dùng làm thước đo khách quan không leak để so sánh Baseline 79, ANOVA, MI, SFFS và Ensemble)
demo thực tế = External Blind Test trên 30–40 chuỗi protein thực vật FASTA lấy từ `allergen.org` / `uniprot.org` (cân bằng 15–20 nhãn 1 / 15–20 nhãn 0, đã lọc trùng với 954 mẫu gốc) qua module `Feature Extractor` (cài đặt đúng bảng phân nhóm & thang đo lý hóa của 79 đặc trưng gốc và kiểm chứng khớp sai số ~0 trên mẫu đối chiếu từ `dataset.xlsx`) + `CLI predict`
hướng mở rộng = đối chiếu lý thuyết với Multiplicative Weights Update (MWU / Hedge) và phân tích ưu thế hội tụ của Brier Soft Voting + CV-Bagging trên tập dữ liệu nhỏ (< 1.000 mẫu)
