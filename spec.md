dữ liệu đầu vào = dataset.xlsx (954 mẫu cân bằng: 477 dị nguyên / 477 không dị nguyên, 79 đặc trưng lý hóa & trình tự)
chia dữ liệu = tách 80% Dev (763 mẫu) và 20% Holdout Test (191 mẫu niêm phong), bắt buộc gom nhóm theo duplicate_group_id (73 cụm trùng lặp) để chống rò rỉ dữ liệu
chiến lược huấn luyện = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed) với seed = 0..9 (tổng 50 lượt), tách 3 nhánh Pipeline độc lập trong từng lượt để chống rò rỉ
chọn đặc trưng = chạy SFFS (mlxtend SequentialFeatureSelector, n_jobs=-1) bằng Pipeline(StandardScaler + SVC(kernel='rbf', probability=False)) với inner StratifiedGroupKFold đánh giá bằng MCC / ROC-AUC; dùng chung tập đặc trưng SFFS tối ưu này cho cả 3 nhánh và đối chiếu với Baseline (79 đặc trưng), ANOVA và Mutual Information (MI)
dùng các mô hình = 3 nhánh độc lập trên cùng tập đặc trưng SFFS:
  - Nhánh 1 (RF): Imputer -> Chọn tập đặc trưng SFFS -> Random Forest (hãm độ sâu max_depth=6..10, bỏ qua StandardScaler để giữ nguyên thang đo sinh học gốc)
  - Nhánh 2 (SVM): Imputer -> StandardScaler -> Chọn tập đặc trưng SFFS -> SVM nhân RBF (bật probability=True)
  - Nhánh 3 (LR): Imputer -> StandardScaler -> Chọn tập đặc trưng SFFS -> Logistic Regression (điều chuẩn L2)
output của các mô hình = xác suất dự đoán thuộc lớp dị nguyên trong khoảng [0, 1]
thuật toán ensemble = Weighted Soft Voting (tối ưu bộ trọng số w_RF, w_SVM, w_LR trên tập OOF) kết hợp CV-Bagging (lấy trung bình cộng xác suất của cả 50 lượt mô hình khi suy luận)
ngưỡng chốt nhãn = 0.5 (P_tổng_hợp >= 0.5 -> nhãn 1, ngược lại -> nhãn 0)
đánh giá = Brier Score (để tìm tỷ lệ trọng số trộn xác suất mượt nhất), MCC và ROC-AUC trên 50 lượt Validation
đánh giá cuối cùng = MCC và ROC-AUC trên 191 mẫu Holdout Test niêm phong (chỉ mở khóa đánh giá 1 lần sau khi chốt mô hình)
demo thực tế = External Blind Test trên 30–40 chuỗi protein thực vật FASTA lấy từ UniProt / AllergenOnline (cân bằng 15–20 nhãn 1 / 15–20 nhãn 0) qua module Feature Extractor + CLI predict
hướng mở rộng = đối chiếu lý thuyết với Multiplicative Weights Update (MWU / Hedge) và phân tích ưu thế hội tụ của Brier Soft Voting + CV-Bagging trên tập dữ liệu nhỏ (< 1.000 mẫu)