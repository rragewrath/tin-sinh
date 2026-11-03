# Thiết kế project Tin Sinh: chọn đặc trưng cho SVM dự đoán dị nguyên thực vật

Ngày: 03/11/2026. Trạng thái: người dùng đã duyệt trong chat bằng câu trả lời “ok”, sau khi làm rõ dữ liệu huấn luyện dạng bảng và FASTA riêng cho demo.

## 1. Ý định và các quyết định đã thống nhất

Project nhận chuỗi axit amin một chiều của protein thực vật, biểu diễn thành 79 đặc trưng số và dùng SVM để phân loại dị nguyên/không dị nguyên. Trọng tâm nghiên cứu là so sánh các phương pháp chọn đặc trưng, giải thích lựa chọn cuối cùng và đánh giá sự đánh đổi giữa chất lượng dự đoán, số đặc trưng và chi phí tính toán.

Người dùng yêu cầu tài liệu phục vụ cả triển khai code, mô tả project và báo cáo môn học. Người dùng chọn hướng tập trung vào SVM và mở rộng so sánh chọn đặc trưng, không yêu cầu tái lập toàn bộ nghiên cứu gốc.

Người dùng xác nhận dữ liệu huấn luyện đã được xử lý thành bảng đặc trưng; lúc demo sẽ có dữ liệu chuỗi FASTA. Không yêu cầu tính lại bảng huấn luyện từ FASTA. FASTA demo chưa được cung cấp và chưa xác nhận có ghép cặp với các dòng trong bảng huấn luyện hay không.

Những lựa chọn ghi là **đề xuất** trong tài liệu này do người soạn đưa ra và được chấp thuận trong lần duyệt thiết kế, không phải yêu cầu nguyên thủy do người dùng tự nêu. Chúng là cấu hình thiết kế ban đầu; chưa có code sản phẩm hay thí nghiệm nào được triển khai.

## 2. Các hướng đã cân nhắc

| Hướng | Ưu điểm | Đánh đổi | Quyết định |
| --- | --- | --- | --- |
| Tái lập nghiên cứu gốc rồi mở rộng | Có mốc kiểm tra gần nghiên cứu gốc | Phải triển khai thêm quy trình và bộ phân loại ngoài mục tiêu chính | Không chọn |
| Giữ 79 đặc trưng, tập trung so sánh chọn đặc trưng cho SVM | Sát câu hỏi nghiên cứu, thuận tiện tổ chức thực nghiệm và báo cáo | Không được tuyên bố tái lập toàn bộ kết quả gốc | Người dùng chọn |

## 3. Mục tiêu, phạm vi và điều cần tránh

Mục tiêu:

- Xây dựng baseline SVM với đủ 79 đặc trưng.
- So sánh các phương pháp chọn đặc trưng theo cùng dữ liệu, cách chia và tiêu chí đánh giá.
- Tìm tập đặc trưng phù hợp với SVM, phân tích số lượng, nhóm đặc trưng và độ ổn định qua các lần chia.
- Đánh giá liệu chọn đặc trưng có giảm thời gian dự đoán/huấn luyện hoặc cải thiện khả năng khái quát; không giả định trước rằng sẽ cải thiện.
- Cung cấp quy trình có thể chạy lại và đường đi từ một chuỗi mới đến kết quả phân loại khi bộ trích xuất đã được xác minh.

Ngoài phạm vi phiên bản đầu: deep learning, mô hình cấu trúc 3D, website, triển khai cloud, so sánh toàn diện mọi bộ phân loại và tìm tập con tối ưu toàn cục bằng vét cạn.

Các kết quả không đạt yêu cầu: dùng nhãn hoặc tên mẫu làm đầu vào; chọn đặc trưng trước khi chia dữ liệu; chỉnh mô hình theo tập test; tự sửa công thức bài báo mà không ghi nguồn; dùng kết quả bài báo như kết quả project; coi liên hệ dự đoán là bằng chứng nhân quả sinh học.

## 4. Hiện trạng dữ liệu đã kiểm tra

Nguồn tại workspace: `dataset.xlsx`, sheet `S1-TableS1`.

- Dòng 1–2 chú thích nhãn; dòng 3 là tiêu đề; dòng 4–957 chứa 954 mẫu có tên.
- Cột B là `names`; cột C–CC chứa đúng 79 cột đặc trưng có tên.
- Có 477 tên bắt đầu bằng `a` và 477 tên bắt đầu bằng `na`; chưa đối chiếu nhãn với cơ sở dữ liệu gốc.
- Không có tên mẫu lặp và không thấy ô trống trong 79 cột ở các mẫu có tên. Chưa kiểm tra tính hợp lệ số, vô hạn, hàng trùng vector hay giá trị bất thường.
- Không thấy chuỗi axit amin gốc hoặc accession trong các cột có nội dung. Không suy ra rằng mỗi tên mẫu định danh duy nhất được một chuỗi ở cơ sở dữ liệu bên ngoài.

Quy ước nhập đề xuất: bỏ dấu nháy bao quanh tên cột, giữ thứ tự cột gốc làm schema chuẩn; mã hóa `a -> 1`, `na -> 0`, kiểm tra `na` trước `a`. `names` và số thứ tự chỉ là metadata. Tên sai mẫu nhãn hoặc giá trị không hữu hạn phải được báo lỗi, không tự chuyển thành 0. Giữ nguyên workbook nguồn và lưu checksum của nó.

Repository đang có thay đổi dữ liệu có sẵn: file được Git theo dõi `dataset_tin_sinh.xlsx` bị xóa và `dataset.xlsx` chưa được theo dõi. Không khôi phục, đổi tên hay đưa các thay đổi đó vào commit tài liệu.

## 5. Đặc tả bộ 79 đặc trưng

| Nhóm theo cách phân chia người dùng cung cấp | Các cột | Số lượng |
| --- | --- | --- |
| Thành phần | AAC1–AAC20, ELC1–ELC6, HYD1–HYD2, RGR1–RGR5 | 33 |
| Thứ tự và nhóm trao đổi TGR | TGR1–TGR36 | 36 |
| Lý–hóa và AAindex | HYS, ASA1, ASA2, VAN, GYR, HDN, PRT, FLX, CHR, RNG | 10 |

Thứ tự thực tế trong workbook xen HYS giữa các nhóm; extractor phải xuất theo schema cột, không ghép ba nhóm rồi mặc định cùng thứ tự.

Đầu ra tài liệu kỹ thuật sau thiết kế phải có bảng từ điển 79 đặc trưng: tên, nhóm, công thức, mẫu số, đơn vị, thứ tự axit amin/cặp nhóm, nguồn bảng hằng số, cách xử lý chuỗi ngắn và ví dụ tính tay. Các chỉ số AAindex cần lưu mã chỉ số, phiên bản và đủ giá trị cho 20 axit amin, không chỉ tên thuộc tính.

### Phụ thuộc cần giải quyết trước khi hoàn tất dự đoán từ chuỗi

Nguồn nghiên cứu là [Sequence-Based Prediction of Plant Allergenic Proteins: Machine Learning Classification Approach](https://pmc.ncbi.nlm.nih.gov/articles/PMC9893444/). Bài dùng SFS với KNN; project này chủ động thay đổi thiết kế chọn đặc trưng để tập trung vào SVM.

Đã phát hiện các điểm cần xác minh trong nguồn: bảng RGR có thành viên chồng lặp/thiếu; ví dụ đổi chuỗi TGR không khớp bảng ánh xạ. Cần đối chiếu phụ lục, nguồn tham khảo gốc hoặc mã tác giả và kiểm tra lại bằng vector có sẵn. Chưa chốt ánh xạ AAC, thứ tự 36 cặp TGR, mẫu số TGR và bảng hằng số AAindex.

Liên kết phụ lục `.xlsx` từ bài báo chưa tải được trong lượt khảo sát. Không coi workbook hiện có là bản phụ lục đã xác thực nguồn gốc.

Tách thành hai khả năng được mô tả rõ trong tài liệu:

1. **Huấn luyện và so sánh từ bảng đặc trưng có sẵn:** có thể thực hiện sau kiểm tra dữ liệu; kết luận chỉ áp dụng cho bảng và quy trình đánh giá này.
2. **Dự đoán từ chuỗi AA:** vẫn là mục tiêu bắt buộc của project hoàn chỉnh; chỉ nghiệm thu khi xác minh extractor và có các cặp chuỗi–vector tham chiếu. Không thể khôi phục duy nhất chuỗi gốc từ 79 đặc trưng.

Nếu chưa lấy được nguồn chuỗi/công thức đáng tin cậy, báo rõ phần 2 chưa hoàn tất; không thay bằng một bộ công thức gần giống rồi sử dụng mô hình huấn luyện trên bảng cũ. Nếu phải xây bộ đặc trưng theo quy ước mới, cần có chuỗi cho tập huấn luyện để tính lại đồng nhất.

## 6. Các phương pháp so sánh — đề xuất

Mô hình phân loại cuối của mọi phương pháp là SVM RBF. Các mô hình phụ dùng để chọn đặc trưng không thay thế mô hình này.

| Mức | Phương pháp | Vai trò |
| --- | --- | --- |
| Chính | Không chọn đặc trưng, đủ 79 cột | Baseline |
| Chính | ANOVA F-score + top-k | Mốc filter có chi phí thấp |
| Chính | Mutual information + top-k | Filter dựa trên phụ thuộc thống kê |
| Chính | SFS với SVM | Wrapper tiến, đúng hướng người dùng đã nêu |
| Chính | SFFS với SVM | Wrapper tiến có bước loại lại để so sánh với SFS |
| Chính | RFE với SVM tuyến tính | Wrapper loại dần; bộ phân loại cuối vẫn SVM RBF |
| Mở rộng nếu ngân sách đủ | SBS, SBFS, chọn theo importance của Random Forest | Thêm hướng tìm kiếm và cách chọn dựa trên mô hình |

Không dùng PCA trong bảng chọn đặc trưng chính vì mục tiêu hiện tại là giữ và nhận diện các đặc trưng gốc. Nếu bổ sung sau, cần báo riêng là biến đổi đặc trưng.

Các phương pháp mở rộng chỉ được thêm trước khi mở tập test và phải qua cùng đánh giá. Không tăng danh sách vô hạn để tìm một kết quả thuận lợi.

## 7. Quy trình đánh giá và ngăn rò rỉ — đề xuất

### 7.1 Kiểm tra và đóng băng dữ liệu

Kiểm tra schema, kiểu số, nhãn, hằng số, vector trùng và xung đột nhãn. Không chỉnh workbook nguồn. Các bản ghi có cùng vector phải được gom nhóm để không nằm ở hai phía của một phép chia; báo cáo số nhóm và các nhóm xung đột nhãn. Không tự xóa các nhóm xung đột. Nếu làm mất khả năng chia đủ lớp, dừng và yêu cầu xử lý dữ liệu rõ ràng.

Khi có chuỗi, kiểm tra chuỗi trùng và khả năng chia theo nhóm tương đồng. Chia theo vector trùng không thay thế kiểm soát tương đồng chuỗi. Khi thiếu chuỗi, báo cáo giới hạn này và không tuyên bố đã đánh giá trên các họ protein độc lập.

### 7.2 Chia dữ liệu

- Đề xuất giữ khoảng 20% làm test cuối; 80% là development. Duy trì cân bằng lớp ở mức có thể và giữ nhóm trùng độc lập giữa các phần.
- Seed mặc định 42; lưu ID/nhóm của từng phần và từng fold thành manifest dùng chung cho mọi phương pháp.
- Trên development, so sánh bằng nested CV: 5 outer folds đánh giá, 3 inner folds chọn cấu hình. Nếu gom nhóm không cho phép số fold này, dừng để quyết định lại, không âm thầm giảm fold.
- Nếu thu được nhóm tương đồng chuỗi đủ tin cậy trước thực nghiệm chính, thay grouping ở tất cả các tầng; đóng băng lại protocol và ghi phiên bản trước khi chạy.

### 7.3 Trình tự fit

Ở mỗi inner training fold, fit selector trên chính phần đó rồi fit bộ phân loại cuối; scaler chỉ học từ phần train tương ứng. Với SFS/SFFS, phép đánh giá tập con bên trong selector dùng 3-fold CV riêng và estimator `StandardScaler + SVC` để không chuẩn hóa trước các fold nội bộ. RFE dùng estimator có scaler được fit trong phần dữ liệu mà RFE được phép thấy.

Sau khi cấu hình được chọn, refit toàn bộ pipeline trên outer training fold rồi chấm đúng một lần trên outer validation fold. Không tái sử dụng tập đặc trưng đã chọn trên toàn development vào các outer folds.

Như vậy wrapper có thêm một tầng CV nội bộ ngoài hai tầng chọn cấu hình/đánh giá; cần thể hiện rõ chi phí này trong báo cáo. Có thể cache các kết quả tương đương trong cùng phần train, nhưng không dùng chung kết quả fit qua các fold.

Chọn phương pháp bằng kết quả development, khóa cấu hình rồi mới đánh giá test. Chỉ chạy baseline và phương pháp thắng trên test để đối chiếu; không xếp lại phương pháp theo test. Nếu test cho kết quả thấp, ghi nhận thay vì chỉnh tiếp và chấm lại trên cùng test.

Cơ sở phương pháp: [ngăn data leakage bằng cách fit trên train](https://scikit-learn.org/stable/common_pitfalls.html) và [nested CV để tách chọn cấu hình khỏi đánh giá](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html). Quy trình cụ thể ở đây là đề xuất cho project, không phải bản sao quy trình bài báo.

## 8. Không gian tìm kiếm và kiểm soát thời gian — đề xuất ban đầu

- Bộ phân loại cuối: `SVC(kernel='rbf')`; `C` thuộc {0.1, 1, 10}; `gamma` thuộc {'scale', 0.01}. Ngưỡng mặc định của SVC, không điều chỉnh theo test.
- SFS/SFFS dùng SVM RBF cố định `C=1, gamma='scale'` để chấm tập con; việc tune SVM cuối được thực hiện riêng trong inner loop. Phải nêu đây là giới hạn tìm kiếm, không phải tối ưu đồng thời mọi tập con và siêu tham số.
- Các số chiều ứng viên: {5, 10, 20, 30, 40, 60}; baseline luôn 79. SFS/SFFS được phép đi qua các số chiều trung gian, lưu đường đi và chấm ứng viên đã định trước.
- ANOVA/MI chọn top-k. RFE dùng LinearSVC, bước loại 1 đặc trưng; C của estimator chọn đặc trưng cố định là 1. MI dùng random seed đã lưu.
- Tie-break trong tìm kiếm tập con: thứ tự schema để chạy lại cho kết quả nhất quán. Ghi cấu hình estimator, version thư viện và mọi cảnh báo hội tụ.
- Chạy thử kỹ thuật sau khi thiết kế/kế hoạch được duyệt chỉ để đo chi phí trên development; không mở test. Khóa budget trước thí nghiệm chính.
- Mốc budget đề xuất: tối đa 2 giờ mỗi phương pháp cho một outer fold, tính toàn bộ inner tuning và selection. Timeout phải lưu checkpoint, lý do và trạng thái chưa hoàn thành; phương pháp thiếu fold không được xếp hạng cùng kết quả đủ 5 fold. Không dùng tập con đang tìm dở như kết quả hoàn chỉnh.
- Chạy tuần tự phương pháp khi đo thời gian; chỉ song song ở một tầng, ghi CPU/RAM/số worker. Không cam kết hoàn thành một số lượng phương pháp trong một thời gian cụ thể khi chưa đo máy.
- Không đưa các phương pháp mở rộng vào tiêu chí nghiệm thu chính. Nếu phương pháp chính không thể hoàn tất ngân sách, trình bày giới hạn và quyết định đổi protocol trước test, rồi chạy lại mọi phần bị ảnh hưởng.

## 9. Chỉ số, lựa chọn cuối và diễn giải — đề xuất

Chỉ số chính: MCC. Chỉ số phụ: balanced accuracy, accuracy, precision, recall/sensitivity, specificity, F1 và ROC-AUC. Lớp dương là dị nguyên. ROC-AUC dùng decision score; chưa cần bật ước lượng xác suất.

Mỗi phương pháp báo cáo giá trị từng outer fold và trung bình ± độ lệch chuẩn, số đặc trưng và danh sách được chọn từng fold. Không coi năm fold là năm thí nghiệm hoàn toàn độc lập để đưa ra tuyên bố ý nghĩa thống kê không có căn cứ.

Quy tắc chọn đề xuất: lấy MCC trung bình tốt nhất; coi các phương pháp cách tốt nhất không quá 0.01 MCC là gần tương đương về thực dụng, trong số đó ưu tiên ít đặc trưng hơn, sau đó ít thời gian fit tổng hơn. Ngưỡng 0.01 là quyết định thực dụng của project, không phải kiểm định thống kê. Baseline vẫn có thể thắng.

Lưu riêng:

- Thời gian chọn đặc trưng, thời gian tune, thời gian fit SVM cuối và tổng wall-clock; nếu selection nằm trong tuning thì ghi rõ các khoảng đo bao hàm nhau, không cộng hai lần.
- Độ trễ dự đoán từ vector có sẵn và độ trễ đầu-cuối có trích xuất chuỗi, bao gồm hoặc loại trừ load model phải được ghi rõ. Dùng cùng cách warm-up và số lần lặp.
- Tỷ lệ giảm số đặc trưng, chênh lệch metric và tốc độ so với baseline. Giảm cột đầu vào SVM chưa chắc giảm thời gian trích xuất nếu vẫn tính đủ 79 đặc trưng.
- Tần suất chọn từng đặc trưng, tỷ lệ theo ba nhóm và độ giống tập con giữa outer folds. Không diễn giải một đặc trưng ít được chọn là không có vai trò sinh học.

Không coi chênh lệch train–validation riêng lẻ là bằng chứng đủ để kết luận giảm overfitting. Báo cáo dựa trên hiệu năng validation/test và độ biến thiên, giữ nguyên cả các kết quả không cải thiện.

## 10. Giao diện dự đoán từ chuỗi — đề xuất

Phiên bản đầu dùng CLI và hàm Python để phục vụ coding, chưa làm giao diện web. Nhận một chuỗi thô hoặc FASTA một bản ghi; viết hoa và loại khoảng trắng. Chỉ chấp nhận 20 mã AA chuẩn, không tự xóa ký tự không hợp lệ. Chuỗi dưới 2 ký tự bị từ chối do không có cặp AA; không tự đặt giới hạn độ dài khác khi chưa có lý do.

Đường đi dự đoán: kiểm tra chuỗi, trích xuất theo schema đã xác minh, áp dụng đúng selector/scaler đã lưu, tính decision score và nhãn. Không fit lại bất cứ thành phần nào khi dự đoán. Không dùng tên protein hoặc tên loài làm đầu vào mô hình.

Đầu ra gồm nhãn, decision score, phiên bản mô hình và extractor. Decision score không được gọi là xác suất. Metadata huấn luyện phải ghi rõ bộ dữ liệu và phạm vi protein thực vật; mô hình không tự kiểm chứng được nguồn gốc thực vật chỉ từ tuyên bố của người nhập.

## 11. Cấu trúc triển khai dự kiến

Ngôn ngữ đề xuất: Python, scikit-learn cho mô hình/đánh giá, mlxtend cho SFS/SFFS, pandas/openpyxl để đọc dữ liệu khi triển khai. Khóa phiên bản sau kiểm tra tương thích; không cài thư viện trong giai đoạn thiết kế. [Tài liệu SFS/SFFS của mlxtend](https://rasbt.github.io/mlxtend/user_guide/feature_selection/SequentialFeatureSelector/) và [feature selection của scikit-learn](https://scikit-learn.org/stable/modules/feature_selection.html) là nguồn tham khảo triển khai.

Các module chức năng đề xuất:

- `data`: đọc, kiểm tra, mã hóa nhãn và tạo manifest chia dữ liệu.
- `features`: schema, bảng hằng số có nguồn và extractor phiên bản hóa.
- `selection`: adapter chung cho các phương pháp, scoring, đường đi và budget.
- `training`: pipeline, tuning, refit và serialization.
- `evaluation`: fold metrics, predictions, timing và tổng hợp kết quả.
- `cli`: lệnh kiểm tra dữ liệu, chạy thí nghiệm, tổng hợp và dự đoán.

Notebook chỉ để khám phá/biểu diễn, không là nơi duy nhất chứa logic. Cấu hình thí nghiệm nằm ngoài code; ghi version Python, thư viện, seed, checksum dữ liệu và commit code cho mỗi run. Tạo run ID riêng, không ghi đè kết quả cũ.

Mô hình lưu kèm schema, thứ tự/tên đặc trưng được chọn, preprocessing, classifier và mapping nhãn. Extractor tương thích phải có version/checksum để từ chối model–extractor không đồng nhất.

## 12. Bộ tài liệu và đầu ra cần có

Đề xuất bộ tài liệu Markdown trong repository, tiếng Việt, dùng cùng một từ điển thuật ngữ:

1. `README.md`: mục tiêu, phạm vi, hiện trạng, cách chạy nhanh và đường dẫn tài liệu.
2. `docs/project-overview.md`: mô tả bài toán, dữ liệu, đầu vào/đầu ra và đóng góp so với nguồn.
3. `docs/technical-guide.md`: hợp đồng dữ liệu, từ điển đặc trưng, module, cấu hình, quy trình train/predict và cách tái lập.
4. `docs/experiment-protocol.md`: danh sách phương pháp, split, nested CV, ngân sách, metric và quy tắc chọn.
5. `docs/course-report.md`: bản thảo báo cáo môn học, phần cơ sở, phương pháp, thực nghiệm, thảo luận, hạn chế và tài liệu tham khảo.

Giai đoạn tài liệu có thể hoàn thành các mô tả và đặc tả trước khi có code. Các lệnh chưa được triển khai phải ghi là giao diện dự kiến. Phần kết quả báo cáo để trạng thái chưa chạy; không điền số giả và không gọi đề xuất là kết quả thực nghiệm. Bảng 79 công thức chỉ được gọi là hoàn chỉnh sau khi giải quyết mục 5.

Đầu ra thực nghiệm dự kiến sau khi triển khai: data audit; split manifest; cấu hình và log; metrics/predictions từng fold; đường đi chọn đặc trưng; bảng tổng hợp chất lượng–số chiều–thời gian; confusion matrix và ROC; phân tích độ ổn định; artifact mô hình thắng và baseline.

## 13. Tiêu chí nghiệm thu

### Bộ tài liệu

- Người đọc phân biệt được yêu cầu người dùng, lựa chọn thiết kế, thông tin đã kiểm tra và phần còn thiếu.
- Có thể lập kế hoạch code từ hợp đồng dữ liệu, module, quy trình đánh giá và đầu ra.
- Tài liệu tổng quan, kỹ thuật và báo cáo dùng nhất quán nhãn và tên đặc trưng; dẫn nguồn đúng.
- Không có kết quả thực nghiệm hoặc công thức chưa xác minh được trình bày như sự thật đã hoàn thành.

### Project khi được triển khai ở giai đoạn sau

- Đọc đúng 954 dòng có tên của dữ liệu hiện tại, schema 79 cột; kiểm tra và lưu audit trước thí nghiệm.
- Baseline và mọi phương pháp chính hoàn tất dùng chung manifest; không rò rỉ fit/nhãn/test; có đủ metric và timing để so sánh.
- Chạy lại với cùng môi trường/cấu hình cho kết quả nhất quán trong sai số số học được ghi nhận.
- Kiểm chứng extractor bằng tính tay và các cặp chuỗi–vector tham chiếu bao phủ đủ 79 cột; sai số số học có lý do, không chọn tolerance để che khác công thức. Nếu thiếu dữ liệu tham chiếu thì chưa nghiệm thu đường dự đoán chuỗi.
- Model đã lưu và load lại cho cùng kết quả; chuỗi sai bị từ chối rõ; thứ tự đặc trưng không thể đảo âm thầm.
- Kết luận lựa chọn dựa trên thí nghiệm project, không hứa cải thiện so với baseline hay lặp được điểm số bài báo.

## 14. Việc giao cho người triển khai và việc còn phụ thuộc

Người triển khai được tự quyết: tên package/module cụ thể; định dạng config; thư viện vẽ; chi tiết CLI; cache và checkpoint; version tương thích; cách tổ chức kiểm thử phù hợp các hợp đồng nêu trên. Không được tự thay đổi split, metric chính, danh sách phương pháp chính hoặc cách khai thác test sau khi thực nghiệm được khóa.

Luồng dữ liệu đã được người dùng xác nhận: huấn luyện/so sánh trên bảng 79 đặc trưng có sẵn; demo nhận chuỗi FASTA riêng. Không chờ FASTA của toàn bộ tập huấn luyện để viết tài liệu hoặc thực hiện phần so sánh trên bảng.

Phụ thuộc còn lại là xác minh extractor demo tương thích với bảng huấn luyện. Kế hoạch cần công việc tra cứu công thức/bảng hằng số từ nguồn và tìm các cặp chuỗi–vector tham chiếu nếu có. FASTA demo riêng chưa có vector đối chiếu không tự chứng minh được tính tương thích. Nếu chưa xác minh được, ghi rõ giới hạn trong tài liệu và chưa nghiệm thu dự đoán từ chuỗi; không coi đó là bằng chứng người dùng thiếu dữ liệu huấn luyện.

Phạm vi bước tiếp theo sau khi duyệt: viết kế hoạch hoàn thiện bộ tài liệu ở mục 12, bao gồm công việc xác minh nguồn. Triển khai code, cài dependencies và chạy thực nghiệm là giai đoạn tiếp theo; việc chọn hướng nghiên cứu không tự động biến thành yêu cầu chạy ngay toàn bộ thí nghiệm.

## 15. Rà soát khả năng triển khai

Một agent độc lập đã đọc bản thiết kế ngày 03/11/2026 để kiểm tra khả năng lập kế hoạch. Agent chỉ hỏi thêm về nguồn chuỗi. Sau rà soát, người dùng đã làm rõ bảng đặc trưng dùng cho huấn luyện và FASTA riêng dùng cho demo; nội dung này đã được cập nhật vào mục 1 và 14. Việc xác minh extractor còn là công việc kỹ thuật được giao trong kế hoạch. Sau đó người dùng đã duyệt bản cập nhật bằng câu trả lời “ok”; bước tiếp theo là lập kế hoạch hoàn thiện bộ tài liệu.
