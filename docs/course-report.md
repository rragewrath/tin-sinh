# Báo cáo môn học Tin Sinh

**Đề tài:** So sánh các phương pháp chọn đặc trưng cho SVM trong phân loại protein thực vật dị nguyên.

Sinh viên, mã sinh viên, lớp, giảng viên và tên học phần chính thức: **chưa được cung cấp**. Bản thảo ngày 03/11/2026, cập nhật 15/11/2026. Trạng thái: đã có module dữ liệu/chia fold, metric, baseline và hai filter ANOVA/MI; cả ba phương pháp đã chạy 5 outer fold trên development. Chưa chạy test, chưa có SFS/SFFS/RFE, chưa có phương pháp thắng hoặc demo đã nghiệm thu.

## Tóm tắt

Nghiên cứu dự kiến đánh giá việc chọn đặc trưng khi phân loại protein thực vật thành dị nguyên và không dị nguyên bằng SVM với kernel RBF. Đầu vào hiện có là bảng 954 mẫu và 79 đặc trưng; hai lớp theo tiền tố tên có cùng số lượng 477 mẫu. Sáu phương pháp gồm baseline đủ cột, ANOVA, mutual information (MI), SFS, SFFS và RFE. Thiết kế giữ một tập test riêng, dùng nested cross-validation có nhóm trên development và đặt MCC làm chỉ số chính. Chất lượng dự đoán sẽ được xem xét cùng số chiều, độ ổn định và tổng chi phí fit. Báo cáo hiện trình bày dữ liệu, cơ sở phương pháp và protocol, kèm kết quả development của ba phương pháp đầu; chưa có căn cứ để xác định phương pháp tốt nhất. Nhánh dự đoán từ chuỗi FASTA còn phụ thuộc xác minh extractor tương thích với bảng huấn luyện.

## Đặt vấn đề

Bài báo của Nedyalkova và cộng sự nghiên cứu phân loại protein thực vật dựa trên các descriptor suy ra từ chuỗi, sử dụng dữ liệu 954 protein và bộ 79 descriptor. Công trình này tạo bối cảnh cho đề tài, nhưng không xác nhận rằng workbook người dùng chính là phụ lục gốc. Bài báo dùng SFS với KNN để chấm tập con; nghiên cứu môn học lựa chọn SVM làm hướng so sánh riêng, không phải tái lập toàn bộ bài báo. [Nguồn bài báo](https://pmc.ncbi.nlm.nih.gov/articles/PMC9893444/).

Việc có nhiều descriptor đặt ra câu hỏi thực nghiệm về đánh đổi giữa lượng thông tin giữ lại và chi phí lựa chọn. Mục tiêu là xác định liệu có tập con ít cột hơn nhưng giữ MCC gần baseline, các tập con có ổn định giữa fold hay không và chi phí thực tế có phù hợp hay không. Đây là giả thuyết cần kiểm chứng; không mặc định chọn đặc trưng sẽ tăng accuracy, giảm overfitting hoặc chạy nhanh hơn. Baseline có thể thắng.

Phạm vi phiên bản đầu là so sánh trên bảng đặc trưng có sẵn, thiết kế quy trình tái lập và xác định điều kiện cho demo chuỗi. Không bao gồm triển khai website, cloud, mô hình cấu trúc 3D hay deep learning. Các quyết định project lấy từ [tổng quan](project-overview.md), [hướng dẫn kỹ thuật](technical-guide.md) và [protocol thực nghiệm](experiment-protocol.md).

## Cơ sở lý thuyết

### SVM và chuẩn hóa

SVM xây dựng biên quyết định với cơ chế điều tiết giữa độ rộng biên và sai số huấn luyện thông qua C. Kernel cho phép biểu diễn quan hệ phi tuyến; với RBF, K(x,z)=exp(−gamma × ||x−z||²). C và gamma cần được lựa chọn trên dữ liệu development. Vì SVM nhạy với thang đo, StandardScaler là một phần của pipeline và chỉ được fit trên train tương ứng. Decision function cho điểm quyết định, không tự mang nghĩa xác suất. [Tài liệu SVM chính thức](https://scikit-learn.org/stable/modules/svm.html).

### Chọn đặc trưng

ANOVA xếp hạng từng cột bằng F-score; MI đánh giá phụ thuộc giữa từng đặc trưng và nhãn, có thể phản ánh quan hệ phi tuyến. Đây là hai filter đơn biến nên không trực tiếp tìm tập con tối ưu theo tương tác giữa nhiều cột. RFE lặp việc fit estimator có trọng số rồi loại cột ít quan trọng; trong project, estimator phụ là LinearSVC, còn bộ phân loại cuối vẫn là SVM RBF. Trọng số tuyến tính không phải thước đo nhân quả sinh học. [Tài liệu feature selection](https://scikit-learn.org/stable/modules/feature_selection.html).

SFS bắt đầu từ tập rỗng và lần lượt thêm cột làm tốt nhất tiêu chí chấm tập con. SFFS có thêm bước loại lại có điều kiện, vì vậy có thể sửa lựa chọn trước và đi theo đường khác SFS. Các thuật toán này tìm kiếm có giới hạn, không bảo đảm tối ưu toàn cục. Trong nghiên cứu, cả hai dùng MCC từ CV của một SVM RBF cố định để chấm tập con. [Tài liệu tác giả mlxtend về forward/floating selection](https://rasbt.github.io/mlxtend/user_guide/feature_selection/SequentialFeatureSelector/).

### Đánh giá và rò rỉ dữ liệu

Chọn tập con và siêu tham số đều là học từ dữ liệu. Nếu selector hoặc scaler thấy validation trước khi chấm điểm, kết quả không còn phản ánh đúng phép đánh giá dự kiến. Nested CV tách inner tuning khỏi outer evaluation; test riêng được giữ đến khi khóa lựa chọn. [Hướng dẫn tránh leakage](https://scikit-learn.org/stable/common_pitfalls.html), [nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html). Phân chia có nhóm giữ các mẫu liên quan đã biết cùng phía; nguyên tắc này được áp dụng cho nhóm vector trùng ở mọi tầng trong project. [CV có nhóm](https://scikit-learn.org/stable/modules/cross_validation.html).

## Dữ liệu và phương pháp

### Dữ liệu hiện có và audit bắt buộc

Theo khảo sát đã ghi trong tài liệu project, `dataset.xlsx`, sheet `S1-TableS1`, có header dòng 3 và 954 mẫu có tên ở dòng 4–957. Tên nằm ở B, đặc trưng ở C–CC. Có 477 tiền tố `a` và 477 tiền tố `na`; khi đọc nhãn phải kiểm tra `na` trước `a`, mã hóa `na -> 0`, `a -> 1`. Tên và số thứ tự là metadata, không đưa vào mô hình. Chưa có chuỗi gốc hoặc accession để đối chiếu nhãn từng mẫu. Khảo sát không thấy tên lặp hoặc ô feature thiếu chưa thay thế audit kiểu số và tính hợp lệ.

| Nhóm theo project | Thành phần | Số cột |
| --- | --- | --- |
| Thành phần | AAC1–20, ELC1–6, HYD1–2, RGR1–5 | 33 |
| TGR | TGR1–36 | 36 |
| Lý–hóa và AAindex | HYS, ASA1, ASA2, VAN, GYR, HDN, PRT, FLX, CHR, RNG | 10 |

Giữ thứ tự workbook, không nối ba nhóm theo bảng để tạo vector: HYS nằm xen giữa nhóm, là feature thứ 29. Header có nháy đơn bao ngoài chỉ được bỏ đúng một cặp theo hợp đồng kỹ thuật. Workbook được giữ nguyên. SHA-256 nguồn đã ghi nhận: `4353f06e37cc595904c8feb9258a68d65a24f1475f0b02ef4a83f77863d8d20f`.

Trước fit phải xác nhận đủ 79 cột đúng thứ tự, số hữu hạn float64 và nhãn hợp lệ; không ép chuỗi số âm thầm, không điền thiếu bằng 0. Vector trùng được xác định từ đủ 79 giá trị chính xác sau parse, chuẩn hóa −0 thành 0, không làm tròn. Mỗi nhóm có ID ổn định; nhóm xung đột nhãn phải dừng để xử lý rõ, không tự xóa hay gán lại. Chưa kiểm soát được homology bằng cách này.

### Sáu phương pháp so sánh

| Phương pháp | Lựa chọn cột / estimator phụ | Số chiều ứng viên | Bộ phân loại cuối |
| --- | --- | --- | --- |
| Baseline | Giữ tất cả cột | 79 | StandardScaler + SVM RBF |
| ANOVA | Top-k theo F-score trên train | 5, 10, 20, 30, 40, 60 | StandardScaler + SVM RBF |
| MI | Top-k theo mutual information; seed 42 | 5, 10, 20, 30, 40, 60 | StandardScaler + SVM RBF |
| SFS | Thêm tiến; scaler + SVM RBF C=1, gamma='scale' chấm tập con | 5, 10, 20, 30, 40, 60 | StandardScaler + SVM RBF |
| SFFS | Thêm tiến và loại lại có điều kiện; estimator phụ như SFS | 5, 10, 20, 30, 40, 60 | StandardScaler + SVM RBF |
| RFE | Scaler + LinearSVC C=1, loại mỗi bước 1 cột | 5, 10, 20, 30, 40, 60 | StandardScaler + SVM RBF |

Grid SVM cuối: C={0.1, 1, 10}, gamma={'scale', 0.01}. Các hằng số trên là lựa chọn thiết kế project, không phải kết quả hoặc cấu hình tối ưu đã biết. SBS, SBFS và chọn theo Random Forest chỉ là mở rộng ngoài sáu phương pháp chính.

### Điều kiện của nhánh FASTA

Demo dự kiến nhận một bản ghi FASTA hoặc chuỗi AA thô, chuẩn hóa chữ hoa/khoảng trắng, chỉ nhận 20 AA chuẩn và từ chối chuỗi dưới 2 AA. Đầu ra dự kiến là nhãn và decision score kèm phiên bản model/extractor. Chưa có demo hoạt động được xác nhận.

Training từ bảng không đòi hỏi đã có extractor. Ngược lại, dự đoán từ chuỗi chỉ được nghiệm thu sau khi xác minh công thức, hằng số, thứ tự và đối chiếu các cặp chuỗi–vector tham chiếu. Ánh xạ AAC, RGR/TGR, thứ tự cặp, mẫu số, thang đo và bảng AAindex còn cần làm rõ; không thay bằng công thức gần giống. FASTA riêng không có vector tham chiếu không chứng minh tính tương thích. Khi chưa xác minh, artifact phải giữ `sequence_prediction_enabled=false`.

## Thiết kế thực nghiệm

### Phân chia và fit theo tầng

1. Audit dữ liệu, khóa schema, group rule, checksum và manifest. Với seed 42, dùng phân tầng có nhóm tạo khoảng 80% development và 20% test; tỷ lệ thật phụ thuộc kích thước nhóm. Cụ thể dự kiến dùng 5 phần StratifiedGroupKFold, phần chỉ số 0 làm test. Không chọn split theo điểm mô hình.
2. Trên development, tạo 5 outer folds; trong mỗi outer train tạo 3 inner folds để chọn k/C/gamma. SFS/SFFS có thêm 3 wrapper folds riêng bên trong phần train đang chọn cột. Mọi tầng, kể cả final tuning/refit, đều giữ nhóm vector trùng cùng phía; không đủ nhóm/lớp thì dừng, không giảm folds ngầm.
3. Trong inner train, ANOVA/MI chỉ fit train thô; RFE fit scaler + LinearSVC trong phạm vi train. SFS/SFFS nhận dữ liệu chưa scale chung: mỗi wrapper train fit scaler phụ mới và SVM phụ, rồi chấm wrapper validation. Sau chọn tập con, scaler cuối và SVM cuối chỉ fit inner train để chấm inner validation. Không tái dùng fitted object xuyên fold.
4. Sau inner tuning, refit selector từ đầu trên toàn outer train; wrapper khi refit dùng 3 folds nhóm riêng trong outer train. Fit scaler/SVM cuối rồi chấm outer validation một lần. Tất cả phương pháp dùng cùng manifest và quy tắc tie theo schema.

Triển khai phải xác minh wrapper thật sự nhận nhóm hoặc danh sách split local đã đóng băng; chỉ truyền groups vào grid search ngoài chưa đủ. Không dùng scaler fit toàn inner train trước chia wrapper. Các tham số ngoài grid, phiên bản thư viện, chính sách cache và hội tụ phải được khóa trước chạy.

### Chỉ số và lựa chọn

Dương là dị nguyên (`1`). TP/TN là dự đoán đúng dương/âm, FP là dự đoán dương sai và FN là dự đoán âm sai. Chỉ số chính:

`MCC = (TP×TN − FP×FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))`.

Chỉ số phụ gồm accuracy=(TP+TN)/N, precision=TP/(TP+FP), recall=TP/(TP+FN), specificity=TN/(TN+FP), balanced accuracy=(recall+specificity)/2 và F1=2TP/(2TP+FP+FN). ROC-AUC dùng decision score hướng lớp 1, không dùng nhãn dự đoán làm score. [Định nghĩa metrics chính thức](https://scikit-learn.org/stable/modules/model_evaluation.html).

Theo quy tắc project, mẫu số 0 được ghi null/không xác định kèm lý do; MCC không xác định làm fold không hợp lệ cho xếp hạng, dù thư viện có thể trả 0. ROC-AUC không xác định khi chỉ có một lớp; score thiếu hoặc không hữu hạn phải báo lỗi. Lưu confusion counts và n_valid/n_expected của từng metric. Báo mean và SD mẫu (ddof=1) trên fold hợp lệ; một fold thì SD null, không fold thì cả mean/SD null. Chỉ phương pháp đủ 5/5 outer folds complete và MCC hợp lệ được xếp hạng.

Lấy MCC trung bình cao nhất M; mọi ứng viên đạt ít nhất M−0.01 được xem gần tương đương theo quy tắc vận hành. Trong nhóm đó ưu tiên ít chiều hơn rồi ít tổng thời gian fit hơn; outer dùng k trung bình, inner dùng k ứng viên. Nếu vẫn bằng dùng thứ tự phương pháp/grid đã khóa. Ngưỡng 0.01 không phải kiểm định thống kê. Báo thêm paired delta MCC so baseline trên cùng fold, tỷ lệ giảm chiều 1−k/79, tần suất chọn cột và Jaccard từng cặp tập con. Năm fold không phải năm thí nghiệm độc lập.

### Khóa phương pháp và mở test

Chọn phương pháp bằng outer development; sau đó tune lại 3-fold grouped trên toàn development cho baseline và phương pháp thắng với cùng grid, có wrapper 3-fold riêng khi cần. Refit selector mới trên development, fit scaler/SVM cuối, khóa config/checksum và kiểm tra save/load/schema trước mở test. Không lấy tùy ý cấu hình outer làm cấu hình cuối. Test chỉ chấm một lần cho hai mô hình đã khóa; nếu baseline thắng chỉ chấm một mô hình. Không điều chỉnh phương pháp, ngưỡng hay extractor từ test. Thiếu phương pháp hoặc thiếu fold thì run partial, chưa có winner chính thức và test tiếp tục niêm phong.

### Ngân sách, thời gian và tái lập

Budget khởi điểm 2 giờ/phương pháp/outer fold gồm inner tuning và outer refit; final tuning+refit có scope budget riêng dự kiến 2 giờ/phương pháp. Timeout phải ghi phần dở và không coi là complete. Chạy tuần tự, workers=1 ban đầu; thay budget phải phiên bản hóa trước test. Checkpoint chỉ resume khi checksum/môi trường tương thích và cộng dồn thời gian đã dùng.

Đo wall-clock monotonic, tách selection/tuning/refit và tổng fit không chồng lặp; không cộng selection vào tuning lần nữa vì selection nằm bên trong tuning. Lưu phần cứng, phiên bản, seeds, manifest mọi tầng, predictions, score, tập cột có thứ tự, log/cảnh báo, event timing và chính sách cache. Báo riêng độ trễ vector cold/warm; chuỗi end-to-end chỉ đo khi extractor đã xác minh. Ít cột SVM không tự làm giảm chi phí extractor nếu vẫn tính đủ 79 cột.

## Kết quả

**Chưa có kết quả test.** Ba phương pháp đầu đã chạy 5 outer fold trên development (seed 42, cùng manifest); bảng sau là kết quả development, không phải điểm test và không phải kết quả cuối. Mọi ô “chưa chạy” biểu thị chưa có số đo, không là 0. Không chép số liệu bài báo vào bảng này.

| Phương pháp | MCC mean ± SD; n_valid/5 | Chỉ số phụ: BA/Acc/Prec/Rec/Spec/F1/AUC | Số chiều thực chọn mean [min,max] | Tổng fit / wall; selection/tuning/refit | Trạng thái |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0,805 ± 0,044; 5/5 | 0,900 / 0,900 / 0,895 / 0,911 / 0,890 / 0,901 / 0,968 | 79 [79,79] | 2,77 s / 2,77 s; 0 / 2,60 s / 0,16 s | complete — development |
| ANOVA | 0,797 ± 0,061; 5/5 | 0,898 / 0,898 / 0,892 / 0,908 / 0,887 / 0,899 / 0,967 | 42 [20,60] | 10,26 s / 10,26 s; 0,73 / 10,15 s / 0,10 s | complete — development |
| MI | 0,786 ± 0,034; 5/5 | 0,891 / 0,891 / 0,862 / 0,932 / 0,851 / 0,895 / 0,965 | 40 [30,60] | 151,43 s / 151,43 s; 141,33 / 149,74 s / 1,67 s | complete — development |
| SFS | chưa chạy | chưa chạy | chưa chạy | chưa chạy | chưa chạy |
| SFFS | chưa chạy | chưa chạy | chưa chạy | chưa chạy | chưa chạy |
| RFE | chưa chạy | chưa chạy | chưa chạy | chưa chạy | chưa chạy |

Paired delta MCC so baseline trên cùng fold: ANOVA −0,007 ± 0,024 (3/5 fold cao hơn), MI −0,019 ± 0,037 (2/5 fold cao hơn). Theo ngưỡng gần tương đương 0,01, ANOVA nằm trong ngưỡng còn MI thấp hơn; đây là mô tả development, chưa phải kết luận thắng. MI tốn selection gấp khoảng 194 lần ANOVA mà MCC trung bình không cao hơn. MCC từng fold — baseline: 0,769 / 0,778 / 0,869 / 0,831 / 0,776; ANOVA: 0,726 / 0,791 / 0,872 / 0,843 / 0,755; MI: 0,726 / 0,793 / 0,805 / 0,808 / 0,800.

Kết quả test, confusion matrix đầy đủ cho báo cáo, độ ổn định tập con, thời gian dự đoán và tập con cuối đều **chưa chạy** vì test còn niêm phong. Chưa có model thắng hay artifact huấn luyện. Khi có dữ liệu sẽ bổ sung bảng test riêng, ghi cấu hình khóa và các metric/null reasons; nếu baseline thắng tránh tạo hai dòng kết quả trùng. Báo đầy đủ timeout/failed/partial, không chỉ trình bày lần chạy thuận lợi.

## Thảo luận

### Chất lượng, số chiều và chi phí

Sau thực nghiệm cần đối chiếu MCC và các lỗi FP/FN với số cột giữ lại. Một tập con ít chiều chỉ có ích theo tiêu chí project khi chất lượng và tổng chi phí phù hợp; thời gian selection có thể lấn át lợi ích fit/predict. Tính speedup chỉ khi thời gian mẫu số dương và cùng máy, input, cache, workers; tách chi phí xây dựng model khỏi suy luận. Hiện chưa thể kết luận có cải thiện hoặc giảm overfitting. Nếu baseline đạt lựa chọn tốt nhất theo quy tắc đã khóa, kết quả đó vẫn trả lời câu hỏi nghiên cứu và phải được báo trung thực.

### Độ ổn định và diễn giải

Cần điền tần suất từng cột, Jaccard các outer subsets và tỷ lệ thuộc ba nhóm đặc trưng. Tập con khác nhau nhưng MCC gần nhau có thể cho thấy nhiều lựa chọn dự đoán tương đương; cần đọc cùng k và phụ thuộc giữa các descriptor. Không suy một cột được chọn thường xuyên là nguyên nhân sinh học của dị ứng; không suy cột ít được chọn là vô nghĩa sinh học. Ranking phụ thuộc dữ liệu, thuật toán và cấu hình.

### Giới hạn và khả năng khái quát

Nguồn gốc workbook, nhãn và ánh xạ descriptor chưa được xác thực đầy đủ. Chỉ chia nhóm vector trùng không bảo đảm độc lập theo chuỗi hoặc họ protein; thiếu chuỗi/accession hạn chế đánh giá homology và khả năng khái quát sang họ mới. Outer score của phương pháp thắng đã tham gia lựa chọn giữa nhiều phương pháp nên không là ước lượng hoàn toàn không thiên lệch sau chọn; test khóa là đánh giá cuối trong phạm vi dữ liệu này. Kết quả trên bảng cân bằng hiện có chưa đủ khẳng định hành vi trên quần thể có tỷ lệ lớp khác.

Extractor chưa xác minh là giới hạn riêng của demo chuỗi; không thể dùng thành công parse FASTA làm bằng chứng dự đoán tương thích. Đánh giá của project là nghiên cứu phân loại theo nhãn dữ liệu, chưa xác lập tính ứng dụng sinh học ngoài phạm vi đó. Khi có kết quả cần nêu rõ ảnh hưởng budget, hội tụ, phương pháp thiếu fold và giới hạn grid trước khi giải thích khác biệt.

## Kết luận và hướng phát triển

Bản thảo đã xác định bài toán, sáu phương pháp và một thiết kế đánh giá thống nhất có giữ nhóm, tách tuning khỏi đánh giá và giữ test cho bước cuối. Ba phương pháp đầu đã có kết quả development; chưa có điểm test, phương pháp thắng hay demo chuỗi được nghiệm thu.

Các bước tiếp theo là triển khai SFS/SFFS/RFE với wrapper 3 fold, hoàn tất so sánh trên development, khóa phương pháp/cấu hình rồi final tuning/refit trên toàn development trước khi mở test. Song song, cần truy nguyên workbook và thu thập chuỗi–vector tham chiếu để xác minh extractor. Nếu thu thập được chuỗi/accession, nghiên cứu có thể bổ sung chia theo tương đồng với group rule mới trước chạy; SBS/SBFS/Random Forest selection là mở rộng sau khi kiểm soát ngân sách. Mọi kết luận sau này phải dựa trên kết quả đo, kể cả trường hợp không cải thiện baseline.

## Tài liệu tham khảo

Các nguồn primary sau đã mở ngày 03/11/2026; trang stable không thay thế dependency lock. Nguồn giải thích cơ chế, không xác nhận kết quả project.

1. Nedyalkova, M. và cộng sự (2023). *Sequence-Based Prediction of Plant Allergenic Proteins: Machine Learning Classification Approach*. ACS Omega, 8(4), 3698–3704. [Toàn văn](https://pmc.ncbi.nlm.nih.gov/articles/PMC9893444/), [DOI 10.1021/acsomega.2c02842](https://doi.org/10.1021/acsomega.2c02842). Nguồn bối cảnh và descriptor; không dùng điểm số làm kết quả project.
2. scikit-learn. [Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html). Nguồn SVM, RBF, scale và decision function.
3. scikit-learn. [Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html). Nguồn filter và RFE.
4. Raschka và tài liệu mlxtend. [SequentialFeatureSelector](https://rasbt.github.io/mlxtend/user_guide/feature_selection/SequentialFeatureSelector/). Nguồn forward/floating selection.
5. scikit-learn. [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html). Nguồn train-only preprocessing và leakage.
6. scikit-learn. [Nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html). Nguồn tách tuning/evaluation.
7. scikit-learn. [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html). Nguồn group CV.
8. scikit-learn. [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html). Nguồn định nghĩa metric; null/tie/budget là quy tắc project.
9. Tài liệu nội bộ: [Project overview](project-overview.md), [Technical guide](technical-guide.md), [Experiment protocol](experiment-protocol.md). Nguồn khảo sát workbook, schema, phạm vi và quyết định vận hành; không là bằng chứng mô hình đã chạy.
