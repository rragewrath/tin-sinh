# Tổng quan project Tin Sinh

Trạng thái 15/11/2026: đã có module dữ liệu/chia fold, metric, baseline và hai filter ANOVA/MI; ba phương pháp đã chạy 5 outer fold trên development. Chưa chạy test, chưa có SFS/SFFS/RFE, phương pháp thắng hay demo chuỗi đã nghiệm thu.

## Bài toán

Tin Sinh nghiên cứu phân loại nhị phân protein thực vật thành dị nguyên (`1`) và không dị nguyên (`0`) bằng SVM. Trọng tâm là so sánh chọn đặc trưng trên cùng bảng dữ liệu, xem xét đồng thời chất lượng dự đoán, số đặc trưng và chi phí tính toán.

Câu hỏi nghiên cứu: phương pháp chọn đặc trưng nào phù hợp với SVM RBF trên dữ liệu hiện có? Có thể dùng ít đặc trưng hơn mà vẫn đạt MCC gần baseline không? Tập con được chọn có ổn định qua các fold và có giảm chi phí thực tế không?

Giả thuyết cần kiểm chứng là một số tập con có thể giữ chất lượng gần baseline với ít cột hơn; hướng tìm kiếm khác nhau có thể tạo ra các đánh đổi khác nhau. Không giả định trước rằng chọn đặc trưng sẽ tăng accuracy, giảm overfitting hoặc nhanh hơn; baseline có thể là lựa chọn cuối.

## Dữ liệu

Dữ liệu người dùng cung cấp là `dataset.xlsx`, sheet `S1-TableS1`: header dòng 3, 954 mẫu có tên ở dòng 4–957; cột B chứa tên, cột C–CC chứa 79 đặc trưng. Có 477 tên tiền tố `a` và 477 tên tiền tố `na`. Quy ước nhập là kiểm tra `na` trước `a`, mã hóa `na -> 0`, `a -> 1`; tên mẫu và số thứ tự chỉ là metadata, không đưa vào mô hình.

Audit ngày 14/11/2026 xác nhận 954 dòng, 79 cột đúng thứ tự, 0 ô thiếu/không phải số/không hữu hạn, 477/477 nhãn, 0 cột hằng; có 73 nhóm vector trùng phủ 148 dòng và 0 xung đột nhãn. Chưa có chuỗi gốc hoặc accession để đối chiếu từng mẫu; nhãn chưa được xác thực lại với cơ sở dữ liệu gốc.

| Nhóm theo thiết kế project | Cột | Số lượng |
| --- | --- | --- |
| Thành phần | AAC1–AAC20, ELC1–ELC6, HYD1–HYD2, RGR1–RGR5 | 33 |
| TGR | TGR1–TGR36 | 36 |
| Lý–hóa và AAindex | HYS, ASA1, ASA2, VAN, GYR, HDN, PRT, FLX, CHR, RNG | 10 |

Đây là cách gom nhóm của project. Schema chuẩn giữ thứ tự workbook; HYS nằm xen giữa các nhóm, vì vậy không xuất vector bằng cách nối ba nhóm theo bảng trên. Giữ nguyên workbook nguồn; checksum SHA-256 đã kiểm tra: `4353F06E37CC595904C8FEB9258A68D65A24F1475F0B02EF4A83F77863D8D20F`.

Bài báo nền mô tả dữ liệu 954 protein và bộ 79 descriptor, nhưng chưa xác nhận workbook người dùng là bản phụ lục gốc. Hai liên kết phụ lục đã được thử ngày 03/11/2026 nhưng công cụ không tải được; không suy từ số mẫu trùng nhau ra nguồn gốc đã xác thực. Xem các mục nguồn bên dưới.

## Phạm vi

Các phương pháp chính là baseline đủ 79 cột, ANOVA, mutual information (MI), SFS, SFFS và RFE; mọi bộ phân loại cuối đều là SVM RBF. Baseline, ANOVA và MI đã có code và kết quả development; SFS/SFFS/RFE chưa triển khai. RFE dùng SVM tuyến tính để chọn cột. SBS, SBFS và chọn theo Random Forest chỉ là mở rộng nếu đủ ngân sách.

Thiết kế đánh giá giữ khoảng 80% development và 20% test, seed 42; dùng nested CV 5 outer/3 inner trên development, có CV riêng bên trong SFS/SFFS. Nhóm vector trùng được giữ cùng phía ở mọi phép chia. Scaler và selector chỉ fit trên phần train tương ứng. Chọn phương pháp bằng development, khóa lựa chọn rồi chỉ đánh giá baseline và phương pháp thắng trên test. MCC là chỉ số chính; đồng thời báo cáo số cột, độ ổn định và thời gian. Cấu hình chi tiết được đặc tả riêng trong protocol thực nghiệm.

Không triển khai website, cloud, deep learning, mô hình cấu trúc 3D hoặc so sánh toàn diện mọi bộ phân loại ở phiên bản đầu. Project không tái lập toàn bộ bài báo và không dùng điểm số bài báo làm kết quả của mình.

## Đầu vào và đầu ra

- **Huấn luyện/so sánh:** nhận bảng 79 đặc trưng có sẵn; không bắt buộc FASTA của toàn bộ tập train. Đầu ra hiện có gồm audit, manifest chia dữ liệu, cấu hình/log, metrics từng fold, tập cột được chọn và thời gian; artifact baseline/phương pháp thắng chưa có.
- **Demo:** nhận một bản ghi FASTA hoặc chuỗi AA thô qua hàm Python/CLI dự kiến. Chuẩn hóa chữ hoa và khoảng trắng; chỉ nhận 20 AA chuẩn, từ chối ký tự sai và chuỗi dưới 2 AA. Đầu ra dự kiến gồm nhãn, decision score và phiên bản mô hình/extractor; decision score không phải xác suất.

Đường demo từ chuỗi chỉ được nghiệm thu sau khi extractor tương thích với schema huấn luyện được xác minh bằng công thức, hằng số và các cặp chuỗi–vector tham chiếu. Ánh xạ AAC, RGR/TGR, thứ tự cặp TGR, mẫu số và bảng AAindex còn cần đối chiếu; không tự thay bằng công thức gần giống. FASTA demo riêng chưa có vector tham chiếu không tự chứng minh tính tương thích. Thiếu chuỗi cũng hạn chế kiểm soát tương đồng protein; chia theo vector trùng không chứng minh các họ protein độc lập.

## Đóng góp dự kiến

Project dự kiến cung cấp so sánh nhất quán các phương pháp chọn đặc trưng cho SVM, quy trình đánh giá có thể chạy lại và phân tích đánh đổi chất lượng–số chiều–chi phí. Bài báo nền dùng SFS với KNN để đánh giá tập con; project chủ động tập trung vào SVM và mở rộng danh sách selector. Không chuyển diễn giải đặc trưng được chọn thành kết luận nhân quả sinh học.

Các đóng góp trên là mục tiêu, sẽ được kết luận theo thực nghiệm sau này, kể cả khi không cải thiện baseline. Hiện đã có kết quả development cho baseline/ANOVA/MI nhưng chưa có phương pháp thắng, tập con cuối hay điểm test.

## Nguồn tham khảo

1. Nedyalkova và cộng sự (2023), [Sequence-Based Prediction of Plant Allergenic Proteins: Machine Learning Classification Approach](https://pmc.ncbi.nlm.nih.gov/articles/PMC9893444/), DOI: [10.1021/acsomega.2c02842](https://doi.org/10.1021/acsomega.2c02842). Đã đọc ngày 03/11/2026. Mục **Structure of the Data Set** hỗ trợ mô tả dữ liệu bài báo; **Computational Framework**, **Feature Selection**, **Feature Selection Results** hỗ trợ việc SFS dùng KNN; **Table 4** hỗ trợ bộ 79 descriptor. Không chép kết quả bài báo vào project.
2. Phụ lục liên kết từ bài báo: [ACS XLSX](https://pubs.acs.org/doi/suppl/10.1021/acsomega.2c02842/suppl_file/ao2c02842_si_001.xlsx) và [PMC XLSX](https://pmc.ncbi.nlm.nih.gov/articles/instance/9893444/bin/ao2c02842_si_001.xlsx). Đã thử ngày 03/11/2026, đều trả lỗi `Cache miss`; chưa đọc được nội dung và chưa dùng để xác thực workbook.
3. [Thiết kế đã duyệt](superpowers/specs/2026-11-03-tin-sinh-design.md), mục 1–5 và 14: nguồn nội bộ cho phạm vi, khảo sát workbook và phân biệt training dạng bảng với demo FASTA; các cấu hình đánh giá là quyết định thiết kế project, không quy cho bài báo.
