# Tin Sinh

Tin Sinh nghiên cứu phân loại protein thực vật thành dị nguyên (`1`) và không dị nguyên (`0`), so sánh baseline đủ 79 đặc trưng với ANOVA, MI, SFS, SFFS và RFE; mọi bộ phân loại cuối dự kiến dùng SVM RBF.

**Trạng thái ngày 03/11/2026:** repository hiện có bộ tài liệu thiết kế và bản thảo báo cáo. Chưa triển khai code mô hình, chạy huấn luyện/thí nghiệm, có phương pháp thắng hoặc demo chuỗi được nghiệm thu. Các giao diện Python/CLI trong tài liệu đều là dự kiến, chưa phải lệnh chạy đã kiểm chứng.

## Dữ liệu hiện có

**Đường dẫn chuẩn:** `dataset.xlsx` tại gốc repo, sheet `S1-TableS1` — dùng đúng tên này trong code, config và lệnh CLI. Workbook được cung cấp riêng, được ignore qua `.gitignore` (`dataset*.xlsx`) và không được commit.

Workbook có header dòng 3, 954 mẫu có tên ở dòng 4–957: tên ở B, 79 đặc trưng ở C–CC; 477 tiền tố `a`, 477 tiền tố `na`. Nhãn kiểm tra `na` trước `a`: `na -> 0`, `a -> 1`. Đặc trưng gồm 33 thành phần, 36 TGR và 10 lý–hóa; giữ nguyên thứ tự workbook, kể cả HYS xen giữa nhóm. Tên cột nguồn có nháy đơn bao ngoài (`'AAC1'`) và cột A là số thứ tự rỗng; loader phải bóc nháy và bỏ cột A.

SHA-256 đã đối chiếu: `4353f06e37cc595904c8feb9258a68d65a24f1475f0b02ef4a83f77863d8d20f`.

**Audit đọc-chỉ ngày 14/11/2026** (`pandas`/`openpyxl`, script tạm không commit): đúng 954 dòng có tên và 79 cột theo thứ tự; 0 ô thiếu, 0 ô không phải số, toàn bộ hữu hạn `float64`; 477 nhãn `a` / 477 `na`, không có tiền tố lạ; 0 cột hằng; **73 nhóm vector trùng phủ 148 dòng, 0 nhóm xung đột nhãn**. 148 dòng này bắt buộc phải giữ cùng phía ở mọi phép chia. Chưa xác thực workbook là phụ lục gốc của bài báo, chưa có chuỗi/accession và chưa xác thực sinh học nhãn; xem nguồn và giới hạn trong tổng quan.

## Đọc tài liệu

| Người đọc / mục đích | Tài liệu |
| --- | --- |
| Nắm bài toán, phạm vi, dữ liệu và nguồn | [Tổng quan project](docs/project-overview.md) |
| Triển khai loader, schema 79 cột, module, artifact và demo | [Hướng dẫn kỹ thuật](docs/technical-guide.md) |
| Thực hiện chia dữ liệu, tuning, đánh giá và đo thời gian | [Protocol thực nghiệm](docs/experiment-protocol.md) |
| Đọc bản thảo báo cáo môn học và các bảng chưa có số đo | [Báo cáo môn học](docs/course-report.md) |
| Truy nguyên quyết định thiết kế | [Thiết kế đã duyệt](docs/superpowers/specs/2026-11-03-tin-sinh-design.md) |

Hướng dẫn kỹ thuật sở hữu schema và hợp đồng module; protocol sở hữu cấu hình/đánh giá. Báo cáo dẫn chiếu hai tài liệu này; bảng kết quả đều ghi **chưa chạy**, không phải số đo bằng 0 hay kết quả bài báo.

## Điều kiện bắt đầu triển khai

Nhánh huấn luyện từ bảng có thể bắt đầu sau khi chốt hợp đồng và triển khai audit: đúng đủ 79 cột theo thứ tự, giá trị hữu hạn, nhãn/ID hợp lệ, nhóm vector trùng và xung đột nhãn được xử lý rõ. Trước fit phải khóa config, môi trường, checksum và manifest có nhóm ở mọi tầng. Protocol quy định development/test khoảng 80/20, seed 42, nested CV 5 outer/3 inner và 3 wrapper folds riêng cho SFS/SFFS; MCC là chỉ số chính. Chỉ mở test cho baseline và phương pháp thắng sau khi khóa lựa chọn; timeout hoặc thiếu fold không là kết quả hoàn chỉnh.

Nhánh FASTA/chuỗi thô còn phụ thuộc công thức và constants: thứ tự/thang đo AAC, ánh xạ RGR/TGR, thứ tự cặp/mẫu số, accession và bảng AAindex cùng các chi tiết chưa xác minh. Cần truy nguyên nguồn và kiểm chứng đủ 79 cột bằng cặp chuỗi–vector tham chiếu trước nghiệm thu extractor. Không tự thay công thức gần giống; artifact phải giữ `sequence_prediction_enabled=false` khi chưa đạt điều kiện. FASTA riêng không có vector tham chiếu không chứng minh tương thích; decision score không phải xác suất.
