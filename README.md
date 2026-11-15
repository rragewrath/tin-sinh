# Tin Sinh

Tin Sinh nghiên cứu phân loại protein thực vật thành dị nguyên (`1`) và không dị nguyên (`0`), so sánh baseline đủ 79 đặc trưng với ANOVA, MI, SFS, SFFS và RFE; mọi bộ phân loại cuối dự kiến dùng SVM RBF.

**Trạng thái 15/11/2026:** có bộ tài liệu thiết kế, bản thảo báo cáo, module dữ liệu/chia fold và baseline đã kiểm thử; baseline đã chạy 5 outer fold trên development. Chưa chạy test, chưa có phương pháp chọn đặc trưng nào được huấn luyện, chưa có phương pháp thắng hay demo chuỗi được nghiệm thu. Các giao diện CLI còn lại trong tài liệu là dự kiến, chưa phải lệnh chạy đã kiểm chứng.

## Dữ liệu hiện có

**Đường dẫn chuẩn:** `dataset.xlsx` tại gốc repo, sheet `S1-TableS1` — dùng đúng tên này trong code, config và lệnh CLI. Workbook được cung cấp riêng, được ignore qua `.gitignore` (`dataset*.xlsx`) và không được commit.

Workbook có header dòng 3, 954 mẫu có tên ở dòng 4–957: tên ở B, 79 đặc trưng ở C–CC; 477 tiền tố `a`, 477 tiền tố `na`. Nhãn kiểm tra `na` trước `a`: `na -> 0`, `a -> 1`. Đặc trưng gồm 33 thành phần, 36 TGR và 10 lý–hóa; giữ nguyên thứ tự workbook, kể cả HYS xen giữa nhóm. Tên cột nguồn có nháy đơn bao ngoài (`'AAC1'`) và cột A là số thứ tự rỗng; loader phải bóc nháy và bỏ cột A.

SHA-256 đã đối chiếu: `4353f06e37cc595904c8feb9258a68d65a24f1475f0b02ef4a83f77863d8d20f`.

**Audit đọc-chỉ ngày 14/11/2026** (`tin_sinh.data.load_dataset`): đúng 954 dòng có tên và 79 cột theo thứ tự; 0 ô thiếu, 0 ô không phải số, toàn bộ hữu hạn `float64`; 477 nhãn `a` / 477 `na`, không có tiền tố lạ; 0 cột hằng; **73 nhóm vector trùng phủ 148 dòng, 0 nhóm xung đột nhãn**. 148 dòng này bắt buộc phải giữ cùng phía ở mọi phép chia. Chưa xác thực workbook là phụ lục gốc của bài báo, chưa có chuỗi/accession và chưa xác thực sinh học nhãn; xem nguồn và giới hạn trong tổng quan.

## Hiện trạng code

Đã có **module dữ liệu, chia fold và baseline**:

- `tin_sinh/schema.py` — 79 tên theo thứ tự workbook, checksum JSON canonical.
- `tin_sinh/data.py` — `load_dataset` + audit gộp trong loader (`AuditError`).
- `tin_sinh/split.py` — `build_split_plan`: holdout → 5 outer → 3 inner → 3 wrapper, giữ nhóm vector trùng, xuất manifest JSON.
- `tin_sinh/metrics.py` — metric nhị phân, mọi mẫu số 0 trả `null` kèm lý do; MCC là chỉ số chính.
- `tin_sinh/training.py` — baseline `StandardScaler + SVC(rbf)`, tune 6 cặp C/gamma bằng 3 inner fold, refit và chấm outer val **một lần**.
- `tin_sinh/__main__.py` — CLI `data`, `split`, `experiment --method baseline`.

Test: `tests/` — 59 test chạy trên `dataset.xlsx` cục bộ.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
.venv\Scripts\python -m tin_sinh data --dataset dataset.xlsx --lock
.venv\Scripts\python -m tin_sinh split --dataset dataset.xlsx --seed 42 --out runs/smoke-42/manifest.json
.venv\Scripts\python -m tin_sinh experiment --method baseline --seed 42 --out runs/baseline-dev
.venv\Scripts\python -m pytest tests -q
```

### Kết quả sơ bộ baseline — 5 outer fold development, seed 42

Run `baseline-dev-20261115-155851`, manifest checksum `9b6d0397…ccd2dc`. **Tập test chưa mở.**

| Chỉ số | Mean ± SD (n=5) |
| --- | --- |
| **MCC** | **0,805 ± 0,044** |
| ROC-AUC | 0,968 ± 0,015 |
| Accuracy | 0,900 ± 0,023 |
| Balanced accuracy | 0,900 ± 0,023 |
| Precision / Recall / Specificity | 0,895 / 0,911 / 0,890 |
| F1 | 0,901 ± 0,024 |

MCC từng fold: 0,769 / 0,778 / 0,869 / 0,831 / 0,776. Cấu hình được chọn trong inner tuning: `C=1, gamma=scale` (2 fold), `C=10, gamma=scale` (2 fold), `C=10, gamma=0.01` (1 fold). Tổng wall-clock 2,59 s (tuning 2,43 s, refit 0,14 s). Đây là mốc so sánh cho các phương pháp chọn đặc trưng, chưa phải kết quả cuối. Chưa có module chọn đặc trưng, đánh giá test hay dự đoán.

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

Nhánh huấn luyện từ bảng đã qua audit dữ liệu và có manifest chia 4 tầng (`tin_sinh.data`, `tin_sinh.split`): đúng đủ 79 cột theo thứ tự, giá trị hữu hạn, nhãn/ID hợp lệ, nhóm vector trùng đã gán, không có xung đột nhãn, test/development không giao mẫu lẫn nhóm. Việc còn lại trước fit là khóa config, môi trường, checksum của run rồi viết module chọn đặc trưng/huấn luyện dùng chính manifest này. Protocol quy định development/test khoảng 80/20, seed 42, nested CV 5 outer/3 inner và 3 wrapper folds riêng cho SFS/SFFS; MCC là chỉ số chính. Chỉ mở test cho baseline và phương pháp thắng sau khi khóa lựa chọn; timeout hoặc thiếu fold không là kết quả hoàn chỉnh.

Nhánh FASTA/chuỗi thô còn phụ thuộc công thức và constants: thứ tự/thang đo AAC, ánh xạ RGR/TGR, thứ tự cặp/mẫu số, accession và bảng AAindex cùng các chi tiết chưa xác minh. Cần truy nguyên nguồn và kiểm chứng đủ 79 cột bằng cặp chuỗi–vector tham chiếu trước nghiệm thu extractor. Không tự thay công thức gần giống; artifact phải giữ `sequence_prediction_enabled=false` khi chưa đạt điều kiện. FASTA riêng không có vector tham chiếu không chứng minh tương thích; decision score không phải xác suất.
