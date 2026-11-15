# Tin Sinh

Tin Sinh nghiên cứu phân loại protein thực vật thành dị nguyên (`1`) và không dị nguyên (`0`), so sánh baseline đủ 79 đặc trưng với ANOVA, MI, SFS, SFFS và RFE; mọi bộ phân loại cuối dự kiến dùng SVM RBF.

**Trạng thái 15/11/2026:** có bộ tài liệu thiết kế, bản thảo báo cáo, module dữ liệu/chia fold, metric, baseline và hai filter ANOVA/MI đã kiểm thử; cả ba phương pháp đã chạy 5 outer fold trên development. Chưa chạy test, chưa có SFS/SFFS/RFE, chưa có phương pháp thắng hay demo chuỗi được nghiệm thu. Các giao diện CLI còn lại trong tài liệu là dự kiến, chưa phải lệnh chạy đã kiểm chứng.

## Dữ liệu hiện có

**Đường dẫn chuẩn:** `dataset.xlsx` tại gốc repo, sheet `S1-TableS1` — dùng đúng tên này trong code, config và lệnh CLI. Workbook được cung cấp riêng, được ignore qua `.gitignore` (`dataset*.xlsx`) và không được commit.

Workbook có header dòng 3, 954 mẫu có tên ở dòng 4–957: tên ở B, 79 đặc trưng ở C–CC; 477 tiền tố `a`, 477 tiền tố `na`. Nhãn kiểm tra `na` trước `a`: `na -> 0`, `a -> 1`. Đặc trưng gồm 33 thành phần, 36 TGR và 10 lý–hóa; giữ nguyên thứ tự workbook, kể cả HYS xen giữa nhóm. Tên cột nguồn có nháy đơn bao ngoài (`'AAC1'`) và cột A là số thứ tự rỗng; loader phải bóc nháy và bỏ cột A.

SHA-256 đã đối chiếu: `4353f06e37cc595904c8feb9258a68d65a24f1475f0b02ef4a83f77863d8d20f`.

**Audit đọc-chỉ ngày 14/11/2026** (`tin_sinh.data.load_dataset`): đúng 954 dòng có tên và 79 cột theo thứ tự; 0 ô thiếu, 0 ô không phải số, toàn bộ hữu hạn `float64`; 477 nhãn `a` / 477 `na`, không có tiền tố lạ; 0 cột hằng; **73 nhóm vector trùng phủ 148 dòng, 0 nhóm xung đột nhãn**. 148 dòng này bắt buộc phải giữ cùng phía ở mọi phép chia. Chưa xác thực workbook là phụ lục gốc của bài báo, chưa có chuỗi/accession và chưa xác thực sinh học nhãn; xem nguồn và giới hạn trong tổng quan.

## Hiện trạng code

Đã có **module dữ liệu, chia fold, metric và ba phương pháp đầu**:

- `tin_sinh/schema.py` — 79 tên theo thứ tự workbook, checksum JSON canonical.
- `tin_sinh/data.py` — `load_dataset` + audit gộp trong loader (`AuditError`).
- `tin_sinh/split.py` — `build_split_plan`: holdout → 5 outer → 3 inner → 3 wrapper, giữ nhóm vector trùng, xuất manifest JSON.
- `tin_sinh/metrics.py` — metric nhị phân, mọi mẫu số 0 trả `null` kèm lý do; MCC là chỉ số chính.
- `tin_sinh/selection.py` — ANOVA F-score và MI top-k, fit trên train của từng scope, cột hằng nhận `-inf`, hòa điểm theo thứ tự schema.
- `tin_sinh/training.py` — pipeline `StandardScaler + SVC(rbf)`; baseline tune 6 cặp C/gamma, ANOVA/MI tune 36 bộ k/C/gamma bằng 3 inner fold; refit và chấm outer val **một lần**.
- `tin_sinh/__main__.py` — CLI `data`, `split`, `experiment --method baseline|anova|mi`.

Test: `tests/` — 86 test chạy trên `dataset.xlsx` cục bộ.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
.venv\Scripts\python -m tin_sinh data --dataset dataset.xlsx --lock
.venv\Scripts\python -m tin_sinh split --dataset dataset.xlsx --seed 42 --out runs/smoke-42/manifest.json
.venv\Scripts\python -m tin_sinh experiment --method baseline --seed 42 --out runs/baseline-dev
.venv\Scripts\python -m tin_sinh experiment --method anova --seed 42 --out runs/anova-dev
.venv\Scripts\python -m tin_sinh experiment --method mi --seed 42 --out runs/mi-dev
.venv\Scripts\python -m pytest tests -q
```

### Kết quả sơ bộ — 5 outer fold development, seed 42

Ba run dùng chung manifest checksum `9b6d0397…ccd2dc`. **Tập test chưa mở.**

| Phương pháp | Run ID | MCC mean ± SD (n=5) | BA/Acc/Prec/Rec/Spec/F1/AUC | k mean [min,max] | Selection / tổng wall |
| --- | --- | --- | --- | --- | --- |
| Baseline | `baseline-dev-20261115-163318` | **0,805 ± 0,044** | 0,900/0,900/0,895/0,911/0,890/0,901/0,968 | 79 [79,79] | 0 / 2,77 s |
| ANOVA | `anova-dev-20261115-162401` | 0,797 ± 0,061 | 0,898/0,898/0,892/0,908/0,887/0,899/0,967 | 42 [20,60] | 0,73 / 10,26 s |
| MI | `mi-dev-20261115-162642` | 0,786 ± 0,034 | 0,891/0,891/0,862/0,932/0,851/0,895/0,965 | 40 [30,60] | 141,33 / 151,43 s |

MCC từng fold — baseline: 0,769 / 0,778 / 0,869 / 0,831 / 0,776; ANOVA: 0,726 / 0,791 / 0,872 / 0,843 / 0,755; MI: 0,726 / 0,793 / 0,805 / 0,808 / 0,800. Paired delta so baseline trên cùng fold: ANOVA −0,007 ± 0,024 (3/5 fold cao hơn), MI −0,019 ± 0,037 (2/5). Theo quy tắc gần tương đương 0,01, ANOVA nằm trong ngưỡng còn MI thấp hơn; đây là mô tả development, chưa đủ để chọn phương pháp thắng. MI tốn selection gấp ~194 lần ANOVA mà chưa cải thiện MCC. Chưa có SFS/SFFS/RFE, đánh giá test hay dự đoán.

## Đọc tài liệu

| Người đọc / mục đích | Tài liệu |
| --- | --- |
| Nắm bài toán, phạm vi, dữ liệu và nguồn | [Tổng quan project](docs/project-overview.md) |
| Triển khai loader, schema 79 cột, module, artifact và demo | [Hướng dẫn kỹ thuật](docs/technical-guide.md) |
| Thực hiện chia dữ liệu, tuning, đánh giá và đo thời gian | [Protocol thực nghiệm](docs/experiment-protocol.md) |
| Đọc bản thảo báo cáo môn học và các bảng chưa có số đo | [Báo cáo môn học](docs/course-report.md) |
| Truy nguyên quyết định thiết kế | [Thiết kế đã duyệt](docs/superpowers/specs/2026-11-03-tin-sinh-design.md) |

Hướng dẫn kỹ thuật sở hữu schema và hợp đồng module; protocol sở hữu cấu hình/đánh giá. Báo cáo dẫn chiếu hai tài liệu này; bảng kết quả ghi rõ run development nào đã chạy và ô nào còn **chưa chạy**, không phải số đo bằng 0 hay kết quả bài báo.

## Điều kiện bắt đầu triển khai

Nhánh huấn luyện từ bảng đã qua audit dữ liệu và có manifest chia 4 tầng (`tin_sinh.data`, `tin_sinh.split`): đúng đủ 79 cột theo thứ tự, giá trị hữu hạn, nhãn/ID hợp lệ, nhóm vector trùng đã gán, không có xung đột nhãn, test/development không giao mẫu lẫn nhóm. Baseline và ANOVA/MI đã fit trên chính manifest này. Việc còn lại là SFS/SFFS/RFE, khóa lựa chọn rồi final tuning/refit trên toàn development. Protocol quy định development/test khoảng 80/20, seed 42, nested CV 5 outer/3 inner và 3 wrapper folds riêng cho SFS/SFFS; MCC là chỉ số chính. Chỉ mở test cho baseline và phương pháp thắng sau khi khóa lựa chọn; timeout hoặc thiếu fold không là kết quả hoàn chỉnh.

Nhánh FASTA/chuỗi thô còn phụ thuộc công thức và constants: thứ tự/thang đo AAC, ánh xạ RGR/TGR, thứ tự cặp/mẫu số, accession và bảng AAindex cùng các chi tiết chưa xác minh. Cần truy nguyên nguồn và kiểm chứng đủ 79 cột bằng cặp chuỗi–vector tham chiếu trước nghiệm thu extractor. Không tự thay công thức gần giống; artifact phải giữ `sequence_prediction_enabled=false` khi chưa đạt điều kiện. FASTA riêng không có vector tham chiếu không chứng minh tương thích; decision score không phải xác suất.
