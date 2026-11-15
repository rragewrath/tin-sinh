# Hướng dẫn kỹ thuật Tin Sinh

Ngày 03/11/2026, cập nhật 15/11/2026. Đây là hợp đồng triển khai; **`tin_sinh.data` (loader + audit), `tin_sinh.split` (manifest 4 tầng), `tin_sinh.metrics`, `tin_sinh.selection` (ANOVA/MI) và `tin_sinh.training` (baseline + hai filter) đã được cài đặt, 86 test**; SFS/SFFS/RFE, đánh giá test và dự đoán từ chuỗi chưa có code. Từ điển có đủ tên 79 cột nhưng **chưa hoàn chỉnh về công thức**. Huấn luyện từ bảng có thể triển khai sau audit; dự đoán từ chuỗi phải chờ xác minh extractor. Xem [tổng quan](project-overview.md) và [thiết kế](superpowers/specs/2026-11-03-tin-sinh-design.md).

## Hợp đồng dữ liệu

`dataset.xlsx` tại gốc repo, sheet `S1-TableS1`: header dòng 3, mẫu dòng 4–957, tên B, feature C–CC. Khảo sát XML chỉ đọc xác nhận 954 tên, 477 tiền tố `a`, 477 `na`, 79 tên cột duy nhất. **Audit đọc-chỉ ngày 14/11/2026** (`tin_sinh.data.load_dataset`) đã kiểm tra kiểu số, hữu hạn, vector trùng và xung đột nhãn: 0 ô thiếu/không phải số, toàn bộ hữu hạn `float64`, 0 cột hằng, **73 nhóm vector trùng phủ 148 dòng, 0 nhóm xung đột nhãn**; chưa xác thực sinh học nhãn và chưa xác thực nguồn gốc workbook. SHA-256: `4353f06e37cc595904c8feb9258a68d65a24f1475f0b02ef4a83f77863d8d20f`.

Header nguồn thực có dấu nháy đơn bao quanh, ví dụ `'AAC1'`. Loader chỉ loại đúng một cặp nháy đơn bao ngoài để có tên chuẩn `AAC1`; giữ raw header trong audit. Không đổi tên, sort hoặc tự sửa cột. So sánh toàn bộ thứ tự với bảng dưới; thiếu/thừa/trùng/sai vị trí là lỗi. HYS là feature thứ 29, cột AE. Tên và số thứ tự không là feature. Kiểm tra `na` trước `a`, map `na -> 0`, `a -> 1`; tiền tố khác là lỗi. Không suy nguồn gốc workbook từ số lượng mẫu giống bài báo.

Kiểu số chuẩn đầu ra là float64, nhãn int64 thuộc {0,1}; cấm NaN/Inf, chuỗi số không được ép âm thầm, cấm thay thiếu bằng 0. Audit lưu vị trí Excel và lý do; không sửa workbook. Vector trùng được xác định trên giá trị số 79 chiều chính xác sau parse (chuẩn hóa -0 thành 0, không làm tròn); lưu group ID ổn định. Nhóm xung đột nhãn được báo riêng, không tự xóa; dừng thí nghiệm để xử lý rõ. Mọi split phải giữ nhóm cùng phía.

## Schema 79 đặc trưng

Bảng giữ nguyên thứ tự workbook, index bắt đầu 1. Nhóm `TP` = thành phần (33), `TGR` = 36, `LH` = lý–hóa (10). Mã A/E/H/R/T/P trỏ tới quy tắc dưới; mỗi quy tắc quy định công thức, mẫu số, đơn vị, ánh xạ và nguồn. `?` nghĩa chưa xác minh, không phải 0. Không sử dụng bảng này như extractor đã nghiệm thu.

| # | Cột | Tên chuẩn | Nhóm | Quy tắc / ánh xạ | Mẫu số; đơn vị | Nguồn / trạng thái |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | C | AAC1 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 2 | D | AAC2 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 3 | E | AAC3 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 4 | F | AAC4 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 5 | G | AAC5 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 6 | H | AAC6 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 7 | I | AAC7 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 8 | J | AAC8 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 9 | K | AAC9 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 10 | L | AAC10 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 11 | M | AAC11 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 12 | N | AAC12 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 13 | O | AAC13 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 14 | P | AAC14 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 15 | Q | AAC15 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 16 | R | AAC16 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 17 | S | AAC17 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 18 | T | AAC18 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 19 | U | AAC19 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 20 | V | AAC20 | TP | A: AA tương ứng ? | L?; tỉ lệ hay % ? | [S1], thiếu thứ tự/scale |
| 21 | W | ELC1 | TP | E1 | L?; tỉ lệ hay % ? | [S1] Table 1; scale ? |
| 22 | X | ELC2 | TP | E2 | L?; tỉ lệ hay % ? | [S1] Table 1; scale ? |
| 23 | Y | ELC3 | TP | E3 | L?; tỉ lệ hay % ? | [S1] Table 1; scale ? |
| 24 | Z | ELC4 | TP | E4 | L?; tỉ lệ hay % ? | [S1] Table 1; scale ? |
| 25 | AA | ELC5 | TP | E5 | L?; tỉ lệ hay % ? | [S1] Table 1; scale ? |
| 26 | AB | ELC6 | TP | E6 | L?; tỉ lệ hay % ? | [S1] Table 1; scale ? |
| 27 | AC | HYD1 | TP | H1 | L?; tỉ lệ hay % ? | [S1]; scale ? |
| 28 | AD | HYD2 | TP | H2 | L?; tỉ lệ hay % ? | [S1]; scale ? |
| 29 | AE | HYS | LH | P: HYS | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |
| 30 | AF | RGR1 | TP | R1: chưa chốt | L?; tỉ lệ hay % ? | [S1] Table 2 mâu thuẫn |
| 31 | AG | RGR2 | TP | R2: chưa chốt | L?; tỉ lệ hay % ? | [S1] Table 2 mâu thuẫn |
| 32 | AH | RGR3 | TP | R3: chưa chốt | L?; tỉ lệ hay % ? | [S1] Table 2 mâu thuẫn |
| 33 | AI | RGR4 | TP | R4: chưa chốt | L?; tỉ lệ hay % ? | [S1] Table 2 mâu thuẫn |
| 34 | AJ | RGR5 | TP | R5: chưa chốt | L?; tỉ lệ hay % ? | [S1] Table 2 mâu thuẫn |
| 35 | AK | TGR1 | TGR | T: cặp thứ 1 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 36 | AL | TGR2 | TGR | T: cặp thứ 2 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 37 | AM | TGR3 | TGR | T: cặp thứ 3 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 38 | AN | TGR4 | TGR | T: cặp thứ 4 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 39 | AO | TGR5 | TGR | T: cặp thứ 5 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 40 | AP | TGR6 | TGR | T: cặp thứ 6 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 41 | AQ | TGR7 | TGR | T: cặp thứ 7 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 42 | AR | TGR8 | TGR | T: cặp thứ 8 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 43 | AS | TGR9 | TGR | T: cặp thứ 9 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 44 | AT | TGR10 | TGR | T: cặp thứ 10 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 45 | AU | TGR11 | TGR | T: cặp thứ 11 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 46 | AV | TGR12 | TGR | T: cặp thứ 12 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 47 | AW | TGR13 | TGR | T: cặp thứ 13 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 48 | AX | TGR14 | TGR | T: cặp thứ 14 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 49 | AY | TGR15 | TGR | T: cặp thứ 15 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 50 | AZ | TGR16 | TGR | T: cặp thứ 16 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 51 | BA | TGR17 | TGR | T: cặp thứ 17 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 52 | BB | TGR18 | TGR | T: cặp thứ 18 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 53 | BC | TGR19 | TGR | T: cặp thứ 19 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 54 | BD | TGR20 | TGR | T: cặp thứ 20 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 55 | BE | TGR21 | TGR | T: cặp thứ 21 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 56 | BF | TGR22 | TGR | T: cặp thứ 22 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 57 | BG | TGR23 | TGR | T: cặp thứ 23 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 58 | BH | TGR24 | TGR | T: cặp thứ 24 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 59 | BI | TGR25 | TGR | T: cặp thứ 25 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 60 | BJ | TGR26 | TGR | T: cặp thứ 26 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 61 | BK | TGR27 | TGR | T: cặp thứ 27 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 62 | BL | TGR28 | TGR | T: cặp thứ 28 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 63 | BM | TGR29 | TGR | T: cặp thứ 29 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 64 | BN | TGR30 | TGR | T: cặp thứ 30 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 65 | BO | TGR31 | TGR | T: cặp thứ 31 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 66 | BP | TGR32 | TGR | T: cặp thứ 32 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 67 | BQ | TGR33 | TGR | T: cặp thứ 33 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 68 | BR | TGR34 | TGR | T: cặp thứ 34 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 69 | BS | TGR35 | TGR | T: cặp thứ 35 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 70 | BT | TGR36 | TGR | T: cặp thứ 36 ? | ?; tỉ lệ hay % ? | [S1] Table 3; mapping ? |
| 71 | BU | ASA1 | LH | P: ASA1 | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |
| 72 | BV | ASA2 | LH | P: ASA2 | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |
| 73 | BW | VAN | LH | P: VAN | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |
| 74 | BX | GYR | LH | P: GYR | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |
| 75 | BY | HDN | LH | P: HDN | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |
| 76 | BZ | PRT | LH | P: PRT | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |
| 77 | CA | FLX | LH | P: FLX | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |
| 78 | CB | CHR | LH | P: CHR | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |
| 79 | CC | RNG | LH | P: RNG | 1 nếu tổng; đơn vị chỉ số ? | [S1]/[S2]; bảng 20 AA ? |

## Quy tắc trích xuất và trạng thái xác minh

Ký hiệu: chuỗi chuẩn s, L = độ dài; n(G) đếm residue thuộc G. Dưới đây phân biệt mô tả nguồn với công thức tương thích workbook. Không dùng quan sát giá trị để suy duy nhất công thức.

- **A:** mô tả AAC là tần suất từng AA. Dạng ứng viên n(AA)/L; thứ tự AAC1–20 và scale 1 hay 100 chưa được khóa. Cần bảng S1/S2 hoặc code tác giả và cặp chuỗi–vector, không tự mặc định thứ tự alphabet.
- **E/H:** nguồn cho nhóm E1=DEPA, E2=VLI, E3=KNR, E4=FYMTQ, E5=GHWS, E6=C; H1=ACFILMPVWY, H2=DEGHKNQRST. Đếm nhóm đã có căn cứ; chuẩn hóa để khớp workbook còn thiếu. Công thức minh họa tỉ phần f(G)=n(G)/L không chứng minh workbook dùng cùng scale.
- **R:** Table 2 có V ở hai nhóm, thiếu Y. Không thay V bằng Y theo trực giác. Cả năm mapping phải chờ phụ lục, tài liệu gốc Kedarisetti hoặc xác nhận tác giả kèm vector kiểm chứng.
- **T:** Table 3 có sáu nhóm nhưng ví dụ chuyển đổi không khớp và không giữ độ dài. Có 36 cặp có hướng; chưa đủ chứng cứ thứ tự TGR1–36 và mẫu số (L, L−1 hay quy tắc khác). Không lấy tích Descartes theo thứ tự tự chọn. Cần bảng cặp, code và chuỗi có cặp lặp/đảo chiều để kiểm chứng.
- **P:** nguồn mô tả cộng chỉ số residue và dẫn AAindex 9.2. Chưa có bảng hằng số 20 AA, accession từng chỉ số, đơn vị và quy tắc ASA/HDN đủ để coding. Tên tương tự trong AAindex hiện tại không xác nhận đúng bảng lịch sử. Mỗi bảng cần accession, phiên bản, 20 giá trị có thứ tự và checksum; chưa được điền giá trị hoặc gán 0.

Ví dụ tính tay chỉ cho phép đếm đã xác minh: `ACDE` có L=4, E1 đếm 3, E6 đếm 1; H1 đếm 2, H2 đếm 2. Theo quy ước tỉ phần minh họa, E1=3/4, E6=1/4, H1=H2=1/2; nếu phần trăm sẽ khác 100 lần. Đây không phải vector tham chiếu workbook và không xác minh extractor. Chuỗi ngắn dưới 2 bị từ chối theo hợp đồng project trước mọi công thức.

## Hợp đồng module

Các kiểu bên dưới là đặc tả ngôn ngữ trung lập, biểu diễn dự kiến bằng dataclass/typed object. `DatasetBundle` và lỗi audit đã được cài đặt trong `tin_sinh.data`/`tin_sinh.errors`; các kiểu còn lại chưa có file Python. Trường bắt buộc không được trả None trừ nơi ghi rõ. Tuple/list feature đều có thứ tự; mọi số output phải hữu hạn.

| Kiểu | Trường và bất biến |
| --- | --- |
| DatasetBundle | `X: float64[n,79]`, `y: int64[n]`; `sample_ids: tuple[str,n]` (tên B duy nhất), `source_rows: tuple[int,n]`, `feature_names: tuple[str,79]` đúng bảng; `duplicate_group_ids: tuple[str,n]`; `schema_version: str`, `schema_checksum: str`, `dataset_sha256: str`; `audit_counts: map[str,int]` (số mẫu, số nhãn từng lớp, số nhóm, số nhóm/dòng trùng, số cột hằng). Dataclass frozen; tất cả mảng cùng thứ tự hàng nguồn. |
| Audit (không có kiểu riêng) | Audit được gộp vào `load_dataset`: vi phạm bất kỳ kiểm tra nào thì raise `AuditError` với `code`, `message`, `context` (dòng Excel/cột/sample_id, không chứa toàn bộ ô). Không có trạng thái `invalid` được trả về, nên không thể fit trên bundle chưa audit. |
| FeatureVector | `names: tuple[str,79]`, `values: tuple[float64,79]`; `schema_version`, `schema_checksum`, `extractor_version`, `constants_checksum`, `sequence_sha256: str`. values[i] thuộc names[i]; cấm vector rút gọn/partial. |
| ExperimentConfig | `run_id: str`, `dataset_path: str`, `output_path: str`, `schema_checksum: str`, `dataset_sha256: str`, `seed: int`, `methods: list[Method]` có thứ tự và không trùng; `splitter: str`, `group_rule: str`, `folds: map[str,int]`, `grid: map[str,list[float64 hoặc str hoặc int]]`, `metric: str`, `tie_break: list[str]`, `budgets: map[str,float64]`, `workers: int`. Budget có khóa scope `outer_fold` và `final_tuning_refit`, đơn vị giây, hữu hạn dương (khởi điểm 7200 mỗi scope); không nullable. Lưu cấu hình resolved bất biến; giá trị và quy tắc chuẩn ở [protocol](experiment-protocol.md). |
| RunSummary | `run_id: str`, `status: complete hoặc partial hoặc failed`, `config_checksum: str`, `dataset_sha256: str`, `manifest_path: str hoặc null`, `artifact_paths: list[str]`, `fold_results: list[FoldResult]`, `issues: list[Issue]`. Partial không có winner chính thức. |
| FoldResult | `method: Method`, `outer_fold: int` (chỉ số 0–4), `status: complete hoặc timeout hoặc failed`, `selected_names: list[str] hoặc null` có thứ tự schema, `params: map[str,int hoặc float64 hoặc str] hoặc null` (k/C/gamma đã chọn), `metrics: map[str,float64 hoặc null]`, `metric_null_reasons: map[str,str]`, `timing_seconds: map[str,float64 hoặc null]`, `log_path: str`, `predictions_path: str hoặc null`. Null cho tập con/params/predictions chưa hoàn tất; không dùng tập con đang tìm dở làm kết quả complete. Metric null kèm lý do theo protocol; timing dùng giây hữu hạn không âm, null nếu span chưa đo/không hoàn tất, không điền 0 giả. Các khóa timing và cách tránh cộng trùng theo mục 6 của protocol; thời gian đã tiêu tốn vẫn lưu khi timeout/failed. |
| PredictionResult | `label: 0 hoặc 1`, `label_name: non_allergen hoặc allergen`, `decision_score: float64`, `model_id`, `model_version`, `extractor_version`, `schema_version`, `schema_checksum: str`; score định hướng lớp 1 qua `classes_=[0,1]`, không là xác suất. |

| Hàm dự kiến | Hành vi và lỗi |
| --- | --- |
| `load_dataset(path) -> DatasetBundle` | Đọc sheet/range cố định, bóc một cặp nháy đơn ở header, audit rồi encode. Trả bundle thành công hoặc raise `AuditError` (`DATA_IO`, `SCHEMA_MISMATCH`, `INVALID_LABEL`, `DUPLICATE_ID`, `NON_NUMERIC`, `NON_FINITE`, `CONFLICTING_LABELS`); không trả bảng một phần để fit. Nhận thêm `expected_sha256`/`expected_schema_checksum` để khóa dữ liệu trước run. |
| `validate_sequence(text) -> str` | text là str; raw hoặc FASTA đúng một record có header và nội dung. Bỏ khoảng trắng, viết hoa; chỉ `ACDEFGHIKLMNPQRSTVWY`; không bỏ ký tự khác. Rỗng, nhiều record, FASTA thiếu sequence, ký tự B/J/O/U/X/Z/*/-/digit hoặc L<2 đều lỗi có vị trí. Không có giới hạn dài tùy tiện. |
| `extract_features(sequence, schema_version) -> FeatureVector` | Chỉ chuỗi chuẩn đã validate; từ chối schema không biết/chưa xác minh, constants thiếu, giá trị không hữu hạn. Hiện schema chỉ đọc bảng; extractor tương thích chưa được phép phát vector. |
| `run_experiment(config) -> RunSummary` | Validate config/audit/manifest trước fit; lỗi tiền điều kiện dừng. Timeout ghi partial/checkpoint; lỗi runtime ghi failed/log rồi trả summary, không xếp hạng thiếu fold. Không mở test để chữa lỗi lựa chọn. |
| `predict_sequence(text, model_bundle) -> PredictionResult` | validate → kiểm tra bundle/schema/extractor → extract đủ vector → pipeline transform/predict. Không fit lại. Lỗi input, artifact hỏng/không tin cậy, version/checksum/order khác hoặc extractor chưa xác minh thì từ chối. |

`Method` là một trong `baseline`, `ANOVA`, `MI`, `SFS`, `SFFS`, `RFE`; tên phương pháp và thứ tự phải nhất quán trong config và kết quả. Fold complete phải có tập con/params/predictions hoàn tất; mỗi metric không xác định vẫn giữ null và lý do, MCC null không đủ điều kiện xếp hạng.

`data` + `split` sở hữu parse/audit/nhãn/group/manifest; `features` sở hữu schema/constants/extractor; `selection` cung cấp selector/đường đi/budget (đã có filter ANOVA/MI); `training` sở hữu pipeline/tuning/refit/serialization (đã có baseline + ANOVA/MI); `evaluation` tính metric, timing, tổng hợp và predictions; `cli` chỉ parse input và gọi các hợp đồng, không chứa logic fit riêng.

Trình tự dự kiến: đóng băng audit và manifest development/test khoảng 80/20, seed 42; nested CV 5 outer/3 inner trên development. Mọi tầng giữ nhóm vector trùng. Scaler/selector chỉ fit phần train tương ứng. SFS/SFFS có 3-fold nội bộ riêng với scaler+SVM RBF cố định C=1, gamma=scale; RFE dùng LinearSVC C=1, bước 1 với scaling được fit đúng phạm vi. Refit pipeline trên outer train rồi chấm outer validation một lần. Không chuyển selector đã fit toàn development vào outer folds.

Baseline/ANOVA/MI/SFS/SFFS/RFE đều kết thúc SVM RBF. Grid cuối C={0.1,1,10}, gamma={scale,0.01}, k={5,10,20,30,40,60}; baseline 79. MCC chính, gần tương đương trong 0.01 rồi ưu tiên ít cột, ít tổng thời gian fit; đây là quy tắc thực dụng. Budget khởi điểm 2 giờ/phương pháp/outer fold. Chi tiết cấu hình phải lấy [protocol thực nghiệm](experiment-protocol.md) sau khi khóa phiên bản, không tự suy từ default thư viện. Chỉ baseline và phương pháp thắng đã khóa mới được chấm test.

## Giao diện dự kiến

Ví dụ CLI sau: `data`, `split`, `experiment --method baseline|anova|mi` **đã có**; các lệnh/phương pháp còn lại chưa triển khai.

```text
python -m tin_sinh data  --dataset dataset.xlsx --lock            # audit summary JSON
python -m tin_sinh split --dataset dataset.xlsx --seed 42 --out runs/<run-id>/manifest.json
python -m tin_sinh experiment --method baseline --seed 42 --out runs/<run-id>
python -m tin_sinh experiment --method anova --seed 42 --out runs/<run-id>
python -m tin_sinh experiment --method mi --seed 42 --out runs/<run-id>
python -m tin_sinh experiment --config configs/experiment.yaml    # dự kiến, chưa có config loader
python -m tin_sinh summarize --run runs/<run-id>                  # dự kiến
python -m tin_sinh predict --fasta demo.fasta --model artifacts/<model-id>  # dự kiến
```

`experiment` hiện chỉ chấm 5 outer fold của development và ghi `summary.json` + `predictions.csv`; tập test **không** được đọc. CLI xuất JSON cùng schema kết quả, lỗi ra stderr; exit 0 hoàn tất, 2 sai input/config/schema, 3 runtime/timeout/partial. `predict` phải từ chối chạy khi extractor chưa xác minh; không dùng giá trị tạm để demo.

## Artifact mô hình

Bundle gồm manifest có model ID/version, schema version/checksum và full 79 names; selected indices và names nhất quán theo schema; pipeline chứa mọi preprocessing, selector và SVM đã fit đúng thứ tự; label mapping/classes; extractor version và checksum constants; dataset/config/split checksum, commit, môi trường/thư viện, seed, phạm vi protein thực vật, thời điểm và provenance nguồn. Lưu baseline riêng mô hình thắng. Chỉ load artifact có nguồn tin cậy; format serialization chốt khi triển khai.

Checksum schema dự kiến là SHA-256 của UTF-8 JSON canonical (sort key, separator compact, không ASCII escape) gồm version, ordered names, quy tắc parse, formula IDs và checksums constants; không dùng checksum chỉ tên cột để chứng nhận công thức. Bundle bảng có thể tồn tại khi extractor chưa ready, nhưng phải có `sequence_prediction_enabled=false`; chưa gán checksum constants giả. Predict kiểm tra toàn bộ manifest trước transform; không sort vector để che lỗi thứ tự.

## Xử lý lỗi

Mã lỗi ổn định dự kiến: `DATA_IO`, `SCHEMA_MISMATCH`, `INVALID_LABEL`, `NON_NUMERIC`, `NON_FINITE`, `DUPLICATE_ID`, `CONFLICTING_LABELS`, `SPLIT_INFEASIBLE`, `INVALID_SEQUENCE`, `SEQUENCE_TOO_SHORT`, `MULTIPLE_FASTA_RECORDS`, `EXTRACTOR_UNVERIFIED`, `CONSTANTS_MISSING`, `BUNDLE_INCOMPATIBLE`, `BUDGET_EXCEEDED`, `FIT_FAILED`. Mỗi lỗi có code/message/context không chứa toàn chuỗi đầu vào. Nếu group không đủ lớp cho số fold chuẩn, dừng; không âm thầm giảm fold, impute, xóa mẫu hoặc đổi protocol.

## Kiểm chứng và tái lập

Đã cài đặt (`tests/test_data.py`, `tests/test_split.py`, `tests/test_metrics.py`, `tests/test_selection.py`, `tests/test_training.py`, `tests/test_cli.py`, 86 test): parser header có nháy, bỏ cột index, hoán vị/thiếu cột, nhãn `na` trước `a`, tên lặp, ô thiếu, ô không phải số, vector trùng cùng/khác nhãn, checksum khóa, lỗi file không tồn tại, CLI exit code. Trên workbook thật test chốt 954 dòng, 477/477 nhãn, 73 nhóm trùng phủ 148 dòng, thứ tự 79 cột.

Với split, test chốt: test/development không giao mẫu và không giao nhóm; 5 outer fold phủ development đúng một lần mỗi mẫu; 3 inner fold phủ đúng outer train; 3 wrapper fold phủ đúng inner train; mọi fold có đủ hai lớp; scope con khớp train của parent fold; cùng seed cho manifest checksum trùng, seed khác đổi phép chia; manifest tự chứa và ghi lại được; ca thiếu nhóm/một lớp/không đủ fold raise `SPLIT_INFEASIBLE`.

Với metric và baseline: metric có mẫu số 0 trả `null` kèm lý do (không thành 0), MCC khớp công thức thủ công, SD dùng ddof=1; baseline chốt 5/5 fold complete, thứ tự lưới C-major, mỗi mẫu development làm validation đúng một lần, predictions không chứa sample ID của test, chạy lại cho cùng MCC/params, budget cực nhỏ cho `partial` + timeout chứ không xếp hạng, ghi `summary.json`/`predictions.csv`. Kết quả development: MCC 0,805 ± 0,044 (5 fold, seed 42); test chưa mở.

Với ANOVA/MI: cột tín hiệu được xếp đầu, cột hằng nhận `-inf` và không bao giờ được chọn, top-k sắp theo thứ tự schema, hòa điểm giữ thứ tự schema, MI tái lập với seed 42, `k` ngoài khoảng bị từ chối, lưới 36 ứng viên theo thứ tự k→C→gamma. Chạy thật: mỗi mẫu development vẫn làm validation đúng một lần, `selected_names` đúng `k`, selection không vượt tuning/refit, chạy lại cho cùng tập con và MCC. Kết quả development: ANOVA 0,797 ± 0,061 với k trung bình 42; MI 0,786 ± 0,034 với k trung bình 40; test chưa mở.

Còn phải làm: kiểm chứng chuỗi raw/FASTA tương đương, invalid AA, nhiều record và L=0/1/2 (khi có extractor). Trước nghiệm thu extractor cần provenance công thức/hằng số, tính tay và các cặp chuỗi–vector nguồn bao phủ đủ 79 cột, cả nhóm AA, cặp TGR lặp/đảo, độ dài khác; đối chiếu tên/thứ tự và từng giá trị. Chốt tolerance theo độ chính xác nguồn trước so sánh, báo sai lệch từng cột; không nới để che sai công thức. Thiếu chuỗi tham chiếu hiện là phụ thuộc chưa giải quyết, không thể đảo ngược duy nhất vector để tạo chuỗi.

Lưu audit, manifest, config resolved, log/version/CPU/RAM/workers, metrics và predictions từng fold, selected names/path, timing không cộng trùng, timeout/checkpoint. Run ID riêng, không ghi đè. Kiểm tra save/load cho cùng score/label trong tolerance ghi rõ; kiểm tra model–extractor sai version/order bị từ chối. Các phép thử này là tiêu chí tương lai, chưa chạy trong nhiệm vụ tài liệu.

## Nguồn và phần cần xác minh tiếp

[S1] [Bài báo gốc](https://pmc.ncbi.nlm.nih.gov/articles/PMC9893444/), đọc 03/11/2026, mục Feature Extraction, Tables 1–4. Các nhận xét công thức trên chỉ là đối chiếu mô tả nguồn, không xác thực workbook.

[S2] [AAindex chính thức](https://www.genome.jp/aaindex/), đọc 03/11/2026: AAindex1 lưu 20 giá trị/chỉ số; chưa khớp accession lịch sử với workbook. Truy vấn [EISD860101](https://www.genome.jp/entry/aaindex:EISD860101) chưa đọc được nên không coi là bảng HYS đã xác minh.

[S3] Thử lại [ACS XLSX](https://pubs.acs.org/doi/suppl/10.1021/acsomega.2c02842/suppl_file/ao2c02842_si_001.xlsx) và [PMC XLSX](https://pmc.ncbi.nlm.nih.gov/articles/instance/9893444/bin/ao2c02842_si_001.xlsx) ngày 03/11/2026: công cụ báo không truy cập được. Lần thử trước trong cùng ngày nhận `Cache miss`. Chưa đọc phụ lục, chưa khẳng định workbook là bản gốc.

Bước tiếp theo có giới hạn rõ: lấy phụ lục công khai hoặc bản tác giả, kiểm tra checksum/provenance, tìm bảng thứ tự AAC/TGR và toàn bộ constants; đối chiếu tài liệu gốc được dẫn/mã tác giả nếu mâu thuẫn; lấy chuỗi/accession cùng vector nguồn rồi thực hiện kiểm chứng trên. Nếu nguồn vẫn thiếu, báo extractor chưa nghiệm thu, tiếp tục phần huấn luyện bảng sau audit. Không dùng công thức gần giống để dự đoán bằng model fit trên bảng cũ.
