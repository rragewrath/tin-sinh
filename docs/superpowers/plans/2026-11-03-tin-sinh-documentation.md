# Tin Sinh Documentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Tạo bộ tài liệu tiếng Việt mô tả project dự đoán dị nguyên thực vật bằng SVM, đủ rõ để lập trình và dùng làm bản thảo báo cáo môn học.

**Architecture:** Năm tài liệu Markdown liên kết với nhau, cùng dựa trên thiết kế đã duyệt. Hướng dẫn kỹ thuật sở hữu schema và hợp đồng triển khai; quy trình thực nghiệm sở hữu cấu hình đánh giá; tổng quan và báo cáo dẫn chiếu hai nguồn đó để tránh lệch phiên bản. Huấn luyện dùng bảng đặc trưng hiện có, demo dùng FASTA riêng.

**Tech Stack:** Markdown, Git; đọc workbook theo chế độ chỉ đọc; nguồn chính thức từ bài báo, phụ lục, AAindex và tài liệu scikit-learn/mlxtend. Không cài dependencies hay viết code mô hình trong kế hoạch này.

**Spec:** [Thiết kế đã duyệt](../specs/2026-11-03-tin-sinh-design.md).

## Global Constraints

- Sản phẩm của kế hoạch là tài liệu; chưa triển khai mô hình, chạy huấn luyện hay tạo kết quả thực nghiệm.
- Dữ liệu huấn luyện: `dataset.xlsx`, sheet `S1-TableS1`, header dòng 3, dữ liệu dòng 4–957, tên ở B, 79 đặc trưng ở C–CC.
- Có 954 mẫu có tên, 477 tiền tố `a`, 477 tiền tố `na`; nhãn `a -> 1`, `na -> 0`, kiểm tra `na` trước `a`.
- Giữ nguyên workbook nguồn và thay đổi dữ liệu đang có; chỉ stage/commit file tài liệu thuộc nhiệm vụ.
- Nhóm đặc trưng: 33 thành phần, 36 TGR, 10 lý–hóa; thứ tự chuẩn theo workbook, HYS nằm xen giữa các nhóm.
- Phương pháp chính: baseline 79 cột, ANOVA, MI, SFS, SFFS, RFE; mọi bộ phân loại cuối là SVM RBF. SBS/SBFS/Random Forest selection là mở rộng.
- Development/test khoảng 80/20; seed 42; nested CV 5 outer/3 inner; SFS/SFFS có 3-fold CV riêng; bảo toàn nhóm vector trùng ở mọi phép chia.
- SVM cuối: C = {0.1, 1, 10}, gamma = {'scale', 0.01}; k = {5, 10, 20, 30, 40, 60}; baseline 79.
- SFS/SFFS chấm tập con bằng scaler + SVM RBF cố định C=1, gamma='scale'; RFE dùng LinearSVC C=1, bước loại 1.
- MCC là chỉ số chính; ngưỡng gần tương đương 0.01, ưu tiên ít đặc trưng rồi ít tổng thời gian fit; đây là quy tắc thực dụng, không phải kiểm định thống kê.
- Budget khởi điểm 2 giờ/phương pháp/outer fold; timeout không được coi là kết quả hoàn chỉnh. Chỉ mở test cho baseline và phương pháp thắng sau khi khóa lựa chọn.
- FASTA demo một bản ghi hoặc chuỗi thô; chuẩn hóa chữ hoa/khoảng trắng; chỉ nhận 20 AA chuẩn; từ chối chuỗi dưới 2 AA; decision score không phải xác suất.
- Không bịa công thức, nguồn, kết quả hoặc lệnh đã chạy; nội dung chưa xác minh phải được ghi rõ trạng thái.

## Review Focus

1. Công thức/ánh xạ từ nguồn mâu thuẫn: hướng dẫn kỹ thuật phải tách điều đã xác minh khỏi giả thuyết, không âm thầm sửa (Task 2).
2. Thứ tự cột khác thứ tự ba nhóm: schema phải khớp workbook, đặc biệt HYS (Task 2).
3. Selector/scaler được fit ngoài fold: protocol phải chỉ rõ dữ liệu được phép thấy ở cả ba tầng CV (Task 3).
4. Chưa có thí nghiệm/code: báo cáo không có số giả và hướng dẫn không giới thiệu CLI dự kiến như đã chạy được (Task 2, 4, 5).
5. FASTA demo không có vector tham chiếu: không tuyên bố extractor tương thích chỉ vì trả đủ 79 số (Task 2, 4).

## File Structure

| File tạo mới | Trách nhiệm |
| --- | --- |
| `README.md` | Điểm vào, hiện trạng và mục lục tài liệu |
| `docs/project-overview.md` | Bài toán, dữ liệu, phạm vi, đầu vào/đầu ra, khác biệt với nguồn |
| `docs/technical-guide.md` | Schema 79 cột, từ điển đặc trưng, hợp đồng module/CLI/artifact, xử lý lỗi và tái lập |
| `docs/experiment-protocol.md` | Thuật toán, chia dữ liệu, các tầng fit, tuning, scoring, timing, quy tắc chọn |
| `docs/course-report.md` | Bản thảo báo cáo học thuật; bảng kết quả trống có trạng thái chưa chạy |

Các file kế hoạch/thiết kế hiện có là hồ sơ quyết định; không sao chép nguyên chúng làm tài liệu sản phẩm. Đây là nhiệm vụ biên soạn tài liệu, nên dùng kiểm tra nội dung và đường dẫn; không tạo bộ unit test chỉ để kiểm tra văn bản.

### Task 1: Mô tả project và nền tảng nguồn

**Files:** Create `docs/project-overview.md`.

**Interfaces:** Consumes thiết kế mục 1–5, 14 và nguồn gốc bài báo. Produces các mục `Bài toán`, `Dữ liệu`, `Phạm vi`, `Đầu vào và đầu ra`, `Đóng góp dự kiến`, `Nguồn tham khảo`; đây là mô tả chuẩn để Task 4–5 dẫn chiếu.

- [x] **Step 1:** Đọc thiết kế đã duyệt, kiểm tra trạng thái Git và xác nhận workbook vẫn là file đã khảo sát; nếu thay đổi nội dung, đọc lại metadata/schema chỉ đọc và nêu thay đổi trước khi dùng số liệu cũ.
- [x] **Step 2:** Đọc bài báo `https://pmc.ncbi.nlm.nih.gov/articles/PMC9893444/` và thử nguồn phụ lục được liên kết. Phân biệt dữ liệu người dùng cung cấp với dữ liệu đã xác thực nguồn; lưu link trực tiếp và mục/bảng hỗ trợ từng nhận định.
- [x] **Step 3:** Viết tổng quan, câu hỏi nghiên cứu và giả thuyết cần kiểm chứng. Nêu rõ bài toán phân loại nhị phân, SVM chính, so sánh chọn đặc trưng, training dạng bảng và demo FASTA. Không hứa tăng accuracy hoặc giảm overfitting.
- [x] **Step 4:** Đối chiếu tổng quan với thiết kế mục 1–5, 14. Kết quả đạt: không mở rộng sang web/deep learning, không mô tả FASTA toàn bộ tập train như đầu vào bắt buộc, không gọi project là tái lập toàn bộ bài báo.
- [x] **Step 5:** Stage riêng file này và commit `docs: describe Tin Sinh scope and data`.

### Task 2: Đặc tả kỹ thuật cho người coding

**Files:** Create `docs/technical-guide.md`.

**Interfaces:** Consumes tổng quan Task 1 và thiết kế mục 4–5, 10–11, 13–14. Produces các mục `Hợp đồng dữ liệu`, `Schema 79 đặc trưng`, `Quy tắc trích xuất và trạng thái xác minh`, `Hợp đồng module`, `Giao diện dự kiến`, `Artifact mô hình`, `Xử lý lỗi`, `Kiểm chứng và tái lập`.

- [x] **Step 1:** Đọc header và dữ liệu workbook ở chế độ chỉ đọc; liệt kê đủ 79 tên theo đúng thứ tự, vị trí cột và nhóm. Phân biệt khảo sát ô trống với kiểm tra đầy đủ dữ liệu; không nâng kết luận thành “đã sạch”.
- [x] **Step 2:** Tra phụ lục/nguồn tham khảo gốc/AAindex để xác minh ánh xạ AAC, RGR, TGR, mẫu số và bảng chỉ số. Ghi nguồn theo từng công thức/bảng; với từng điểm chưa giải quyết, ghi cụ thể thông tin thiếu và cách kiểm chứng tiếp. Nếu nguồn không truy cập được, tiếp tục hoàn thiện phần không phụ thuộc thay vì điền phỏng đoán.
- [x] **Step 3:** Viết bảng từ điển đủ 79 dòng với tên, nhóm, công thức hoặc trạng thái chưa xác minh, mẫu số, đơn vị, ánh xạ và nguồn. Có thể dùng bảng hằng số chung được dẫn chiếu; các giá trị chưa biết không được thay bằng 0. Cho ví dụ tính tay minh họa phần đã xác minh, không gọi ví dụ minh họa là vector tham chiếu của workbook.
- [x] **Step 4:** Chốt giao diện dự kiến để người coding dùng: `load_dataset(path) -> DatasetBundle`; `validate_sequence(text) -> str`; `extract_features(sequence, schema_version) -> FeatureVector`; `run_experiment(config) -> RunSummary`; `predict_sequence(text, model_bundle) -> PredictionResult`. Định nghĩa trường dữ liệu, thứ tự tên/value và lỗi của từng kiểu trong tài liệu; chưa tạo file Python.
- [x] **Step 5:** Mô tả trách nhiệm các module data/features/selection/training/evaluation/cli, thứ tự fit/predict, nội dung model bundle, schema/version/checksum, nguồn của cấu hình trong Task 3. Ghi các ví dụ CLI là **dự kiến, chưa triển khai** và không thêm lệnh cài/chạy như đã kiểm chứng.
- [x] **Step 6:** Kiểm tra Review Focus 1, 2, 4, 5 bằng đọc chéo: đủ 79 tên duy nhất và 33/36/10 nhóm; đúng vị trí HYS; nêu mâu thuẫn nguồn; không tự sửa RGR/TGR; có tiêu chí chuỗi–vector tham chiếu; có lỗi ký tự AA/chuỗi ngắn/schema không tương thích; score không phải xác suất. Chỉ gọi từ điển hoàn chỉnh khi công thức đã được xác minh; nếu chưa, ghi rõ bản đặc tả còn phụ thuộc nguồn.
- [x] **Step 7:** Stage riêng file này và commit `docs: specify Tin Sinh data and prediction contracts`.

### Task 3: Quy trình thực nghiệm có thể triển khai

**Files:** Create `docs/experiment-protocol.md`.

**Interfaces:** Consumes schema/hợp đồng Task 2 và thiết kế mục 6–9, 13. Produces protocol chuẩn cho Task 4 dẫn chiếu: bảng phương pháp, configuration, split manifest, vòng lặp fit, chỉ số và mẫu bảng đầu ra.

- [x] **Step 1:** Viết bảng baseline + năm phương pháp chính, cơ chế, estimator phụ, k, scorer MCC và vai trò mô hình cuối; đưa mở rộng vào mục riêng. Giải thích chọn đặc trưng khác biến đổi PCA và SFFS khác SFS.
- [x] **Step 2:** Viết pseudocode tách test, outer CV, inner tuning và CV nội bộ wrapper. Chỉ rõ fit scaler/selector tại từng phần train; grouping đi qua mọi tầng, ID được lưu và dùng chung mọi phương pháp. Nêu hạn chế tương đồng chuỗi khi chỉ có bảng.
- [x] **Step 3:** Sao chép chính xác các giá trị cấu hình ở Global Constraints; làm rõ refit selector và SVM trên toàn development theo cấu hình chọn trước khi chấm test. Nếu baseline thắng thì chỉ cần một model test, không tạo bản so sánh trùng.
- [x] **Step 4:** Định nghĩa metric bằng TP/TN/FP/FN, quy tắc trường hợp mẫu số bằng 0 và AUC thiếu một lớp (ghi không xác định và lý do, không giả tạo giá trị). Định nghĩa số fold hợp lệ, trung bình/độ lệch chuẩn, rule 0.01 MCC, số chiều và thời gian. Có bảng kết quả trống, trạng thái timeout/failed/complete.
- [x] **Step 5:** Đặc tả timing không cộng trùng các khoảng bao hàm, cold/warm prediction và chi phí extractor; budget 2 giờ, checkpoint và quy tắc không xếp hạng run thiếu fold. Lưu version, seed, checksum, hardware và manifest; không ghi kết quả đo khi chưa chạy.
- [x] **Step 6:** Kiểm tra Review Focus 3 bằng lần theo một outer fold và một wrapper fold: không bước nào thấy dữ liệu validation/test khi fit; cấu hình không phụ thuộc test; nhóm không giao nhau. Đọc chéo với thiết kế mục 6–9 và Task 2 để xác nhận mọi giá trị khớp.
- [x] **Step 7:** Stage riêng file này và commit `docs: define feature selection experiment protocol`.

### Task 4: Bản thảo báo cáo môn học

**Files:** Create `docs/course-report.md`.

**Interfaces:** Consumes ba tài liệu Task 1–3. Produces bản thảo có các phần `Tóm tắt`, `Đặt vấn đề`, `Cơ sở lý thuyết`, `Dữ liệu và phương pháp`, `Thiết kế thực nghiệm`, `Kết quả`, `Thảo luận`, `Kết luận và hướng phát triển`, `Tài liệu tham khảo`.

- [x] **Step 1:** Viết các phần lý do chọn đề tài, mục tiêu, nền tảng SVM/chọn đặc trưng và phương pháp bằng văn phong báo cáo. Dùng trích dẫn nguồn chính thức cho nhận định khoa học; không suy diễn vai trò sinh học từ ranking của mô hình.
- [x] **Step 2:** Tạo bảng kết quả cho đúng sáu phương pháp, cột MCC/chỉ số phụ/số chiều/thời gian/trạng thái; toàn bộ kết quả project ghi **chưa chạy**. Không dùng số 0 làm kết quả thiếu. Nếu nhắc kết quả bài báo, tách bảng riêng ghi rõ nguồn và không so sánh trực tiếp như cùng protocol.
- [x] **Step 3:** Viết khung thảo luận để điền sau: chất lượng–số chiều–thời gian, độ ổn định, baseline có thể thắng, giới hạn homology và extractor. Kết luận hiện tại chỉ nêu thiết kế đã xây dựng, chưa khẳng định phương pháp tốt nhất.
- [x] **Step 4:** Kiểm tra Review Focus 4–5: mọi con số hiệu năng đều có nguồn hoặc trạng thái chưa chạy; không tuyên bố demo hoạt động; phần FASTA giữ đúng điều kiện xác minh. Đọc chéo metric và thuật toán với Task 3.
- [x] **Step 5:** Stage riêng file này và commit `docs: draft Tin Sinh course report`.

### Task 5: README, liên kết và kiểm tra bộ tài liệu

**Files:** Create `README.md`; sửa bốn tài liệu trên nếu phát hiện sai lệch.

**Interfaces:** Consumes tất cả tài liệu Task 1–4. Produces điểm vào của repository và bộ tài liệu nhất quán, không có link nội bộ hỏng.

- [x] **Step 1:** Viết README ngắn: project giải quyết gì, dữ liệu gì đang có, phần nào mới là đặc tả, mục lục tài liệu theo người đọc, các phụ thuộc công thức và điều kiện bắt đầu coding. Dùng link tương đối trong repository.
- [x] **Step 2:** Kiểm tra tất cả link file nội bộ bằng cách phân giải từ thư mục chứa tài liệu; mọi đích phải tồn tại. Link nguồn ngoài phải là trang thực hỗ trợ nhận định, không phải trang kết quả tìm kiếm.
- [x] **Step 3:** Đọc chéo 5 tài liệu theo Review Focus. Dùng `rg -n '79|954|477|MCC|SFFS|chưa|dự kiến' README.md docs/project-overview.md docs/technical-guide.md docs/experiment-protocol.md docs/course-report.md` để rà vị trí thông số/trạng thái; xác nhận sự nhất quán bằng nội dung, không xem số lần khớp là bằng chứng đúng.
- [x] **Step 4:** Chạy `git diff --check` và kiểm tra UTF-8 không có ký tự thay thế. Đọc lại các bảng Markdown, tên cột và công thức; không tạo test hoặc cài renderer cho nhiệm vụ tài liệu này.
- [x] **Step 5:** Stage riêng các file tài liệu đã sửa; chạy `git diff --cached --check` và `git diff --cached --stat` để bảo đảm không có workbook/thay đổi người dùng. Commit `docs: connect and verify Tin Sinh documentation`.
- [x] **Step 6:** Báo cáo các tài liệu đã tạo và phần công thức chưa xác minh nếu còn. Ghi rõ chưa viết code/chạy thí nghiệm. Nếu nguồn còn thiếu, mô tả đúng phần tài liệu đã hoàn thiện và phần chưa thể nghiệm thu, không gọi toàn bộ đặc tả extractor là hoàn chỉnh.

## Self-Review

- Thiết kế mục 1–4 và 14 được bao phủ bởi Task 1; mục 5, 10–11 bởi Task 2; mục 6–9 bởi Task 3; mục 12–13 bởi Task 4–5.
- Các hợp đồng tài liệu có chủ sở hữu rõ: schema ở technical-guide, protocol ở experiment-protocol; report/README dẫn chiếu thay vì tạo cấu hình cạnh tranh.
- Cả năm Review Focus đều có bước kiểm tra cụ thể trong task sở hữu; không có yêu cầu unit test cho thay đổi Markdown.
- Phạm vi là hoàn thiện tài liệu. Chưa lập kế hoạch triển khai code/thí nghiệm và không cài đặt phụ thuộc dưới danh nghĩa viết tài liệu.
- Phụ thuộc nguồn không bị giấu: hoàn thiện từ điển công thức và xác minh demo vẫn phụ thuộc tài liệu/cặp tham chiếu; có cách bàn giao phần đã xác minh khi nguồn chưa đủ.

## Execution Handoff

Khuyến nghị thực hiện **Native**: agent chính tự biên soạn lần lượt trong chat này, vì các tài liệu dùng chung thuật ngữ/schema và không có code mô hình cần triển khai song song. Sau đó thực hiện rà soát cuối theo skill thực thi tương ứng. Phương án **Subagent-driven** tách người thực hiện và reviewer cho từng task, đổi lại cần nhiều lượt agent/context hơn.

Người dùng đã chọn Subagent-driven. Cả năm task đã được agent riêng thực hiện và agent riêng kiểm tra; minor về kiểu dữ liệu đã được xử lý ở Task 5. Bộ tài liệu được tạo, phần công thức extractor chưa xác minh vẫn được ghi rõ; chưa có code mô hình hay thực nghiệm. Lượt review toàn nhánh được thực hiện trước bàn giao.
