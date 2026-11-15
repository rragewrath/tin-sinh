# Quy trình thực nghiệm chọn đặc trưng Tin Sinh

Ngày 03/11/2026. Đây là protocol dự kiến đã cụ thể hóa thiết kế, **chưa triển khai hoặc chạy mô hình; chưa có kết quả đo**. [Hướng dẫn kỹ thuật](technical-guide.md) là hợp đồng schema/module; [thiết kế](superpowers/specs/2026-11-03-tin-sinh-design.md), mục 6–9 và 13, là cơ sở quyết định. Các lựa chọn vận hành dưới đây phải được đóng băng trong config trước thực nghiệm chính.

## 1. Dữ liệu và điều kiện bắt đầu

Đọc `dataset.xlsx`, sheet `S1-TableS1`, header dòng 3, dữ liệu dòng 4–957: tên B, 79 feature C–CC. Có 954 tên, 477 tiền tố `a`, 477 `na`; kiểm tra `na` trước `a`, map `na -> 0`, `a -> 1`. Tên và số thứ tự chỉ là metadata. Giữ thứ tự schema nguồn, kể cả HYS xen giữa các nhóm: 33 thành phần, 36 TGR, 10 lý–hóa. Không sửa workbook hoặc đưa thay đổi dữ liệu sẵn có vào commit tài liệu.

Chỉ bắt đầu fit khi loader đã audit thành công: số hữu hạn float64, đúng đủ thứ tự 79 cột, ID duy nhất và nhãn hợp lệ. Loader raise `AuditError` ngay khi vi phạm, không trả bảng một phần; không có cờ `status` để bỏ qua. Khảo sát ô trống không thay thế kiểm tra này. Vector trùng chính xác trên đủ 79 số sau parse (chuẩn hóa -0 thành 0, không làm tròn) có cùng group ID ổn định. Xung đột nhãn trong nhóm phải dừng, báo riêng; không tự xóa, gán lại nhãn hay impute. Không lọc cột hằng toàn dataset trước CV; selector phải xử lý cột hằng trong phạm vi train và lưu cảnh báo/quy tắc đã khóa.

Khi chỉ có bảng, group vector trùng không kiểm soát protein tương đồng chuỗi, họ protein hoặc trùng chuỗi có biểu diễn khác. Không tuyên bố test độc lập theo họ protein. Nếu có nhóm tương đồng đáng tin cậy trước chạy chính, hợp nhất mọi quan hệ bắt buộc cùng nhóm, phiên bản hóa group rule và tạo lại toàn manifest trước fit; không đổi nhóm sau xem test.

## 2. Bảng phương pháp và cấu hình

Mọi bộ phân loại cuối là `StandardScaler + SVC(kernel='rbf')` trên cột được chọn; baseline không có selector. Estimator phụ chỉ phục vụ lựa chọn. Cơ chế filter/RFE tham khảo [scikit-learn feature selection](https://scikit-learn.org/stable/modules/feature_selection.html); forward/floating tham khảo [mlxtend SFS/SFFS](https://rasbt.github.io/mlxtend/user_guide/feature_selection/SequentialFeatureSelector/). Bảng sau là cấu hình riêng của project.

| Phương pháp chính | Cơ chế / estimator phụ | k ứng viên | Scorer lựa chọn | Mô hình cuối |
| --- | --- | --- | --- | --- |
| Baseline | Giữ toàn bộ cột | 79 cố định | MCC trong inner tuning SVM | SVM RBF |
| ANOVA | F-score từng cột với nhãn train, top-k | 5,10,20,30,40,60 | MCC inner cho cấu hình k/SVM; F-score chỉ xếp cột | SVM RBF |
| MI | Mutual information từng cột, top-k; seed 42 | 5,10,20,30,40,60 | MCC inner cho k/SVM; MI chỉ xếp cột | SVM RBF |
| SFS | Thêm tiến; scorer tập con là scaler + SVM RBF C=1, gamma='scale' | 5,10,20,30,40,60 | MCC trung bình 3 wrapper folds | SVM RBF |
| SFFS | Thêm tiến, cho phép bước loại lại có điều kiện; cùng estimator phụ SFS | 5,10,20,30,40,60 | MCC trung bình 3 wrapper folds | SVM RBF |
| RFE | Loại dần theo trọng số LinearSVC C=1; bước loại 1; scaler trong estimator phụ | 5,10,20,30,40,60 | MCC inner cho k/SVM; trọng số chỉ xếp cột | SVM RBF |

SFS không loại lại cột đã thêm; SFFS có bước quay lui nên đường đi có thể khác. Lưu đường đi, tập con tốt nhất tại từng k và tie theo thứ tự schema. Không gọi SFFS là tên khác của SFS hoặc hứa tối ưu toàn cục. PCA tạo các chiều biến đổi, không giữ tập con cột gốc; nếu thêm phải báo riêng ngoài bảng chọn đặc trưng chính. SBS, SBFS và Random Forest selection là mở rộng, chỉ thêm trước mở test, cùng manifest/đánh giá và không thuộc nghiệm thu chính.

| Trường config resolved | Giá trị chuẩn / quy tắc |
| --- | --- |
| seed | 42; ghi mọi random_state và seed dẫn xuất nếu có |
| split | development/test khoảng 80/20; group không tách |
| folds | 5 outer; 3 inner; SFS/SFFS có 3 wrapper folds riêng |
| final_grid | C={0.1,1,10}; gamma={'scale',0.01}; kernel='rbf' |
| k_grid | {5,10,20,30,40,60}; baseline=79 |
| wrapper_estimator | StandardScaler + SVC RBF, C=1, gamma='scale'; không tune estimator này |
| rfe_estimator | scaler + LinearSVC C=1; step=1 |
| scorer / gần tương đương | MCC / 0.01 |
| budget | 2 giờ/phương pháp/outer fold, gồm inner tuning và outer refit |
| scheduling | phương pháp chạy tuần tự khi đo thời gian; khởi điểm workers=1, không song song nhiều tầng |

Có 6 cấu hình SVM cho baseline; 36 cặp k/C/gamma cho mỗi phương pháp chọn cột. SFS/SFFS có thể đi qua k trung gian nhưng chỉ k_grid được tune cuối. Đây là tìm kiếm giới hạn với estimator phụ cố định, không tối ưu đồng thời toàn không gian tập con/SVM. Config phải ghi rõ các tham số ngoài grid, tolerance, max_iter, MI settings, cache, phiên bản và xử lý hội tụ trước chạy; không dựa ngầm vào default thay đổi theo thư viện. Cảnh báo hội tụ không bị giấu: nếu không đáp ứng tiêu chí đã khóa thì cấu hình failed, không thay tham số giữa run.

## 3. Manifest và các tầng fit

Dùng splitter có phân tầng lớp và giữ nhóm. Để tạo holdout có tính xác định, dự kiến tạo 5 phần bằng StratifiedGroupKFold shuffle với seed 42 trên audit hợp lệ; phần chỉ số 0 là test, bốn phần kia là development. Tỷ lệ theo mẫu chỉ xấp xỉ 20% do nhóm; lưu số mẫu/nhóm/lớp thực tế. Không thử nhiều split rồi chọn theo điểm mô hình. Trên development tạo 5 outer folds; trong mỗi outer train tạo 3 inner folds; trong mỗi inner train và mỗi lần selector refit tạo 3 wrapper folds. Tham khảo nguyên tắc [group CV](https://scikit-learn.org/stable/modules/cross_validation.html); không dùng StratifiedKFold không nhóm thay thế.

Manifest chứa run/schema/data/config/group-rule checksum, seed, sample ID, source row, group ID và train/validation/test ID cho mọi tầng, kèm parent scope. Lưu chỉ số global và ánh xạ sang chỉ số local của từng parent; assertion không giao nhóm, không giao mẫu, đúng phủ tập và cả hai lớp ở mỗi train/validation. Mọi phương pháp dùng cùng manifest, bao gồm cùng wrapper splits cho cùng parent scope. Không đủ nhóm/lớp cho số folds chuẩn thì `SPLIT_INFEASIBLE` và dừng, không giảm folds ngầm.

Pseudocode là đặc tả, không phải chương trình đã chạy:

```text
bundle = load_and_audit(dataset); freeze dataset/schema/group checksums
D, T = frozen_group_holdout(bundle, seed=42)   # T được niêm phong
outer = frozen_group_folds(D, 5)
for method in [baseline, ANOVA, MI, SFS, SFFS, RFE]:
  for Otrain, Oval in outer:
    start budget(method, outer_fold)
    inner = frozen_group_folds(Otrain, 3)
    for candidate in grid(method):
      for Itrain, Ival in inner:
        selector = NEW selector(method, candidate.k)
        if SFS or SFFS:
          W = frozen_group_folds(Itrain, 3)
          # W indices LOCAL to Itrain; groups inherited by ID, never recomputed on subset
          for subset evaluated on selection path:
            for Wtrain, Wval in W:
              fit NEW scaler + fixed RBF SVM on Itrain[Wtrain, subset] only
              score MCC on Itrain[Wval, subset]; never fit Wval
          select subset from wrapper CV, with frozen schema tie rule
        else:
          fit filter/RFE only on Itrain (baseline: identity)
        fit NEW final scaler + candidate RBF SVM on Itrain[selected] only
        score Ival once; no fit on Ival
      aggregate complete inner scores, record candidate/status
    choose candidate using inner rule; discard fitted inner objects
    refit NEW selector on Otrain (SFS/SFFS: fresh 3 grouped wrapper folds on Otrain)
    fit NEW final scaler + chosen SVM on Otrain[selected]
    evaluate Oval once; save predictions, names, params, times, status
choose method using complete 5-fold outer development results; lock method
```

Selector phải nhận X chưa scale chung. Đặc biệt không đặt một scaler fit toàn Itrain ở trước SFS/SFFS rồi chia wrapper: Wval sẽ làm lộ thống kê. Scaler phụ được fit mới trong từng Wtrain; scaler cuối riêng được fit trên Itrain sau khi có tập con. Với ANOVA/MI fit trên Itrain thô, scaler cuối fit trên cột đã chọn. Với RFE, mỗi bước fit scaler + LinearSVC trên phần train được phép thấy, lấy hệ số đúng từ estimator trong pipeline, ánh xạ về cột còn lại; loại 1 và fit lại. Không lấy hệ số của pipeline sai vị trí hoặc tái sử dụng scaler xuyên scope.

Adapter wrapper phải chuyển groups đúng qua API hoặc cấp danh sách cặp chỉ số local đã đóng băng cho `cv`; phải kiểm tra tương thích phiên bản trước chạy. Chỉ đưa `groups` vào grid search ngoài không tự chứng minh wrapper nhận nhóm. Không dùng `cv=3` nguyên số nếu nó dẫn đến chia không nhóm. Không lẫn feature_groups (nhóm cột) với groups của mẫu. Cached selector chỉ tái dùng trong đúng train IDs + data/config/seed/checksum + wrapper manifest + k/đường đi tương đương; không cache xuyên fold. Cache SFS/SFFS cùng parent qua các C/gamma cuối được phép, phải ghi hit/miss và timing.

Cơ sở tránh leakage là [fit preprocessing trên train](https://scikit-learn.org/stable/common_pitfalls.html); cơ sở tách tuning khỏi đánh giá là [nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html). Các vòng lặp, group audit và quy tắc vận hành nêu ở đây là thiết kế project.

## 4. Khóa lựa chọn và test cuối

Với một tập ứng viên có đủ folds/metric chính hợp lệ: lấy MCC trung bình cao nhất M; tập gần tương đương là mọi ứng viên có MCC >= M−0.01. Trong tập đó ưu tiên ít đặc trưng hơn, rồi ít tổng thời gian fit hơn; nếu vẫn bằng, dùng thứ tự phương pháp ở bảng và thứ tự grid đã lưu. Với inner search, số chiều là k; với so sánh phương pháp outer dùng trung bình k của 5 folds (báo thêm min/max). Tổng thời gian fit là các khoảng fit không giao nhau, gồm selection/tuning/refit thực sự đã thực hiện trên cùng máy/chính sách cache. Đây là quy tắc thực dụng, không phải kiểm định thống kê.

Sau khi chọn phương pháp trên development, chạy tuning 3-fold grouped trên **toàn development**, với cùng grid/scorer/tie rule, để chốt k/C/gamma cuối cho phương pháp thắng và baseline. Trong mỗi fold tuning này selector chỉ fit train của fold; SFS/SFFS vẫn có 3 wrapper folds nhóm riêng. Không chọn tùy ý một cấu hình outer fold làm cấu hình cuối. Lưu manifest final tuning, khóa method/config/checksum và budget refit trước mở test. Budget cho giai đoạn final tuning+refit dự kiến cũng 2 giờ/phương pháp, ghi scope riêng, không trộn với outer; timeout thì test tiếp tục niêm phong.

Tiếp theo refit selector từ đầu trên **toàn development** với k đã chốt (wrapper refit dùng 3 folds nội bộ grouped trên development), fit scaler cuối và SVM cuối trên development với tập con mới. Tập con cuối có thể khác outer folds; lưu rõ, không lấy giao/hợp tùy ý. Baseline refit scaler/SVM trên đủ 79 cột development. Kiểm tra save/load artifact và schema trước chấm test. Chỉ baseline và phương pháp thắng đã khóa được đánh giá test một lần; nếu baseline thắng, chỉ một model và một kết quả test, không tạo bản so sánh trùng. Không đổi ngưỡng, chọn lại phương pháp, chỉnh extractor hoặc tune tiếp từ kết quả test. Kết quả thấp vẫn được báo cáo.

Run thiếu một phương pháp chính hoặc thiếu folds có trạng thái partial, không có winner chính thức hay bước test; phải báo giới hạn hoặc sửa protocol phiên bản mới trước test rồi chạy lại phần ảnh hưởng. Kết quả outer của phương pháp được chọn dùng cho lựa chọn development, không là ước lượng hoàn toàn không thiên lệch sau chọn giữa nhiều phương pháp; test đã khóa là đánh giá cuối.

## 5. Metric và bảng đầu ra

Dương là dị nguyên 1. TP/TN là số dự đoán đúng dương/âm; FP dự đoán 1 khi thật 0, FN dự đoán 0 khi thật 1. N=TP+TN+FP+FN. Đánh giá theo từng mẫu, vẫn báo số nhóm và phụ thuộc trong nhóm. Công thức chuẩn tham khảo [scikit-learn metrics](https://scikit-learn.org/stable/modules/model_evaluation.html); xử lý không xác định dưới đây là quy tắc báo cáo của project, có thể khác giá trị mặc định thư viện.

| Metric | Định nghĩa |
| --- | --- |
| Accuracy | (TP+TN)/N |
| Precision | TP/(TP+FP) |
| Recall / sensitivity | TP/(TP+FN) |
| Specificity | TN/(TN+FP) |
| Balanced accuracy | (recall+specificity)/2 |
| F1 | 2TP/(2TP+FP+FN) |
| MCC (chính) | (TP×TN−FP×FN)/sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)) |
| ROC-AUC | Diện tích ROC từ decision score hướng lớp 1, tương đương xác suất cặp score dương > âm cộng 0.5 khi hòa |

Mọi phép chia mẫu số 0 ghi `null`/“không xác định” kèm lý do, không giả tạo 0 hay 1. Balanced accuracy null nếu một thành phần null. ROC-AUC null khi y_true chỉ có một lớp; thiếu score/hữu hạn cũng ghi lỗi, không bịa đường ROC. AUC dùng decision_function với classes_=[0,1], không bật probability chỉ để tính AUC và không gọi score là xác suất. MCC không xác định khiến ứng viên/fold không hợp lệ cho xếp hạng, dù thư viện có thể trả 0; giữ nguyên confusion counts để đọc được nguyên nhân. Nếu không có ứng viên hợp lệ thì dừng phương pháp, không mở test.

Với từng metric lưu `n_valid/n_expected`, mean trên các fold hợp lệ và SD mẫu (ddof=1); n_valid=0 thì mean/SD null, n_valid=1 thì SD null. Chỉ MCC đủ 5/5 và mọi fold complete mới được xếp hạng; mean từ ít fold chỉ là mô tả có nhãn thiếu. Không gộp dự đoán rồi gọi metric gộp là mean folds. Báo paired delta MCC so baseline trên cùng fold, tỷ lệ giảm chiều `1−k/79`, speedup baseline_time/method_time khi mẫu số dương, và chỉ số độ ổn định: tần suất chọn từng cột, tỷ lệ thuộc ba nhóm, Jaccard |A∩B|/|A∪B| từng cặp outer subsets. Không coi năm folds là năm thí nghiệm độc lập để suy ý nghĩa thống kê hoặc nhân quả sinh học.

Các bảng sau ghi kết quả thật khi đã chạy; “—” là chưa có số đo, không là 0. Dòng baseline dưới đây là run `baseline-dev-20261115-155851`, seed 42, manifest checksum `9b6d0397…ccd2dc`, **chỉ 5 outer fold của development**; tập test chưa mở.

| Method | Outer fold | Status | k / selected_names | C / gamma | TP TN FP FN | MCC | BA / Acc / Prec / Rec / Spec / F1 / AUC | Timing / log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| — | — | chưa chạy | — | — | — | — | — | — |

| Method | Complete folds | MCC mean ± SD (n_valid) | Các metric phụ mean ± SD (n_valid riêng) | k mean [min,max] / giảm chiều | Fit tổng / wall tổng | Selection / tuning / refit | Status / đủ điều kiện |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 5/5 | 0.805 ± 0.044 (5) | BA 0.900, Acc 0.900, Prec 0.895, Rec 0.911, Spec 0.890, F1 0.901, AUC 0.968 (đều 5/5) | 79 [79,79] / 0% | 2,59 s / 2,59 s | 0 / 2,43 s / 0,14 s | complete — chỉ development; test niêm phong |
| ANOVA | — | — | — | — | — | — | chưa chạy |
| MI | — | — | — | — | — | — | chưa chạy |
| SFS | — | — | — | — | — | — | chưa chạy |
| SFFS | — | — | — | — | — | — | chưa chạy |
| RFE | — | — | — | — | — | — | chưa chạy |

| Test model khóa | Config/artifact checksum | k | Metric / confusion counts | Vector cold/warm latency | Chuỗi end-to-end / extractor | Status |
| --- | --- | --- | --- | --- | --- | --- |
| — | — | — | — | — | — | chưa chạy |

Fold status: `complete` khi hết công việc và output hợp lệ; `timeout` khi hết budget; `failed` khi fit/runtime lỗi. `chưa chạy` chỉ là nhãn bảng mẫu, không phải enum runtime. Theo RunSummary ở technical-guide, run là `complete|partial|failed`: timeout/thiếu fold -> partial, lỗi runtime -> failed với log; không chuyển timeout thành complete vì đã có một k dùng được.

## 6. Timing, budget và tái lập

Dùng đồng hồ monotonic wall-clock. `outer_total_wall` từ bắt đầu tuning đến xong refit/evaluate/ghi output; báo riêng I/O/evaluation. `tuning_wall` bao hàm selector fit, wrapper CV và final SVM fit của inner candidates; `outer_refit_wall` bao hàm selector refit và SVM cuối. `selection_wall` là tổng span selector bên trong các scope này, wrapper scoring nằm trong selection. `final_svm_fit_wall` ghi riêng theo inner/outer/final scope. Không cộng tuning+selection, hoặc refit+selection, thành tổng: chúng bao hàm nhau. Dùng event log parent_id/start/end để tính `fit_total` bằng hợp các span fit cấp ngoài không chồng nhau, loại I/O/scoring ngoài fit; wall tổng giữ overhead. Cache hit không nhận thời gian fit giả định. Báo chính sách cache cùng mọi so sánh thời gian; không diễn giải tốc độ thuật toán độc lập với cache/máy.

Budget 2 giờ/phương pháp/outer fold bắt đầu trước inner tuning, bao gồm wrapper/inner fits và outer refit; hết giờ hủy công việc có kiểm soát, ghi thời điểm và phần đang dở. Checkpoint sau mỗi ứng viên/fold/bước selector hoàn tất: config/data/manifest checksum, completed task IDs, selected path, seeds, timings, warnings và lỗi. Resume chỉ khi checksum và môi trường tương thích, cộng dồn thời gian đã dùng; không khởi động lại đồng hồ để vượt budget. Không nhận tập con đang tìm dở là complete. Chạy thử chi phí chỉ trên development trước chính thức; nếu cần đổi budget phải khóa phiên bản mới và chạy lại phần ảnh hưởng, không chọn ngân sách theo test.

Đo prediction riêng trên cùng input/batch, máy và workers: cold là tiến trình mới, gồm load model + transform + predict (ghi riêng load); warm là model đã load, 5 lượt warm-up loại khỏi số đo rồi 100 lượt đo cùng batch, báo median/p95 và batch size, thời gian/mẫu. Lưu số lượt thật, input IDs/checksum và thread limits; không trộn cold/warm hoặc batch/single. Độ trễ vector chỉ từ đủ 79 giá trị đến score/label. Độ trễ chuỗi end-to-end gồm validate + extractor đủ 79 + pipeline (ghi rõ có load hay không). Báo riêng extractor; chưa xác minh extractor thì ghi “chưa đo/chưa nghiệm thu”, không thay công thức tạm. Giảm cột cho SVM không đồng nghĩa giảm extractor nếu vẫn phải tính 79 cột.

Mỗi run có ID riêng, không ghi đè: audit đầy đủ, workbook SHA-256/schema checksum, config resolved bất biến và checksum, mọi manifest, code commit, Python/thư viện/version OS, CPU/RAM/worker/thread, seeds, ngày giờ, warnings, log/checkpoint, predictions và decision scores theo sample ID, metrics/null reasons, selected indices/names có thứ tự và paths, timing events. Model bundle baseline/thắng tuân hợp đồng kỹ thuật; nếu extractor chưa xác minh, `sequence_prediction_enabled=false`, không điền constants checksum giả. Không load artifact không tin cậy.

## 7. Kiểm tra quy trình trước khi triển khai

Lần theo outer fold 1: Otrain không chứa Oval hoặc test; inner fold 1 chia riêng trong Otrain. Filter/RFE và scaler cuối chỉ fit Itrain. Với wrapper fold 1 bên trong Itrain, Wtrain/Wval không giao nhóm; scaler phụ chỉ fit Wtrain, score Wval chỉ dùng cho chọn tập con. Sau chọn tập con, fit scaler/SVM cuối trên Itrain, chấm Ival; không mang fitted object sang inner khác. Sau tuning, refit selector trên Otrain với wrapper splits mới trong Otrain rồi chấm Oval; không fit hoặc chọn cấu hình từ Oval. Bước cuối chỉ dùng development để chọn phương pháp/config/refit trước mở test.

Kiểm tra khi coding phải chứng minh ID/nhóm đi qua đủ bốn phạm vi holdout/outer/inner/wrapper và final tuning/refit, scaler không học validation; fail ngay khi sai index local hoặc mất groups. Đối chiếu technical-guide và thiết kế: seed 42, tỷ lệ xấp xỉ 80/20, 5/3/3 folds, đủ sáu phương pháp, grid và estimator phụ cố định, MCC/0.01, budget 2 giờ, baseline có thể thắng. Đây là tiêu chí kiểm chứng tương lai, chưa chạy kiểm thử Python hoặc thí nghiệm trong nhiệm vụ tài liệu.

## Nguồn kỹ thuật

Các nguồn primary đã mở ngày 03/11/2026: tài liệu chính thức scikit-learn về [feature selection](https://scikit-learn.org/stable/modules/feature_selection.html), [CV có nhóm](https://scikit-learn.org/stable/modules/cross_validation.html), [metrics](https://scikit-learn.org/stable/modules/model_evaluation.html), [leakage](https://scikit-learn.org/stable/common_pitfalls.html), [nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html), và tài liệu tác giả [mlxtend SFS/SFFS](https://rasbt.github.io/mlxtend/user_guide/feature_selection/SequentialFeatureSelector/). Các trang stable không là dependency lock; phải chốt version và kiểm tra API groups/selector khi triển khai. Chúng giải thích cơ chế, không cung cấp kết quả hay xác nhận thực nghiệm project.
