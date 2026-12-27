# Các nhóm đặc trưng và cách trích xuất từ FASTA

Tài liệu này ghi lại 79 đặc trưng trình tự trong bài Nedyalkova và cộng sự (2023), cách trích xuất được mô tả cho từng nhóm, cùng các điểm cần xác minh trước khi xem bộ trích xuất là tái hiện đầy đủ phương pháp.

Nguồn chính: [Sequence-Based Prediction of Plant Allergenic Proteins: Machine Learning Classification Approach](https://pmc.ncbi.nlm.nih.gov/articles/PMC9893444/). Bài báo cho biết các chỉ số lý hóa lấy từ AAindex phiên bản 9.2 và dẫn tới [tệp bổ sung](https://pmc.ncbi.nlm.nih.gov/articles/instance/9893444/bin/ao2c02842_si_001.xlsx) chứa bảng thuộc tính và mô tả chi tiết các đặc trưng.

## Thuật ngữ

| Thuật ngữ | Giải nghĩa ngắn |
|---|---|
| Residue | Một amino acid nằm trong chuỗi protein. `L` là tổng số residue trong chuỗi. |
| Epitope (biểu vị) | Vùng nhỏ của protein được hệ miễn dịch nhận biết. Epitope tuyến tính gồm các amino acid liên tiếp; epitope cấu dạng được tạo bởi các amino acid có thể cách xa nhau trong chuỗi nhưng gần nhau khi protein gấp cuộn. Kháng thể như IgE nhận biết epitope của kháng nguyên. |
| IgE | Immunoglobulin E, một lớp kháng thể tham gia vào một số phản ứng dị ứng. Khi tái phơi nhiễm, dị nguyên gắn chéo IgE đặc hiệu trên tế bào hiệu ứng có thể khởi phát phản ứng. |
| Mẫn cảm (sensitization) | Giai đoạn cơ thể tạo đáp ứng miễn dịch, chẳng hạn có IgE đặc hiệu với một protein. Có IgE/mẫn cảm không tự động đồng nghĩa người đó có triệu chứng dị ứng lâm sàng. |
| Khởi phát phản ứng (elicitation) | Phản ứng dị ứng xảy ra khi người đã mẫn cảm tiếp xúc lại với dị nguyên và có triệu chứng phù hợp. |
| Phản ứng chéo (cross-reactivity) | IgE tạo ra với một protein nhận biết epitope tương tự trên protein khác. Gắn kết trong xét nghiệm không phải lúc nào cũng đồng nghĩa phản ứng chéo có ý nghĩa lâm sàng. |
| Feature / descriptor | Một con số được tính từ chuỗi protein để đưa thông tin về thành phần hoặc tính chất của chuỗi vào mô hình. Đây là cách biểu diễn dữ liệu, không phải phép đo trực tiếp mức dị ứng. |
| AAindex | Cơ sở dữ liệu các thang điểm số mô tả tính chất hóa lý của từng amino acid. |
| PAM matrix | Ma trận thay thế amino acid dựa trên các đột biến được chấp nhận trong tiến hóa; bài báo dùng thông tin này để tạo bảng chữ cái rút gọn cho TGR. |
| Z-score / StandardScaler | Cách chuẩn hóa feature theo trung bình và độ lệch chuẩn của tập dữ liệu. Đây là bước tiền xử lý mô hình, khác với chia tần suất cho chiều dài `L` khi trích xuất. |

## Danh mục 79 đặc trưng

| Nhóm | Số lượng | Tên cột | Ý nghĩa và cách trích xuất |
|---|---:|---|---|
| Thành phần amino acid | 20 | `AAC1`–`AAC20` | Tần suất của từng amino acid trong chuỗi. Bản cài đặt hiện dùng thứ tự `A,R,N,D,C,Q,E,G,H,I,L,K,M,F,P,S,T,W,Y,V`. |
| Nhóm điện tử | 6 | `ELC1`–`ELC6` | Tần suất amino acid thuộc sáu nhóm tính chất điện tử được liệt kê bên dưới. |
| Nhóm kỵ nước | 2 | `HYD1`–`HYD2` | Tần suất amino acid kỵ nước và ưa nước. |
| Tổng độ kỵ nước | 1 | `HYS` | Tổng chỉ số kỵ nước Eisenberg đã chuẩn hóa trên các amino acid của chuỗi. |
| Nhóm R | 5 | `RGR1`–`RGR5` | Tần suất amino acid thuộc năm nhóm gốc bên. Bản in bài báo ghi lặp `V` ở cả `RGR1` và `RGR4` (thiếu `Y`), nhưng đối chiếu trực tiếp với `paper_dataset.xlsx` xác nhận bản dữ liệu gốc dùng `RGR4 = {C, N, Q, S, T}` (không gồm `V`); `src/feature_extractor.py` tuân theo đúng công thức khớp `paper_dataset.xlsx`. |
| Tần suất cặp trao đổi 2 nhóm | 36 | `TGR1`–`TGR36` | Tần suất của mọi cặp ký hiệu có thứ tự ở hai vị trí liền nhau sau khi đổi amino acid thành một trong sáu ký hiệu rút gọn. `TGR5` là ε→α theo phần kết quả bài báo. |
| Diện tích bề mặt tiếp cận được | 2 | `ASA1`, `ASA2` | Tổng chỉ số diện tích bề mặt tiếp cận được tách theo dấu độ kỵ nước Table S1 (`HYD > 0` gồm cả `G`: `ASA1 = {A,C,F,G,I,L,M,P,V,W,Y}`; `HYD < 0`: `ASA2 = {D,E,H,K,N,Q,R,S,T}`). |
| Thể tích van der Waals chuẩn hóa | 1 | `VAN` | Tổng giá trị thể tích van der Waals chuẩn hóa theo từng amino acid. |
| Bán kính quán tính | 1 | `GYR` | Tổng giá trị chỉ số bán kính quán tính theo từng amino acid. |
| Chất cho liên kết hydro | 1 | `HDN` | Đặc trưng số chất cho liên kết hydro trên chuỗi, tính theo giá trị amino acid trong nguồn. |
| Hệ số phân bố | 1 | `PRT` | Tổng chỉ số hệ số phân bố theo từng amino acid. |
| Độ linh động | 1 | `FLX` | Tổng chỉ số độ linh động trung bình theo từng amino acid. |
| Điện tích thuần | 1 | `CHR` | Tổng chỉ số điện tích thuần theo từng amino acid. |
| Số vòng | 1 | `RNG` | Tổng/đếm đóng góp của các amino acid có vòng, theo định nghĩa AAindex trong nguồn. |
| **Tổng** | **79** |  |  |

## Cơ sở của cách chia nhóm

Các nhóm được thiết kế để mã hóa những khía cạnh khác nhau của chuỗi protein: thành phần, hóa học của nhóm bên, đặc tính lý hóa và tín hiệu thay thế tiến hóa. Chúng là các cách biểu diễn do nghiên cứu lựa chọn; bản thân việc chia nhóm không chứng minh rằng mỗi nhóm đều phân biệt được dị nguyên. Hiệu quả của từng nhóm cần được đánh giá bằng dữ liệu và kiểm định riêng.

| Nhóm | Vì sao dùng cách chia này | Cơ sở được bài báo nêu |
|---|---|---|
| `AAC` | Cho biết thành phần tổng thể của protein, độc lập với thứ tự residue. Chuẩn hóa theo chiều dài giúp so sánh chuỗi dài ngắn khác nhau. | Tần suất xuất hiện của 20 amino acid; không đưa thông tin thứ tự vào nhóm này. |
| `ELC` | Gom các amino acid có tính chất điện tử tương tự để mô tả xu hướng cho/nhận electron ở nhóm bên. | Bài phân loại thành nhóm cho electron, cho yếu, nhận electron, nhận yếu, trung tính và nhóm đặc biệt. |
| `HYD` | Tóm tắt cân bằng giữa residue kỵ nước và ưa nước. Đặc tính này liên quan đến tương tác với nước và xu hướng phân bố trong cấu trúc protein. | Bài phân nhóm theo tính chất của nhóm bên và tính tần suất hai loại residue. |
| `RGR` | Mã hóa thô các đặc tính nhóm bên như aliphatic, phân cực, không phân cực và tích điện, thay vì giữ riêng 20 loại amino acid. | Bài dùng các nhóm side-chain được một nghiên cứu trước đề xuất; không nêu thêm chứng minh vì sao các ranh giới cụ thể là tối ưu. |
| `TGR` | Gộp amino acid có quan hệ thay thế tiến hóa tương tự, rồi đếm các cặp kề nhau. Cách này vừa giảm bảng chữ cái từ 20 ký tự xuống 6, vừa giữ thông tin thứ tự cục bộ. | Bài nói các nhóm rút gọn dựa trên thông tin tiến hóa và ma trận PAM; các cặp phản ánh adjacency và khả năng thay thế tương đối. |
| AAindex (`HYS`, `ASA`, `VAN`, `GYR`, `HDN`, `PRT`, `FLX`, `CHR`, `RNG`) | Bổ sung các thước đo lý hóa liên tục mà các nhóm tần suất rời rạc không biểu diễn hết, ví dụ kích thước, độ linh động, điện tích và tương tác với nước. | Bài lấy các thuộc tính amino acid từ AAindex 9.2; nêu độ kỵ nước, diện tích bề mặt, thể tích van der Waals, bán kính quán tính, liên kết hydro, hệ số phân bố, độ linh động, điện tích và vòng. |

### Diễn giải lý hóa cho các chỉ số AAindex

Các ý dưới đây diễn giải ý nghĩa chung của thuộc tính, không thay thế đúng mã chỉ số/thang đo trong Bảng bổ sung S1:

- `HYS`: tổng độ kỵ nước; đại diện xu hướng tương tác với môi trường nước và đóng góp vào gấp cuộn protein.
- `ASA1`/`ASA2`: diện tích bề mặt tiếp cận được của nhóm residue tương ứng; liên quan đến phần bề mặt có thể tiếp xúc với dung môi.
- `VAN`: thể tích van der Waals; đại diện kích thước/độ chiếm chỗ của residue.
- `GYR`: chỉ số bán kính quán tính; mô tả đóng góp về kích thước hoặc độ phân tán không gian theo định nghĩa AAindex được chọn.
- `HDN`: khả năng cho liên kết hydro; liên quan đến các tương tác ổn định cấu trúc.
- `PRT`: hệ số phân bố; mô tả xu hướng phân bố giữa các môi trường có tính chất khác nhau.
- `FLX`: độ linh động trung bình; phản ánh mức độ linh hoạt cục bộ của residue theo thang đo.
- `CHR`: đóng góp điện tích thuần; liên quan đến tương tác tĩnh điện.
- `RNG`: đóng góp số vòng trong cấu trúc hóa học của residue.

Không nên suy ra rằng các thuộc tính trên đều có tác động nhân quả đến dị nguyên tính. Chúng là descriptor đầu vào; bài báo dùng chọn đặc trưng và phân loại để đánh giá khả năng phân biệt của chúng.

## Vì sao các đặc tính này có thể liên quan đến dị nguyên tính?

Các descriptor được chọn vì trình tự và tính chất hóa lý có thể ảnh hưởng cấu trúc, độ bền khi tiêu hóa, khả năng tiếp cận epitope và tương tác IgE. Mối liên hệ này phụ thuộc từng protein và bối cảnh; feature không phải bằng chứng nhân quả hay phép đo trực tiếp dị ứng lâm sàng.

| Nhóm | Liên hệ sinh học có thể có |
|---|---|
| `AAC`, `TGR` | Thành phần và motif cục bộ có thể biểu diễn một phần thông tin về epitope tuyến tính hoặc quan hệ họ protein. |
| `ELC`, `HYD`, `HYS`, `RGR`, `CHR`, `PRT` | Tính điện tích, phân cực và kỵ nước có thể ảnh hưởng gấp cuộn, độ hòa tan, tương tác với nền thực phẩm và độ bền. |
| `ASA`, `VAN`, `GYR`, `HDN`, `FLX`, `RNG` | Các chỉ số về bề mặt, kích thước, liên kết và linh động có thể liên hệ với cấu trúc, khả năng tiếp cận epitope và độ nhạy với tiêu hóa. |

Đây là cơ sở để thử nghiệm các descriptor trong mô hình, không hàm ý “giá trị cao hơn thì dị nguyên tính cao hơn”. Chỉ dữ liệu miễn dịch và lâm sàng mới xác nhận được dị nguyên tính; riêng trình tự/cấu trúc, IgE binding hoặc độ bền tiêu hóa đều chưa đủ để kết luận. ([EFSA 2022](https://efsa.onlinelibrary.wiley.com/doi/10.2903/j.efsa.2022.7044), [tổng quan về độ bền dị nguyên](https://pmc.ncbi.nlm.nih.gov/articles/PMC6020993/)).

## Các nhóm tính theo tần suất

Với chuỗi protein dài `L` residue, tần suất của tập residue `S` được tính như sau:

```text
tần suất(S) = số residue thuộc S / L
```

Đây là tỷ lệ từ 0 đến 1, không phải phần trăm và cũng không phải z-score. Việc chuẩn hóa thống kê riêng cho mô hình, chẳng hạn `StandardScaler`, không thuộc bước trích xuất đặc trưng từ chuỗi.

### AAC: thành phần amino acid

Mỗi amino acid trong 20 loại chuẩn có một đặc trưng riêng. Ví dụ:

```text
AAC_A = số lượng A / L
AAC_R = số lượng R / L
...
```

Bản cài đặt hiện ánh xạ `AAC1`–`AAC20` theo thứ tự `A,R,N,D,C,Q,E,G,H,I,L,K,M,F,P,S,T,W,Y,V`. Phần kết quả của bài báo gọi `AAC2` là arginine, `AAC5` là cysteine và `AAC6` là glutamine, phù hợp với thứ tự này. Cần xác nhận toàn bộ ánh xạ với bảng bổ sung trước khi khẳng định tái tạo chính xác từng cột.

### ELC: các nhóm tính chất điện tử

Mỗi đặc trưng là tần suất amino acid thuộc nhóm tương ứng:

| Đặc trưng | Amino acid | Mô tả trong bài báo |
|---|---|---|
| `ELC1` | `D,E,P,A` | Cho electron |
| `ELC2` | `V,L,I` | Cho electron yếu |
| `ELC3` | `K,N,R` | Nhận electron |
| `ELC4` | `F,Y,M,T,Q` | Nhận electron yếu |
| `ELC5` | `G,H,W,S` | Trung tính |
| `ELC6` | `C` | Amino acid đặc biệt |

Sáu nhóm bao phủ 20 amino acid chuẩn, không chồng lặp, nên tổng tần suất ELC bằng 1 với chuỗi hợp lệ.

### HYD: tần suất kỵ nước và ưa nước

| Đặc trưng | Amino acid |
|---|---|
| `HYD1` | Kỵ nước: `A,C,F,I,L,M,P,V,W,Y` |
| `HYD2` | Ưa nước: `D,E,G,H,K,N,Q,R,S,T` |

Hai nhóm phân chia đủ 20 amino acid chuẩn, do đó `HYD1 + HYD2 = 1`.

### RGR: nhóm gốc bên

Bài báo liệt kê năm nhóm sau và tính một tần suất cho mỗi nhóm:

| Đặc trưng | Amino acid (bản in bài báo) | Amino acid thực tế khớp `paper_dataset.xlsx` & `src/feature_extractor.py` | Mô tả |
|---|---|---|---|
| `RGR1` | `A,L,I,V` | `A,L,I,V` | Không phân cực, mạch aliphatic |
| `RGR2` | `G` | `G` | Glycine |
| `RGR3` | `F,M,P,W` | `F,M,P,W` | Không phân cực |
| `RGR4` | `C,N,Q,S,T,V` | `C,N,Q,S,T` | Phân cực, không tích điện |
| `RGR5` | `D,E,H,K,R` | `D,E,H,K,R` | Tích điện |

**Lưu ý đối chiếu dữ liệu gốc:** Trong Table 2 bản in bài báo, `V` bị in lặp ở cả `RGR1` và `RGR4`, còn `Y` không thuộc nhóm nào. Khi đối chiếu số học trực tiếp trên bảng `S1-TableS1` của `data/raw/paper_dataset.xlsx`, 931/954 dòng thỏa mãn `RGR4 = AAC(C)+AAC(N)+AAC(Q)+AAC(S)+AAC(T)` (không gồm `V`; 23 dòng còn lại bị lỗi tính toán RGR và đã được loại bỏ trong bước làm sạch). Do đó `src/feature_extractor.py` cài đặt `RGR4 = "CNQST"` để đồng nhất tuyệt đối với ma trận đặc trưng gốc (còn `Y` vẫn không nằm trong 5 nhóm này).

### TGR: tần suất cặp trao đổi 2 nhóm

Bài báo ánh xạ từng amino acid sang một trong sáu ký hiệu rút gọn:

| Ký hiệu | Amino acid |
|---|---|
| `α` | `K,H,R` |
| `β` | `D,E,N,Q` |
| `γ` | `C` |
| `δ` | `A,G,P,S,T` |
| `ε` | `I,L,M,V` |
| `ζ` | `F,Y,W` |

Với chuỗi dài `L >= 2`, đếm từng cặp ký hiệu **liền nhau và có thứ tự**, rồi chia cho `L−1`:

```text
TGR(cặp x,y) = số cặp liền kề x→y / (L - 1)
```

Có 36 cặp có thứ tự, từ `αα` đến `ζζ`. Bài báo xác định trong phần kết quả rằng `TGR5` là cặp `(ε,α)`, tức nhóm `{I,L,M,V}` theo sau bởi `{K,H,R}`. Extractor dùng chi tiết này để suy ra thứ tự cột: ký hiệu thứ nhất thay đổi nhanh hơn ký hiệu thứ hai (TGR1=αα, TGR2=βα, …, TGR5=εα). Ví dụ giảm chuỗi trong phần phương pháp bị sai, vì vậy thứ tự này vẫn cần đối chiếu với bảng bổ sung.

## Các chỉ số AAindex

Bài báo mô tả các đặc trưng này là tổng các giá trị AAindex theo từng residue. Với thuộc tính có giá trị `p(a)` cho amino acid `a`:

```text
tổng thuộc tính = tổng p(residue) trên toàn bộ chuỗi
```

Bảng S1 được cung cấp cho dự án chứa các giá trị amino acid cho `HYD` (dùng cho `HYS`), `ASA`, `VAN`, `GYR`, `PRT`, `FLX`, `CHR` và `RNG`. Đối chiếu với `paper_dataset.xlsx` cho thấy `ASA1` cộng `ASA` trên nhóm `HYD > 0` (`A,C,F,G,I,L,M,P,V,W,Y`, gồm cả Glycine `G`), còn `ASA2` cộng `ASA` trên nhóm `HYD < 0` (`D,E,H,K,N,Q,R,S,T`). Các descriptor còn lại cộng giá trị tương ứng cho từng residue. Những tổng này phụ thuộc chiều dài chuỗi.

`HYS` dùng normalized consensus hydrophobicity scale của Eisenberg; các giá trị chuẩn đã được nhúng trong extractor ([Eisenberg et al.](https://eisenberglab.mbi.ucla.edu/Reprints/40%20Eisenberg%2C%20Hydrophobic%20Moments%20and%20Protein%20Structure%2C%201982.pdf)). `HDN` dùng AAindex `FAUJ880109` (số nhóm cho liên kết hydro ở nhóm bên; [AAindex](https://www.genome.jp/aaindex/)). Bảng S1 được gửi không có cột `HDN`, vì vậy giá trị này lấy theo AAindex, không suy ra từ cột khác. Cột `HYD` trong Bảng S1 không thay thế `HYD1`/`HYD2`: phương pháp chính định nghĩa `HYD1`/`HYD2` là tần suất của hai tập residue đã liệt kê.

Các giá trị mặc định được lưu trong mã để chạy extractor đủ 79 cột. Nếu cần thay scale hoặc sửa bảng, có thể truyền CSV ba cột `feature,residue,value`, với tên feature: `HYS`, `ASA1`, `ASA2`, `VAN`, `GYR`, `HDN`, `PRT`, `FLX`, `CHR`, `RNG`. Mỗi scale cần giá trị cho 20 amino acid, ngoại trừ `ASA1/ASA2` chỉ cần các residue trong nhóm tương ứng. Ví dụ cấu trúc:

```csv
feature,residue,value
HYS,A,0.25
HYS,C,0.04
...
ASA1,A,93.7
```

Chạy CLI không cần đối số bổ sung để xuất đủ 79 cột; dùng `--aaindex-table path/to/aaindex-scales.csv` khi muốn nạp bảng thay thế. Bảng thay thế phải chứa cả 10 scale AAindex hoàn chỉnh.

## Quy tắc đầu vào của bản cài đặt hiện tại

- Đọc FASTA nhiều dòng và giữ nguyên toàn bộ header trong cột `sequence_id`.
- Chuyển ký tự amino acid sang chữ hoa, bỏ khoảng trắng và xuống dòng.
- Bỏ một ký tự kết thúc `*` nếu nằm cuối chuỗi; báo lỗi nếu gặp ký tự dừng bên trong, dấu gap hoặc amino acid không chuẩn/không xác định vì các descriptor trong extractor chỉ định nghĩa cho 20 amino acid chuẩn.
- Chương trình tính đủ `AAC` (20), `ELC` (6), `HYD` (2), `HYS` (1), `RGR` (5), `TGR` (36), `ASA` (2) và tám descriptor AAindex đơn (`VAN`, `GYR`, `HDN`, `PRT`, `FLX`, `CHR`, `RNG`), tổng cộng 79 cột.
- Các vector mặc định `HYS` (từ cột `HYD` Table S1), `ASA`, `VAN`, `GYR`, `PRT`, `FLX`, `CHR`, `RNG` đến từ Bảng S1 khớp với `paper_dataset.xlsx`; `HDN` dùng AAindex `FAUJ880109`.
- `RGR` cài đặt khớp `paper_dataset.xlsx`: `RGR4 = "CNQST"` (không lặp `V`), `Y` không thuộc nhóm nào trong 5 nhóm `RGR`.
- `ASA1`/`ASA2` phân tách theo dấu `HYD` trong Table S1 (`ASA1` gồm cả `G`, `ASA2` không gồm `G`), khớp với `paper_dataset.xlsx`.
- `TGR` dùng `L−1` cặp cho chuỗi dài ít nhất 2; chuỗi một residue nhận 0 ở cả 36 cột để tránh chia cho 0. Tên cột xếp theo thứ tự suy ra từ kết quả bài báo: TGR1=αα, TGR2=βα, …, TGR5=εα, TGR6=ζα, TGR7=αβ, …, TGR36=ζζ.

## Trạng thái xác minh

1. **[Đã xác minh]** Vector 79 đặc trưng trích bởi `src/feature_extractor.py` từ FASTA khớp `data/raw/all_species_model_input.csv` với sai số tuyệt đối tối đa `< 10⁻⁹` (do làm tròn dấu phẩy động).
2. **[Đã xác minh]** Công thức `RGR` trên `paper_dataset.xlsx`: 931/954 dòng khớp `RGR4 = CNQST` (sai số `< 10⁻⁴`); 23 dòng lệch bị lỗi gốc được loại ở bước tiền xử lý.
3. **[Đã xác minh]** Cách tách `ASA1` (gồm `G`) và `ASA2` khớp với `paper_dataset.xlsx` và `all_species_model_input.csv`.
4. **[Giới hạn ghi nhận]** 954 protein gốc trong `paper_dataset.xlsx` không đi kèm tệp FASTA công khai, nên không thể chạy CD-HIT trực tiếp trên trình tự cho phần dữ liệu gốc; bước khử dư thừa liên nguồn dùng gom cụm xấp xỉ trên không gian đặc trưng (`AAC` L1 và chênh lệch tương đối `VAN`).
