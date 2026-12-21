# Dự đoán TV3 cho thí nghiệm lambda

Đính chính mô hình trước lần quét 1.7B. Đã biết kết quả trên fixture cũ, giữ nguyên dự đoán và lưới tham số. Nhóm đã có kiểm thử trên mẫu Laplace và kết quả pipeline cũ. Đây là dự đoán bổ sung cho thí nghiệm mới.

Dùng 8192 trọng số lấy cách đều theo thứ tự flatten từ layer 0 k_proj của Qwen3-1.7B-Base. Trên mẫu gốc và bản sao nhân 10 trị tuyệt đối lớn nhất (giữ dấu, chỉ một phần tử), xét INT4 và INT8, 128 bin, lambda = 0.5, 1, 2, 5, 10. Quét phân vị 90, 95, 97, 99, 99.5, 99.9, 100. Đối chứng bổ sung duyệt toàn bộ cạnh bin trên mẫu gốc và mẫu biến đổi.

1. Trên từng mẫu, tăng lambda giữ nguyên hoặc tăng ngưỡng và giảm hoặc giữ nguyên clipping MSE thực. Rounding thực có thể dao động do lưới thay đổi.
2. Ở INT4, dự đoán lambda 5 hy sinh tổng MSE so với 1 để giảm clipping. Khi một outlier tăng 10 lần, dự đoán bước lượng tử ở lambda 5 tăng.
3. Giả thuyết cấp mô hình cho Qwen3-1.7B-Base INT4 trên WikiText cố định: NLL/token của lambda 5 thấp hơn lambda 1. Hiệu ứng là NLL5 - NLL1. Bootstrap ghép cặp theo tài liệu, 2000 lượt, seed 23, CI percentile 95%. Chỉ diễn giải sau khi có đủ hai cấu hình trên cùng tài liệu và cửa sổ.


## Giao thức bổ sung · 06/12/2026

Ghi trước khi chạy các phép đo mới, trên mã gốc d1b6926. Các giả thuyết dưới đây do người tích hợp đề xuất cho bốn phương án. Dữ liệu fixture và ma trận Modal cũ đã được xem trước khi thiết kế giao thức này.

| Phương án | Dự đoán có thể bác bỏ |
| --- | --- |
| TV1 MinMax | Với mẫu Laplace sạch, tại INT4, Group128 giảm MSE ít nhất 50% so với MinMax trên trung bình 30 seed. Giá trị cực đại toàn tensor làm bước lượng tử lớn hơn. |
| TV2 ACIQ | Với ngoại lai 8σ, tại G=128, ACIQ vượt Group128 ở điểm đầu tiên có pG ≥ 1. Bước của Group128 đã tăng trong nhiều nhóm. |
| TV3 Group128Asym | Trên lưới đối xứng INT4 dịch tâm từ 0 đến 1, mọi điểm có độ lệch tâm dương đều ưu tiên Asym. Việc dịch tâm làm lưới đối xứng tốn mã ở phía có ít dữ liệu. |
| TV4 Group128 | Khi p=1/32 và ngoại lai có cùng biên độ 8σ, trên 95% nhóm G=128 chứa ngoại lai và Group128 có MSE trong vòng 5% của MinMax. |

Dữ liệu mật độ gồm 8192 phần tử Laplace, đúng số phần tử ngoại lai theo p, vị trí từ hoán vị chung cho mọi phương án, dấu ngẫu nhiên, biên độ 4σ hoặc 8σ. Dùng seed 23 đến 52, p từ 0 đến 1/32 và G bằng 32, 64, 128. Với lưới dịch tâm, tạo 128 phần tử trên các mức k/7, k từ −7 đến 7, dịch từ 0 đến 1. Các cặp cùng seed được so bằng chênh MSE trung bình và bootstrap percentile ghép cặp, 2000 mẫu. Hai nguồn sai số được tính trực tiếp trên trọng số trước và sau khi cắt. Mức chuyển chỉ được phát biểu ở các điểm đã đo.

---

# Phần bổ sung · Dự đoán E1–E3 (viết ngày 07/12/2026, trước khi chạy)

Viết trước khi chạy E1–E3, chưa xem kết quả của dự án. Người viết: Claude (AI); thầy đồng ý tính các dự đoán này ngày 21/12/2026.

## E1–E3 · 1. Nguồn thông tin đã dùng

- Đã đọc: `config.yaml`; `src/quantize.py`; `src/strategies.py`; `src/ops.py` (dòng 269–368: `quantize_groupwise_sym`, `quantize_groupwise_asym`, bản NumPy). Đã grep `src/ops.py` để tìm `percentile|quantile|zero_point`.
- Không mở `results/`, `data/`, `report/` (ngoài việc tạo tệp này), `tests/`, README, PROJECT_HANDOFF, tệp đánh giá, git log/diff.
- Không thấy hằng số kết quả nào trong mã đã đọc. Các số trong `config.yaml` chỉ là tham số đầu vào (lưới, seed).
- Chi tiết mã ảnh hưởng dự đoán:
  - Trong nhóm 128, phân vị dùng `np.quantile` nội suy tuyến tính. Ví dụ P99,75 rơi vào chỉ số 126,68, tức khoảng 0,68 giữa giá trị lớn thứ hai và giá trị lớn nhất của |w|.
  - Asym chia khối đuôi (1−p)/2 cho mỗi phía.
  - Zero-point được làm tròn, nên Asym tại p=100 vẫn cắt một phần nhỏ (≤ Δ/2).

## E1–E3 · 2. Cơ sở lý thuyết

- Với Laplace(b), cắt tại T=u·b.
- MSE_clip = 2b²e^(−u). MSE_round ≈ T²/(12Q²).
- Điểm tối ưu thỏa u·e^u = 12Q². Khi đó tỉ lệ làm tròn tại tối ưu là u/(u+2).
- INT4 (Q=7): u≈4,8, tức đuôi bị cắt ≈0,8% → p≈99,2; tỉ lệ làm tròn ≈0,71.
- INT8 (Q=127): u≈9,9 → p≈99,995; tỉ lệ làm tròn ≈0,83.
- Trọng số LLM có đuôi nặng hơn Laplace, nên p* (theo phân vị) cao hơn một chút.
- Trong nhóm 128, max ≈ 5,4b. Khoảng cách giữa hai thống kê thứ tự lớn nhất ≈ b.

## E1–E3 · 3. Bảng dự đoán

pt = per-tensor; g = Group128 đối xứng; ga = Group128Asym. "p*" là điểm lưới cho MSE trọng số nhỏ nhất, gộp trên fixture. KTC = khoảng tin cậy chủ quan 80%.

| Mã | Phát biểu | Dự đoán | KTC 80% | Cơ chế | Bác bỏ (Sai) khi | Kết quả | Đúng/Sai |
|---|---|---|---|---|---|---|---|
| D-E1a-INT4-pt | p* per-tensor INT4 | 99,5 | [99,0; 99,9] | ACIQ-Laplace cho ≈99,2. Đuôi nặng đẩy p* lên. | p* < 99,0 (nằm ở biên dưới của lưới), hoặc p* > 99,9 | p* = 99,25 | Đúng |
| D-E1a-INT8-pt | p* per-tensor INT8 | 99,99 | [99,95; 99,999] | Δ rất nhỏ nên chỉ cắt ngoại lai hiếm. p=100 tệ vì max per-tensor quá xa. | p* = 100, hoặc p* < 99,95 | p* = 99,995 | Đúng |
| D-E1a-INT4-g | p* Group128 INT4 | 99,6 | [99,2; 99,9] | Max nhóm ≈5,4b, trong khi T tối ưu ≈4,8–5b. Vì vậy hạ nhẹ ngưỡng xuống dưới max có lợi. | p* = 100, hoặc p* < 99,2 | p* = 99,75 | Đúng |
| D-E1a-INT8-g | p* Group128 INT8 | 100 | [99,9; 100] | Cắt phần tử lớn nhất tốn hơn lượng sai số làm tròn tiết kiệm được khi Δ = T/127. | p* < 99,9 | p* = 99,999 | Đúng |
| D-E1a-INT4-ga | p* Group128Asym INT4 | 99,7 | [99,3; 100] | Giống bản đối xứng, nhưng đuôi chia hai phía nên mỗi phía bị cắt ít hơn. | p* < 99,3 | p* = 99,75 | Đúng |
| D-E1a-INT8-ga | p* Group128Asym INT8 | 100 | [99,9; 100] | Giống INT8-g. | p* < 99,9 | p* = 99,999 | Đúng |
| D-E1b-INT4-pt | SSE_round/SSE tại p* | 0,72 | [0,55; 0,85] | Laplace cho u/(u+2) ≈ 0,71. | Ngoài [0,55; 0,85] | phần tròn 0,600 | Đúng |
| D-E1b-INT8-pt | như trên, INT8 | 0,85 | [0,70; 0,97] | Laplace cho ≈ 0,83. Đuôi nặng hơn làm tỉ lệ tăng nhẹ. | Ngoài [0,70; 0,97] | phần tròn 0,933 | Đúng |
| D-E1b-INT4-g | như trên, G128 INT4 | 0,92 | [0,80; 0,99] | Mỗi nhóm chỉ cắt 1–2 phần tử, nên sai số làm tròn chiếm ưu thế. | < 0,80 | phần tròn 0,944 | Đúng |
| D-E1b-INT8-g | như trên, G128 INT8 | 1,00 | [0,98; 1,00] | Tại p=100 đối xứng không có phần tử nào bị cắt (e_clip = 0). | < 0,98 | phần tròn 1,000 | Đúng |
| D-E1b-INT4-ga | như trên, Asym INT4 | 0,93 | [0,80; 0,995] | Zero-point làm tròn gây cắt nhỏ ngay cả ở p=100. | < 0,80 | phần tròn 0,953 | Đúng |
| D-E1b-INT8-ga | như trên, Asym INT8 | 0,99 | [0,95; 1,00] | Cắt do zero-point ≤ Δ/2, không đáng kể. | < 0,95 | phần tròn 0,991 | Đúng |
| D-E1c-1 | Độ trải p* giữa các tensor, pt INT4 (max−min) | 0,7 điểm phần trăm | [0,3; 1,0] | Hình dạng đuôi khác nhau theo loại tensor. Tensor gần Gauss có tối ưu ở phân vị thấp (Gauss 4-bit ≈ 98,9). | Độ trải < 0,2 điểm phần trăm | 1,00 điểm % | Đúng |
| D-E1c-2 | Tensor có p* cao nhất (pt, cả INT4 và INT8) | down_proj | down_proj nằm trong top-2 | down_proj có độ nhọn (kurtosis) lớn nhất và chứa trọng số khổng lồ gắn với massive activations. Mỗi giá trị bị cắt tốn nhiều MSE, nên ngưỡng tối ưu nằm sâu trong đuôi. | down_proj không nằm trong top-2 ở cả INT4 lẫn INT8 | down_proj trong top-2: INT4 có, INT8 không | Đúng |
| D-E1c-3 | Tensor có p* thấp nhất (pt) | gate_proj hoặc up_proj | gate/up/v_proj | Phân phối gần Gauss nhất, đuôi nhẹ. | p* thấp nhất thuộc q/k/o/down | thấp nhất INT4: v_proj | Đúng |
| D-E1c-4 | Độ trải p* giữa tensor, lưới nhóm | ≤ 0,3 điểm phần trăm | [0; 0,5] | Mỗi nhóm 128 tự chuẩn hóa thang đo, nên hình dạng đuôi trong nhóm gần như nhau. | > 0,5 điểm phần trăm | 0,95 điểm % | Sai |
| D-E2-INT4 | k_clip/k_round, ACIQ INT4 | 8 | [2; 50] | Sai số cắt rơi vào trọng số biên độ lớn, vốn quan trọng (LLM.int8, AWQ). Sai số này có hệ thống (co về 0, tương quan theo kênh). Ngược lại, sai số làm tròn gần như nhiễu độc lập và triệt tiêu trong tích vô hướng. | Tỉ lệ ≤ 1 | k_clip/k_round = 16,86 | Đúng |
| D-E2-INT8 | k_clip/k_round, ACIQ INT8 | 15 | [3; 100] | Chỉ cắt khoảng 0,005% phần tử, nhưng đúng những ngoại lai nặng ký nhất. | Tỉ lệ ≤ 1, hoặc tỉ lệ < giá trị INT4 / 3 | k_clip/k_round = 11,09 | Đúng |
| D-E2-MM | MinMax: "chỉ cắt" | ΔNLL ≈ 0 và MSE_clip = 0, nên k_clip không xác định. "Chỉ làm tròn" trùng MinMax đầy đủ. | – | T = max, nên không phần tử nào bị cắt. | ΔNLL của "chỉ cắt" ≠ 0 vượt nhiễu số học | MSE_clip = 0 (không phần tử nào bị cắt) | Đúng |
| D-E3-INT4 | PPL G128@P99,75 so với @P100, INT4 | P99,75 thấp hơn ≈ 0,5% (tương đối) | [−1,0%; +2,5%] (dương = P99,75 tốt hơn) | Ngưỡng hạ ≈ 0,32b (≈ 6% so với max), giảm MSE làm tròn ≈ 12%. Chi phí cắt chỉ ≈ 0,0016b² trên mỗi phần tử. Ích lợi bị bù một phần vì k_clip > 1. | P99,75 có PPL cao hơn P100 | PPL P99,75 15,66 so với P100 14,50 (+8,0%) | Sai |
| D-E3-INT4-ci | Chênh lệch INT4 vượt KTC bootstrap ghép cặp 95% | Có (xác suất ≈ 60%) | – | Khác biệt ghép cặp trên cùng token có phương sai thấp. | KTC 95% chứa 0 | CI 95% ΔNLL [0,0723; 0,0822] | Đúng |
| D-E3-INT8 | PPL G128@P99,75 so với @P100, INT8 | P100 thấp hơn hoặc bằng; \|Δ\| < 0,05% | [−0,1%; +0,05%] | Ở INT8 cắt làm tăng MSE, còn sai số tổng đã rất nhỏ. Do đó chênh lệch không vượt KTC ghép cặp. | \|Δ\| > 0,1%, hoặc KTC 95% loại trừ 0 theo hướng có lợi cho P99,75 | PPL P99,75 11,94 so với P100 11,63 (+2,7%) | Sai |

Quy ước: nếu lưới không chứa đúng giá trị dự đoán, so sánh với điểm lưới gần nhất. Giá trị nằm trong KTC 80% được tính là "Đúng".

**Chấm ngày 21/12/2026** bằng `src/early_predictions.py`, kết quả ở `results/a3/e1_e3_verdicts.csv`: đúng 19/22. Sai: D-E1c-4, D-E3-INT4, D-E3-INT8. Ghi chú: fixture chỉ có một tensor, nên E1c chấm trên 21 khối thật (`results/a3/blocks_minima.csv`, trung bình p* theo loại chiếu). D-E3-INT4-ci đúng vì CI loại trừ 0, nhưng chênh lệch ngược chiều dự đoán (P99,75 tệ hơn). D-E2-MM không có lượt chạy riêng; MinMax có MSE_clip = 0 nên "chỉ cắt" trùng FP32 theo cách dựng.

---

# Phần bổ sung · Dự đoán E4–E17 trên tập khối giữ lại

**Thời điểm ghi.** Phần này viết sau hai phần trên và sau khi đã có kết quả trên 21 khối của báo cáo chính và ma trận GPU cũ. Hai phần trên giữ nguyên như lúc commit (ngày 05–06/12/2026); dự đoán E1–E3 ở phần ngay trên. Phần E4–E17 chưa từng được commit trước khi đo. Bằng chứng thời điểm duy nhất là giờ sửa tệp trên máy: tệp này sửa lần cuối lúc 10:52 ngày 14/12/2026, sớm hơn tệp khối giữ lại `data/blocks_holdout/blocks_bf16.npy` (11:08) và các lượt GPU của E5, E13. Đây là bằng chứng yếu; người đọc nên coi E4–E17 là dự đoán chưa được chứng thực thời điểm.

**Bảng quyết định dùng để chấm E4.** Mục E4 nhắc tới "commit ghi đầu tệp", nhưng tệp không ghi commit nào. Khi chấm, nhóm dùng `results/a3/decision_table.csv` có SHA-256 `2cf5a32d…c548c63a`, mã băm này được ghi trong cột `decision_table_sha256` của `results/a3/holdout/holdout_verdicts.csv`.

Câu hỏi của đề A3 là: khi tính MSE trọng số, sai số do cắt biên hay do làm tròn lớn hơn ở điểm cực tiểu? Và khi đưa lên mô hình, một đơn vị MSE từ hai nguồn này có làm NLL/token tăng bằng nhau không? E8 và E14 trả lời câu đầu trên tập khối mới. E5 xem tác hại tương đối của hai nguồn có ổn định khi đổi ngưỡng không. E4, E9, E15, E16 và E17 đoán phương án nào thắng khi đuôi phân phối, độ lệch của nhóm hoặc mật độ ngoại lai thay đổi. Phần B (E6, E7, E10–E13) kiểm cơ chế, công cụ đo và chi phí; các mục này không so sánh trực tiếp bốn phương án.

## Điều kiện chung

- Bốn phương án: MinMax (TV1), ACIQ-Laplace (TV2), Group128Asym (TV3), Group128 đối xứng (TV4).
- Giữ nguyên mô hình Qwen3-1.7B-Base, WikiText-2 và revision. Khi so trên GPU, mọi nhánh dùng cùng 62 tài liệu, cùng token và mask, cùng GPU, cùng dtype và cùng ngưỡng dừng. FP32 là đối chứng. Khi so trên CPU, các nhánh dùng cùng trọng số, cùng số bit, cùng quy ước cắt và làm tròn.
- Tập kiểm tra mới gồm 21 khối, lấy từ lớp 3, 15, 24 và 7 phép chiếu mỗi lớp. Với tensor có H hàng, lấy 32 hàng liên tiếp bắt đầu từ hàng có chỉ số `⌊(H − 32)/2⌋` (đếm từ 0). Mỗi nhóm G dừng ở biên hàng. Fixture cũ thì lấy lớp 0, 13, 27 và chọn hàng quanh trọng số lớn nhất. Manifest của tập mới phải chốt trước khi đo.
- Lưới phân vị (16 điểm, chốt trước): 90; 95; 98; 98,5; 99; 99,25; 99,5; 99,75; 99,9; 99,925; 99,95; 99,975; 99,99; 99,995; 99,999; 100. Đây là hợp của `quantization.percentiles` và `a3.refinement_percentiles` trong `config.yaml`. Phân vị tính bằng `np.quantile` nội suy tuyến tính.
- "Ba lưới" là ba cách đặt ngưỡng trên cùng lưới phân vị: per-tensor đối xứng, Group128 đối xứng và Group128Asym.
- Quy ước sai số trên trọng số: `e_c = w - w_c`, `e_r = w_c - ŵ`, và `MSE_total = MSE_clip + MSE_round + MSE_cross`, với `MSE_cross = 2·mean(e_c·e_r)`. Khi so hình dạng giữa các tensor, chia MSE cho `mean(w²)`. Khi so hai phương án trên cùng một tensor, dùng cùng mẫu và cùng mẫu số.
- Chi phí lưu trữ phụ ở INT4, `G = 128`: Group128 đối xứng có một scale FP16 mỗi nhóm (0,125 bit/trọng số). Group128Asym có thêm một zero-point 8 bit (tổng cộng 0,1875 bit/trọng số). So MSE ở cùng số bit mã là chưa cùng tổng số bit. Mọi bảng so phương án báo kèm số bit/trọng số.
- Dung sai đồng hạng: nếu hai MSE chênh nhau không quá `10^-10` lần MSE lớn hơn thì coi là bằng nhau.

# Phần A · Phương án nào thắng, và nguồn sai số nào chi phối

## E4 · Bảng quyết định trên khối chưa dùng · TV4, TV2

**Dự đoán.** Ở INT4, `G = 128`, bảng quyết định chọn đúng ít nhất 2/3 số khối mà nó đưa ra được phương án. Trong nhánh `max|w|/σ ≥ 8`, Asym có MSE thấp nhất trong bốn phương án ở hơn một nửa số khối.

**Vì sao.** Một ngoại lai lớn làm bước lượng tử của MinMax to lên trên cả khối. Chia nhóm thì ảnh hưởng đó chỉ nằm trong nhóm chứa nó. Với nhóm có đuôi lệch một phía, biên bất đối xứng dùng được nhiều mức mã hơn trong vùng trọng số thật sự có mặt.

**Coi là sai khi.** Tỷ lệ chọn đúng dưới 2/3, hoặc trong nhánh `max|w|/σ ≥ 8` Asym thắng không quá một nửa số khối. Khi chấm, dùng đúng `results/a3/decision_table.csv` ở commit ghi đầu tệp, và báo riêng số khối nằm ngoài miền của bảng. Nhánh nào có dưới ba khối thì ghi là chưa đủ mẫu. Nếu đồng hạng, bảng được tính là đúng khi phương án nó chọn nằm trong nhóm đồng hạng. Báo thêm kết quả khi tính cả 0,0625 bit/trọng số của zero-point: Asym có còn nằm trên biên Pareto (MSE, bit/trọng số) hay không.

## E8 · Nguồn sai số tại cực tiểu và độ nhạy ngưỡng · TV1

**Dự đoán.** Ở Group128 đối xứng INT4, làm tròn chiếm ít nhất 70% MSE tổng tại điểm cực tiểu (`MSE_round/MSE_total ≥ 0,70`), trên ít nhất 14/21 khối mới. Ngoài ra, ở từng khối, MSE tổng tốt nhất trong các phân vị dưới P100 thấp hơn MSE tại P100 ít nhất 3%, trên ít nhất 11/21 khối.

**Vì sao.** Sau khi chia nhóm để khoanh vùng ngoại lai, phần thân vẫn bị lượng tử bằng ít mức mã. Hạ `c` vừa phải thì bước của cả nhóm nhỏ đi, trong khi MSE cắt ban đầu chỉ tập trung ở vài điểm vượt `c`.

**Coi là sai khi.** Một trong hai số đếm thấp hơn mức đã đặt. Cực tiểu xác định trên lưới 16 điểm ở phần Điều kiện chung; nếu hòa (theo dung sai đồng hạng) thì chọn `p` lớn hơn. Vẽ riêng đường cắt, tròn và tổng cho ba lưới, kèm vị trí cực tiểu và dải P10 đến P90 theo khối.

## E9 · Lợi thế của lưới Asym theo độ lệch nhóm · TV3

**Dự đoán.** Với INT8, `G = 128`, trên tập khối mới: gọi `R = MSE_Asym/MSE_Sym` của từng nhóm. Xếp nhóm theo độ lệch rồi chia tứ phân vị. Gọi `R_low` là các giá trị `R` ở tứ phân vị ít lệch nhất, `R_high` là các giá trị ở tứ phân vị lệch nhất. Dự đoán: `median(R_low) − median(R_high) ≥ 0,10`.

**Vì sao.** Khi hai đầu của nhóm lệch quanh 0, lưới đối xứng phí một phần dải mã cho phía có ít trọng số. Hai biên riêng và zero-point của Asym giúp bước lượng tử bám sát khoảng giá trị thực sự quan sát được.

**Coi là sai khi.** `median(R_low) − median(R_high) < 0,10`. Độ lệch của nhóm tính bằng `|max w + min w|/(max w − min w)`. Xếp nhóm và chia tứ phân vị trước khi tính MSE. Loại khỏi phép tính tỷ số những nhóm có span bằng 0 hoặc MSE Sym bằng 0, và báo số nhóm bị loại. Hai cách lượng tử phải dùng đúng cùng tập nhóm.

## E14 · Hai điểm mới sát P100 · TV2

**Dự đoán.** Trên lưới per-tensor của 21 khối mới, thêm P99,9995 và P99,9999 vào lưới 16 điểm sẽ làm đổi vị trí cực tiểu ở ít nhất 3/21 khối INT8 và ở không quá 2/21 khối INT4.

**Vì sao.** Hai phân vị mới chủ yếu chỉnh biên quanh vài thống kê thứ tự lớn nhất. Ở INT8, lợi ích của việc thu nhỏ bước vốn đã nhỏ, nên cực tiểu có thể nằm sát P100. Ở INT4, muốn giảm bước đủ để bù sai số cắt thì thường phải lùi ngưỡng xa hơn nhiều.

**Coi là sai khi.** INT8 đổi dưới ba khối, hoặc INT4 đổi trên hai khối. So lưới trước và sau trên cùng khối, giữ nguyên cách nội suy, cách chuẩn hóa và dung sai đồng hạng. Báo riêng số khối còn chọn P100 ở mỗi lưới.

## E15 · MinMax so với ACIQ theo số bit · TV1

**Dự đoán.** Ở per-tensor INT8, MinMax có MSE trọng số thấp hơn ACIQ-Laplace trên ít nhất 11/21 khối mới. Ở per-tensor INT4 thì ngược lại: ACIQ thấp hơn MinMax trên ít nhất 19/21 khối.

**Vì sao.** ACIQ đặt ngưỡng theo phân phối Laplace khớp từ `b = mean|w|`, khoảng `4,8b` ở INT4 và `9,9b` ở INT8. Ở INT4 bước của MinMax là `max|w|/7`, rất thô khi `max|w|/σ` lớn, nên cắt bớt đuôi là có lợi. Ở INT8 bước của MinMax đã nhỏ, `max|w|/127`. Trong khi đó, trọng số thật có đuôi nặng hơn Laplace, nên ngưỡng `9,9b` cắt vào những phần tử có biên độ lớn. Mỗi phần tử như vậy tốn `(|w| − T)²`, lớn hơn phần MSE làm tròn tiết kiệm được.

**Coi là sai khi.** INT8: MinMax thắng dưới 11/21 khối. INT4: ACIQ thắng dưới 19/21 khối. Báo kèm `max|w|/σ` và tỷ lệ phần tử bị cắt của ACIQ ở từng khối.

## E16 · Lợi thế của ACIQ tăng theo độ nặng của đuôi · TV2

**Dự đoán.** Ở per-tensor INT4 trên 21 khối mới, hệ số tương quan Spearman giữa `max|w|/σ` và `MSE_MinMax/MSE_ACIQ` ít nhất là 0,5.

**Vì sao.** MSE làm tròn của MinMax tỷ lệ với `max|w|²`. Ngưỡng của ACIQ chỉ phụ thuộc vào `mean|w|`, gần như không đổi khi riêng phần đuôi dài ra. Vì vậy tỷ số tăng gần theo `(max|w|/σ)²`, cho tới khi phần bị ACIQ cắt bắt đầu đáng kể.

**Coi là sai khi.** Spearman dưới 0,5, hoặc CI bootstrap 95% theo khối (2.000 mẫu, seed 23) có cận dưới không vượt 0.

## E17 · Thí nghiệm nghịch: ACIQ thua MinMax khi ngoại lai dày · TV2, TV1

**Dự đoán.** Lấy từng khối mới ở per-tensor INT4. Tiêm ngoại lai biên độ `32σ`, dấu ngẫu nhiên, ở các vị trí lấy từ một hoán vị chung, với mật độ `f` trong lưới `a3.reversal_fractions`. Ở `f = 1/1024`, ACIQ vẫn thắng MinMax trên ít nhất 16/21 khối. Ở `f = 1/256`, MinMax thắng ACIQ trên ít nhất 16/21 khối. Phương án vốn tốt hơn ở INT4 (ACIQ, xem E15) sẽ thua.

**Vì sao.** Với `n` phần tử và `k = f·n` ngoại lai biên độ `A`, ACIQ cắt gần hết các ngoại lai nên tổng sai số khoảng `k·A²`. MinMax không cắt, nhưng bước là `A/7`, nên tổng sai số làm tròn khoảng `n·(A/7)²/12 = n·A²/588`. ACIQ thua khi `f` vượt cỡ `1/588 ≈ 0,0017`. Mức `1/1024` nằm dưới ngưỡng này, còn `1/256` nằm trên.

**Coi là sai khi.** Một trong hai số đếm dưới 16/21. Báo mật độ `f` nhỏ nhất mà MinMax thắng ở từng khối, kèm CI bootstrap ghép cặp theo seed (30 seed, 23 đến 52) cho hiệu MSE ở hai mức `f`.

## E5 · Tác hại tương đối theo ngưỡng của Group128 INT4 · TV4

**Dự đoán.** Ở mỗi phân vị P99,75 và P99,9, chạy thiết kế 2×2 (có hoặc không cắt × có hoặc không làm tròn). Tỷ số `k(P99,9)/k(P99,75)` có ước lượng điểm từ 5 đến 40, và CI ghép cặp 95% của tỷ số có cận dưới ít nhất 2.

**Vì sao.** Khi tăng phân vị thì lỗi cắt dồn vào ít trọng số cực trị hơn. Nếu các trọng số đó nằm trong những hướng mô hình nhạy, mỗi đơn vị MSE cắt sẽ làm NLL tăng nhiều hơn, còn tác động của làm tròn vẫn trải đều trên nhiều trọng số.

**Coi là sai khi.** Ước lượng điểm nằm ngoài [5; 40], hoặc cận dưới của CI dưới 2. Nếu CI của hiệu ứng làm tròn, hoặc CI của `k(P99,75)`, chứa 0 thì tỷ số chưa xác định ổn định và ghi là chưa kiểm được.

**Cách đo.** Ở mỗi phân vị, chạy bốn cấu hình: FP32, chỉ cắt, chỉ làm tròn (theo bước tương ứng, trên lưới không chặn mã), và cắt rồi làm tròn. Công thức là `k = (ΔNLL_c/MSE_c)/(ΔNLL_r/MSE_r)`. Tất cả chạy trong cùng một lượt GPU, dùng chung FP32, và bootstrap theo cặp 2.000 mẫu ID tài liệu cho hai phân vị. Phần mới là hai can thiệp riêng (chỉ cắt, chỉ làm tròn) tại P99,9. Phép so P99,9 với P100 đã có trong báo cáo cũ.

# Phần B · Cơ chế, công cụ đo và chi phí

## E6 · Hạng tương tác với đầu vào có hướng ưu tiên · TV2

**Dự đoán.** Ở Group128 INT4 tại P99,9, ít nhất 60% số hàng hợp lệ sẽ có hạng chéo kỳ vọng dương, khi đầu vào được tăng phương sai theo hướng trọng số của chính hàng đó. Hàng hợp lệ là hàng có cả sai số cắt lẫn sai số tròn khác 0.

**Vì sao.** Đặt `u = w/‖w‖₂`. Hạng chéo là `2·e_cᵀ·Σ·e_r`, với `Σ = (I + 4·u·uᵀ)/(1 + 4/d)` và `d` là độ dài hàng. Ở lưới đối xứng, phần tử bị cắt nằm đúng ở `±c`, là mức mã `±q_max` biểu diễn được chính xác, nên `e_r = 0` ở đúng các tọa độ có `e_c ≠ 0`. Do đó `e_cᵀe_r ≈ 0`, và hạng chéo gần bằng `8·(e_cᵀu)(uᵀe_r)/(1 + 4/d)`. Sai số cắt cùng dấu với trọng số ở phần đuôi, nên `e_cᵀu > 0`. Ở INT4, nhiều trọng số nhỏ bị làm tròn về mã 0, góp `w_c·u_i ∝ w_i² > 0`, nên `uᵀe_r` có xu hướng dương.

**Coi là sai khi.** Tính trực tiếp `2·e_cᵀ·Σ·e_r` mà dương ở dưới 60% số hàng hợp lệ. Báo kèm trường hợp `Σ = I` trên cùng các hàng. Trường hợp này là đối chứng bằng 0 (sai lệch chỉ ở mức làm tròn dấu phẩy động), không phải một phép so có thông tin. Báo thêm sai số Monte Carlo nếu có dùng mẫu x. Kết luận chỉ áp dụng cho đầu vào giả lập của một phép chiếu.

## E7 · Cận giải lượng tử FP32 trên ca kiểm mới · TV1

**Dự đoán.** Trên 4.096 cặp mã và scale mới, cả hai đối chứng đều có 0 vi phạm trong miền số chuẩn. Sau khi tiêm sai lệch 8 ULP vào đúng một giá trị đầu ra, phép kiểm đánh dấu đúng phần tử đó.

**Vì sao.** Cận của một phép nhân khi dùng cùng scale FP32 khác với cận hai lần làm tròn khi so với scale gốc FP64, nên phải tách hai trường hợp. Trừ zero-point của mã INT4/INT8 là phép trừ chính xác trong FP32. Sai lệch 8 ULP vượt cận của cả hai cách đối chiếu.

**Coi là sai khi.** Có bất kỳ vi phạm nào trước khi tiêm, hoặc sau khi tiêm bộ kiểm bỏ sót phần tử bị sửa, hoặc đánh dấu thêm phần tử khác.

**Cách đo.** Chốt seed 104. Sinh 2.048 mẫu cho mỗi định dạng, với mã và zero-point lấy từ `[0, 2^b − 1]`; nếu mã bằng zero-point thì lấy lại cặp. Scale FP64 lấy log-uniform trên `[2^-20, 2^8]`. Tiêm vào kết quả đầu tiên theo thứ tự sinh, theo chiều tăng trị tuyệt đối. Đối chứng FP64 dùng cận có tính sai số của tích FP64.

## E10 · Độ phủ bootstrap khi tài liệu phụ thuộc · TV3

**Dự đoán.** Lấy 60 bản ghi chia thành 20 cụm, mỗi cụm có ba bản sao của cùng một tài liệu. Khi đó độ phủ của bootstrap theo bản ghi thấp hơn bootstrap theo cụm ít nhất 10 điểm phần trăm.

**Vì sao.** Ba bản sao thêm trọng số nhưng không thêm quan sát độc lập. Lấy lại từng bản sao thì CI hẹp một cách giả tạo. Lấy lại cả cụm thì giữ được phương sai giữa các lần chọn tài liệu.

**Coi là sai khi.** Độ phủ theo cụm trừ độ phủ theo bản ghi nhỏ hơn 0,10.

**Cách đo.** Dùng cặp Group128Asym INT4 và Group128 đối xứng INT4 của cùng một snapshot, 1.000 lượt mô phỏng, mỗi lượt 1.000 mẫu bootstrap, seed 410. Ở mỗi lượt, rút không hoàn lại 20 trong 62 tài liệu, rồi nhân ba mỗi tài liệu thành một cụm. Ghép theo ID và số token. Giá trị thật là `Σ_i ΔL_i / Σ_i n_i` trên cả 62 tài liệu. Hai CI được dựng trên cùng mỗi mẫu ngoài.

## E11 · Bộ đệm ấm và bộ đệm lạnh · TV3, TV1

**Dự đoán.** Với pha lượng tử hóa Group128 INT4, tỷ số thời gian trung vị lạnh/ấm ở `N = 65.536` lớn hơn tỷ số ở `N = 2.097.152` ít nhất 0,10.

**Vì sao.** Dữ liệu nhỏ có thể được dùng lại từ cache giữa các lượt. Ở cỡ lớn, đường lượng tử cấp phát và quét nhiều mảng, nên phần còn lại trong cache giữa hai lượt ít giúp được hơn.

**Coi là sai khi.** Hiệu của hai tỷ số nhỏ hơn 0,10.

**Cách đo.** Dùng cùng một vector ở mỗi N, chạy ba tiến trình độc lập, mỗi tiến trình 15 cặp đo, thứ tự ấm/lạnh xáo bằng seed 411. Nhánh ấm chạy làm nóng cùng phép tính trước khi bấm giờ. Nhánh lạnh đọc một buffer lớn gấp bốn lần L3 trước khi bấm giờ, và phần đọc này nằm ngoài thời gian đo. Báo trung vị theo từng tiến trình kèm dữ liệu thô.

## E12 · Chi phí giải lượng tử khi tăng số token · TV4, TV3

**Dự đoán.** Với INT4 Group128 trên projection cỡ `6144×2048`, phần thời gian giải lượng tử trong tổng `decode + matmul` ở `T = 1` ít nhất là 0,80. Phần này ở `T = 128` thấp hơn ở `T = 1` ít nhất 30 điểm phần trăm.

**Vì sao.** Giải lượng tử đọc cùng số mã và scale mỗi lần, bất kể T, và phải unpack cùng nhân scale trên 12,6 triệu phần tử. Ở `T = 1`, phép nhân chỉ là một matvec, rẻ hơn nhiều so với bước unpack. Ở `T = 128`, phép nhân ma trận có khối lượng tính gấp 128 lần, nên chiếm phần lớn hơn trong tổng thời gian.

**Coi là sai khi.** Tỷ phần ở `T = 1` dưới 0,80, hoặc tỷ phần ở `T = 1` trừ tỷ phần ở `T = 128` nhỏ hơn 0,30.

**Cách đo.** Tạo một ma trận đầu vào chung bằng seed 412 và lấy cột đầu cho `T = 1`. Cố định số luồng BLAS, đo riêng hai pha trong cùng một lượt. Đối chiếu kết quả nhân với kết quả của FP32 giải lượng tử từ cùng mã và scale.

## E13 · Sai lệch khi lấy mẫu vị trí logits · TV1, TV3

**Dự đoán.** Trong Group128 INT4 tại P99,9, L2 tương đối khi chỉ lấy tám vị trí được chấm cuối mỗi cửa sổ cao hơn L2 tương đối trên mọi vị trí được chấm ít nhất 5%. Còn trên mọi vị trí, thứ hạng theo L2 tương đối vẫn ưu tiên P100.

**Vì sao.** Vị trí cuối có ngữ cảnh dài hơn nên có thể tích lũy sai lệch lớn hơn qua nhiều lớp. P99,9 còn tạo thêm sai số cắt ở các trọng số đuôi, trong khi P100 giữ nguyên chúng.

**Coi là sai khi.** `R_8/R_all < 1,05` tại P99,9, hoặc `R_all(P100) ≥ R_all(P99,9)`.

**Cách đo.** `R = √(Σ‖L − L₀‖₂² / Σ‖L₀‖₂²)`, tổng hợp theo batch. Tính cả hai cách lấy vị trí (tám vị trí cuối và mọi vị trí) từ cùng logits và cùng mask scoring. Dùng lại FP32 và P99,9 từ E5, và chạy thêm P100 trong cùng lượt.
