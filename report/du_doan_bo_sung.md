# Dự đoán bổ sung cho E1–E3 (viết trước khi chạy)

**Dự đoán do sub-agent AI (Claude) viết ngày 2026-12-07, trước khi chạy E1–E3, không xem kết quả của dự án. Không phải dự đoán của thành viên nhóm.**

## 1. Nguồn thông tin đã dùng

- Đã đọc: `config.yaml`; `src/quantize.py`; `src/strategies.py`; `src/ops.py` (dòng 269–368: `quantize_groupwise_sym`, `quantize_groupwise_asym`, bản NumPy). Đã grep `src/ops.py` để tìm `percentile|quantile|zero_point`.
- Không mở `results/`, `data/`, `report/` (ngoài việc tạo tệp này), `tests/`, README, PROJECT_HANDOFF, tệp đánh giá, git log/diff.
- Không thấy hằng số kết quả nào trong mã đã đọc. Các số trong `config.yaml` chỉ là tham số đầu vào (lưới, seed).
- Chi tiết mã ảnh hưởng dự đoán:
  - Trong nhóm 128, phân vị dùng `np.quantile` nội suy tuyến tính. Ví dụ P99,75 rơi vào chỉ số 126,68, tức khoảng 0,68 giữa giá trị lớn thứ hai và giá trị lớn nhất của |w|.
  - Asym chia khối đuôi (1−p)/2 cho mỗi phía.
  - Zero-point được làm tròn, nên Asym tại p=100 vẫn cắt một phần nhỏ (≤ Δ/2).

## 2. Cơ sở lý thuyết

- Với Laplace(b), cắt tại T=u·b.
- MSE_clip = 2b²e^(−u). MSE_round ≈ T²/(12Q²).
- Điểm tối ưu thỏa u·e^u = 12Q². Khi đó tỉ lệ làm tròn tại tối ưu là u/(u+2).
- INT4 (Q=7): u≈4,8, tức đuôi bị cắt ≈0,8% → p≈99,2; tỉ lệ làm tròn ≈0,71.
- INT8 (Q=127): u≈9,9 → p≈99,995; tỉ lệ làm tròn ≈0,83.
- Trọng số LLM có đuôi nặng hơn Laplace, nên p* (theo phân vị) cao hơn một chút.
- Trong nhóm 128, max ≈ 5,4b. Khoảng cách giữa hai thống kê thứ tự lớn nhất ≈ b.

## 3. Bảng dự đoán

pt = per-tensor; g = Group128 đối xứng; ga = Group128Asym. "p*" là điểm lưới cho MSE trọng số nhỏ nhất, gộp trên fixture. KTC = khoảng tin cậy chủ quan 80%.

| Mã | Phát biểu | Dự đoán | KTC 80% | Cơ chế | Bác bỏ (Sai) khi | Kết quả | Đúng/Sai |
|---|---|---|---|---|---|---|---|
| D-E1a-INT4-pt | p* per-tensor INT4 | 99,5 | [99,0; 99,9] | ACIQ-Laplace cho ≈99,2. Đuôi nặng đẩy p* lên. | p* < 99,0 (nằm ở biên dưới của lưới), hoặc p* > 99,9 | | |
| D-E1a-INT8-pt | p* per-tensor INT8 | 99,99 | [99,95; 99,999] | Δ rất nhỏ nên chỉ cắt ngoại lai hiếm. p=100 tệ vì max per-tensor quá xa. | p* = 100, hoặc p* < 99,95 | | |
| D-E1a-INT4-g | p* Group128 INT4 | 99,6 | [99,2; 99,9] | Max nhóm ≈5,4b, trong khi T tối ưu ≈4,8–5b. Vì vậy hạ nhẹ ngưỡng xuống dưới max có lợi. | p* = 100, hoặc p* < 99,2 | | |
| D-E1a-INT8-g | p* Group128 INT8 | 100 | [99,9; 100] | Cắt phần tử lớn nhất tốn hơn lượng sai số làm tròn tiết kiệm được khi Δ = T/127. | p* < 99,9 | | |
| D-E1a-INT4-ga | p* Group128Asym INT4 | 99,7 | [99,3; 100] | Giống bản đối xứng, nhưng đuôi chia hai phía nên mỗi phía bị cắt ít hơn. | p* < 99,3 | | |
| D-E1a-INT8-ga | p* Group128Asym INT8 | 100 | [99,9; 100] | Giống INT8-g. | p* < 99,9 | | |
| D-E1b-INT4-pt | SSE_round/SSE tại p* | 0,72 | [0,55; 0,85] | Laplace cho u/(u+2) ≈ 0,71. | Ngoài [0,55; 0,85] | | |
| D-E1b-INT8-pt | như trên, INT8 | 0,85 | [0,70; 0,97] | Laplace cho ≈ 0,83. Đuôi nặng hơn làm tỉ lệ tăng nhẹ. | Ngoài [0,70; 0,97] | | |
| D-E1b-INT4-g | như trên, G128 INT4 | 0,92 | [0,80; 0,99] | Mỗi nhóm chỉ cắt 1–2 phần tử, nên sai số làm tròn chiếm ưu thế. | < 0,80 | | |
| D-E1b-INT8-g | như trên, G128 INT8 | 1,00 | [0,98; 1,00] | Tại p=100 đối xứng không có phần tử nào bị cắt (e_clip = 0). | < 0,98 | | |
| D-E1b-INT4-ga | như trên, Asym INT4 | 0,93 | [0,80; 0,995] | Zero-point làm tròn gây cắt nhỏ ngay cả ở p=100. | < 0,80 | | |
| D-E1b-INT8-ga | như trên, Asym INT8 | 0,99 | [0,95; 1,00] | Cắt do zero-point ≤ Δ/2, không đáng kể. | < 0,95 | | |
| D-E1c-1 | Độ trải p* giữa các tensor, pt INT4 (max−min) | 0,7 điểm phần trăm | [0,3; 1,0] | Hình dạng đuôi khác nhau theo loại tensor. Tensor gần Gauss có tối ưu ở phân vị thấp (Gauss 4-bit ≈ 98,9). | Độ trải < 0,2 điểm phần trăm | | |
| D-E1c-2 | Tensor có p* cao nhất (pt, cả INT4 và INT8) | down_proj | down_proj nằm trong top-2 | down_proj có độ nhọn (kurtosis) lớn nhất và chứa trọng số khổng lồ gắn với massive activations. Mỗi giá trị bị cắt tốn nhiều MSE, nên ngưỡng tối ưu nằm sâu trong đuôi. | down_proj không nằm trong top-2 ở cả INT4 lẫn INT8 | | |
| D-E1c-3 | Tensor có p* thấp nhất (pt) | gate_proj hoặc up_proj | gate/up/v_proj | Phân phối gần Gauss nhất, đuôi nhẹ. | p* thấp nhất thuộc q/k/o/down | | |
| D-E1c-4 | Độ trải p* giữa tensor, lưới nhóm | ≤ 0,3 điểm phần trăm | [0; 0,5] | Mỗi nhóm 128 tự chuẩn hóa thang đo, nên hình dạng đuôi trong nhóm gần như nhau. | > 0,5 điểm phần trăm | | |
| D-E2-INT4 | k_clip/k_round, ACIQ INT4 | 8 | [2; 50] | Sai số cắt rơi vào trọng số biên độ lớn, vốn quan trọng (LLM.int8, AWQ). Sai số này có hệ thống (co về 0, tương quan theo kênh). Ngược lại, sai số làm tròn gần như nhiễu độc lập và triệt tiêu trong tích vô hướng. | Tỉ lệ ≤ 1 | | |
| D-E2-INT8 | k_clip/k_round, ACIQ INT8 | 15 | [3; 100] | Chỉ cắt khoảng 0,005% phần tử, nhưng đúng những ngoại lai nặng ký nhất. | Tỉ lệ ≤ 1, hoặc tỉ lệ < giá trị INT4 / 3 | | |
| D-E2-MM | MinMax: "chỉ cắt" | ΔNLL ≈ 0 và MSE_clip = 0, nên k_clip không xác định. "Chỉ làm tròn" trùng MinMax đầy đủ. | – | T = max, nên không phần tử nào bị cắt. | ΔNLL của "chỉ cắt" ≠ 0 vượt nhiễu số học | | |
| D-E3-INT4 | PPL G128@P99,75 so với @P100, INT4 | P99,75 thấp hơn ≈ 0,5% (tương đối) | [−1,0%; +2,5%] (dương = P99,75 tốt hơn) | Ngưỡng hạ ≈ 0,32b (≈ 6% so với max), giảm MSE làm tròn ≈ 12%. Chi phí cắt chỉ ≈ 0,0016b² trên mỗi phần tử. Ích lợi bị bù một phần vì k_clip > 1. | P99,75 có PPL cao hơn P100 | | |
| D-E3-INT4-ci | Chênh lệch INT4 vượt KTC bootstrap ghép cặp 95% | Có (xác suất ≈ 60%) | – | Khác biệt ghép cặp trên cùng token có phương sai thấp. | KTC 95% chứa 0 | | |
| D-E3-INT8 | PPL G128@P99,75 so với @P100, INT8 | P100 thấp hơn hoặc bằng; \|Δ\| < 0,05% | [−0,1%; +0,05%] | Ở INT8 cắt làm tăng MSE, còn sai số tổng đã rất nhỏ. Do đó chênh lệch không vượt KTC ghép cặp. | \|Δ\| > 0,1%, hoặc KTC 95% loại trừ 0 theo hướng có lợi cho P99,75 | | |

Quy ước: nếu lưới không chứa đúng giá trị dự đoán, so sánh với điểm lưới gần nhất. Giá trị nằm trong KTC 80% được tính là "Đúng".
