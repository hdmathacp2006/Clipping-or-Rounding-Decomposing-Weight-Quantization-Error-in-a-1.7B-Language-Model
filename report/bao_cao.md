# A3 · Cắt biên hay làm tròn?

Nhóm 01 · Phương pháp số cho Khoa học Dữ liệu · Phân công ở [phan_cong.md](phan_cong.md)

## 1. Bài toán, dữ liệu và sự thật đối chứng

Giữ cố định checkpoint Qwen3-1.7B-Base và WikiText-2 raw test; biến độc lập là lưới lượng tử và cách chọn biên cắt. Dữ liệu CPU chính là 21 khối liền kề (lớp 0, 13, 27 × 7 phép chiếu, mỗi khối 32 hàng nguyên quanh hàng chứa max abs(w), lưu BF16 gốc). Fixture 8.192 trọng số (k_proj lớp đầu, cách 256) dùng cho ca kiểm tay và stress; phép đo cấp mô hình lượng tử 196 projection. Sự thật đối chứng: trọng số gốc cho sai số trọng số; forward FP32 trên cùng cửa sổ cho chất lượng mô hình (lặp lại FP32 cho chênh NLL bằng 0); kiểm thử có đáp số tính tay (NLL của logit đồng đều bằng ln V, phân rã 4 phần tử, Group128 hai nhóm với MSE tròn = 126/39200). [Khối](../data/blocks/README.md) · [Cấu hình](../config.yaml) · [Kiểm thử](../tests/test_numerics.py)

**Trả lời bốn câu hỏi của học phần.**

1. *Cơ chế.* Bốn phương án chỉ khác biên c và bước s: MinMax không cắt, ACIQ cắt theo nghiệm Laplace, Group128 đặt bước riêng mỗi 128 trọng số, Asym thêm zero-point (§2.1).
2. *Độ chính xác và nguồn sai số.* Phép tách đo đúng tới cận làm tròn float64 (phần dư ≤ 2,7·10⁻⁴ lần cận γ, §3.1). Tại cực tiểu INT4 trên 21 khối, làm tròn chiếm 89% MSE (Group128), nhưng mỗi đơn vị MSE cắt làm tăng NLL/token gấp 5,1 lần (Group128) đến 16,9 lần (ACIQ) một đơn vị MSE tròn (§3.4). Dù vậy, tổng tác hại vẫn do làm tròn: ở Group128 P99,75, chỉ cắt tăng NLL 0,026/token, chỉ làm tròn 0,256 (E5, §8.1).
3. *Chi phí.* Mọi pha là O(N) thời gian và c·N byte bộ nhớ; c đếm từ mã khớp tracemalloc tới 0,01% (§4.1). Chỉ khớp các cỡ đã vượt L3, độ dốc thời gian là 1,004–1,116 (§4.1).
4. *Mạnh, yếu.* Theo nhóm thắng khi ngoại lai ≥ 8σ, tức 91% tensor Qwen. ACIQ chỉ thắng Group128 đối xứng khi ngoại lai nhỏ (4σ) mà dày (pG ≥ 2); Asym vẫn có MSE thấp hơn cả hai. Asym thắng 21/21 khối thật ở mọi G và 21/21 khối giữ lại ở INT4 (§8.1), nhưng thua lưới đối xứng khi nhóm đã nằm đúng trên lưới đó (§6). [Bảng quyết định trên khối](../results/a3/blocks_decision.csv)

## 2. Các phương án số học được so sánh

### 2.1 Cơ chế

Viết w cho trọng số gốc, x cho giá trị sau khi cắt, q cho mã và ŵ cho giá trị khôi phục. Với lưới đều có bước s và zero-point z, q = clip(round-even(x/s + z), qmin, qmax) và ŵ = s(q − z). Hai sai số có dấu là e꜀ = w − x và eᵣ = x − ŵ. Trên N trọng số, SSE tổng = SSE cắt + SSE tròn + 2Σe꜀eᵣ; mọi MSE chia cho cùng N. Khi hai biên nằm trên lưới, mỗi phần tử có ít nhất một sai số bằng 0, nên hạng chéo chỉ còn sai số làm tròn của số học hữu hạn. [Mã phân rã](../src/quantize.py)

| Phương án | Chọn biên và bước lượng tử |
| --- | --- |
| TV1 · MinMax | Toàn tensor, c = max abs(w), s = c/Q, z = 0, Q = 2^(b−1) − 1. Không cắt. |
| TV2 · ACIQ-Laplace | β = mean abs(w), c = min(uβ, max abs(w)), u giải u·e^u = 12Q² bằng chia đôi; s = c/Q, z = 0. |
| TV3 · Group128Asym | Mỗi nhóm: L = min(0, min w_g), U = max(0, max w_g), M = 2^b − 1, s = (U−L)/M, z = clip(round-even(−L/s), 0, M). Biên thực [−zs, (M−z)s]. |
| TV4 · Group128 | Mỗi nhóm: c_g = max abs(w_g), s_g = c_g/Q, z = 0. Ngoại lai chỉ giãn bước của nhóm chứa nó. |

ACIQ cực tiểu proxy 2β²e^(−c/β) + s²/12, nên nghiệm proxy có thể lệch cực tiểu đo trực tiếp. Nhóm lấy liên tiếp theo thứ tự flatten từng hàng, G = 128. INT4 đối xứng có 15 mức, bất đối xứng 16 mã; làm tròn z có thể dịch biên và gây cắt ngay tại P100. [Đối chiếu proxy](../results/a3/aciq_proxy.csv)

### 2.2 Cài đặt lấy từ đâu

| Phần | Hàm thư viện | Phiên bản |
| --- | --- | --- |
| Làm tròn, cắt, phân vị (CPU) | `numpy.rint` (half-even), `numpy.clip`, `numpy.quantile` (nội suy tuyến tính), tổng float64 | NumPy 2.5.4 |
| Cùng các phép trên GPU | `torch.round`, `torch.clamp`, `torch.quantile`; parity với NumPy được kiểm thử | PyTorch 2.15.0, CUDA 13.2 |
| Checkpoint, mô hình | `safetensors`, `AutoModelForCausalLM` (SDPA) | safetensors 0.8.0, transformers 4.57.6 |
| Nhóm tự viết | Phân rã SSE, chia đôi ACIQ, codec INT4, bootstrap ghép cặp, benchmark, hồi quy log–log | [src/](../src/sweep.py) |

Phiên bản GPU lấy từ [snapshot](../data/saved_runs/matrix/a3-final-20261206-232708/full/matrix.json); phiên bản CPU ghim trong [requirements.txt](../requirements.txt).

## 3. Độ chính xác: sai số đo được và nguồn gốc

### 3.1 Kết quả chính

![Kết quả chính: MSE cắt, tròn và tổng trên 21 khối liền kề](../results/a3/blocks_threshold_curves.png)

*Kết quả chính của đồ án. Trung vị MSE/σ² của từng nguồn trên 21 khối liền kề, dải là P10–P90 giữa các tensor; trục x là phần trăm abs(w) nằm trên ngưỡng (symlog), đường chấm là trung vị ngưỡng tối ưu p\*.*

<!-- table:blocks -->

Ở INT4, ngưỡng tối ưu nằm trong P98,5–P99,95 tùy tensor; tại đó làm tròn chiếm 89% MSE ở Group128 và 54% ở per-tensor. Ở INT8, trung vị p* là P99,999 và chỉ 5–19% tensor có p* = P100. Biên độ max/σ của khối từ 6 (v_proj) đến 52 (27.k_proj) giải thích độ trải p*. Với lưới bất đối xứng, p giữ khoảng trung tâm từ phân vị (1−p)/2 đến (1+p)/2 trong từng nhóm. [Đường từng khối](../results/a3/blocks_sweep.csv) · [Hình phụ trên fixture](../results/a3/threshold_curves.png)

Phép đo được kiểm bằng cận làm tròn của chính nó. Phần dư của đồng nhất SSE trên 2.208 hàng quét nhỏ hơn cận γ_(n+10) (u = 2⁻⁵³) ít nhất 3.700 lần. Mô hình khôi phục ŵ ở FP32 còn MSE đo ở FP64; trên 21 khối, chênh lệch nằm trong cận (2u₃₂ + u₃₂²)·abs(ŵ) ở mọi phần tử và MSE chỉ đổi tối đa 2·10⁻⁷ tương đối. Vì vậy MSE đo ở FP64 chính là MSE mô hình thấy.

<!-- table:bounds -->

### 3.2 Fixture gốc, ngoại lai và mã 0

<!-- table:methods -->

Trên fixture INT4, cực tiểu Group128 tại P99,75 giảm MSE 11,5% so với P100; đây là đặc thù của fixture, vì trung vị trên 21 khối là P99,5. Khi tăng biên độ ngoại lai, ACIQ chuyển sang cắt chi phối, còn hai phương án theo nhóm vẫn do làm tròn chi phối. Cột "tỉ lệ về mã 0" cho cơ chế của sai số tròn ở INT4 per-tensor: fixture có max/σ ≈ 7,5, bước MinMax s = max/7 gần bằng σ, nên 45,6% trọng số bị làm tròn về 0 (ACIQ 23,9%, Group128 22,2%, Asym 18,2%). Tensor thật có max/σ trung vị gần gấp đôi (§6.1), bước MinMax còn thô hơn; đó là cơ chế dẫn tới PPL 1,6·10⁷ ở §3.4. [Cực tiểu](../results/a3/threshold_minima.csv) · [Từng cấu hình](../results/a3/method_comparison.csv)

### 3.3 Định dạng và epsilon

FP16 có u = 2⁻¹¹, epsilon 2⁻¹⁰, giá trị hữu hạn lớn nhất 65504. BF16 có u = 2⁻⁸, epsilon 2⁻⁷ và 8 bit mũ như FP32, nên không tràn nhưng mất chữ số. Cận cho số chuẩn là u·abs(w); gần 0 thêm nửa bước số dưới chuẩn. Checkpoint gốc là BF16, và "FP32" trong đồ án là BF16 chuyển chính xác lên FP32. Vì vậy lưu BF16 khôi phục đúng từng bit (logits L2 = 0 ở §3.4). Trên fixture, FP16 đổi 1 giá trị và BF16 không đổi giá trị nào. Ca stress đưa một đầu vào vượt 65504: FP16 tràn đúng 1 lần, BF16 không tràn. Không có vi phạm cận nào. [Số đo và cận](../results/a3/float_storage.csv)

### 3.4 Đo trên toàn mô hình

<!-- table:model -->

Ma trận full chạy 11 cấu hình trên cùng A100 80GB PCIe, 62 tài liệu, 298.876 token, một đối chứng FP32 chung. Group128Asym có PPL thấp nhất ở INT4 (14,151) và INT8 (11,589). FP16 có logits L2 0,244 nhưng PPL không đổi. Lượt kiểm quy tắc k (§6.1) đo thêm sai số đầu ra trên 18.438 vị trí logit: Group128 INT4@P100 có L2 tương đối 0,146 và KL(FP32 ‖ lượng tử) 0,287 nat/vị trí. ΔNLL của nó (0,2247) khớp ma trận full trên một biến thể A100 khác. [Ma trận full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv)

**MSE trọng số không dự báo được PPL, vì mỗi đơn vị MSE cắt đắt hơn nhiều so với MSE tròn.** ACIQ INT8 có MSE thấp hơn MinMax INT8 khoảng 4 lần và chỉ cắt 0,0028% trọng số, nhưng NLL/token tăng 0,023 (CI 95% [0,018; 0,028]). Để đo từng nguồn, một lượt GPU riêng (cùng 62 tài liệu) dựng hai biến thể từ phép phân rã ở §2.1: chỉ cắt, ŵ = x, mang đúng e꜀; và chỉ làm tròn, ŵ = ŵ_đủ + e꜀, mang đúng eᵣ. Kiểm thử xác nhận SSE của hai biến thể bằng đúng SSE cắt và SSE tròn. Với k = ΔNLL/MSE, k_cắt/k_tròn là 16,9 [16,2; 17,6] ở ACIQ INT4, 11,1 [10,2; 12,1] ở ACIQ INT8, và 5,1 [4,7; 5,5] ở Group128 INT4. [Lượt GPU](../data/saved_runs/decompose/e2-20261207/full/decompose.json) · [Mã biến thể](../src/decompose.py)

<!-- table:sources -->

**Cơ chế, đo trên 21 khối.** Với đầu vào x ~ N(0, I), sai số đầu ra của lớp do cắt, E꜀·x, tương quan dương với tín hiệu W·x: trung vị +0,23 (ACIQ INT4, khoảng +0,08 đến +0,46) và +0,22 (Group128). Sai số do làm tròn không tương quan (trung vị trong ±0,012). Cắt luôn kéo trọng số lớn nhất về 0 nên co đầu ra theo đúng hướng tín hiệu; sai số tròn là nhiễu không dấu và triệt tiêu trong tích vô hướng. Đó là lý do k_cắt > k_tròn. Trong một lớp tuyến tính, hai nguồn cộng tính (tỉ số tương tác R = 0,999–1,001). Phần siêu cộng tính đo trên mô hình (ΔNLL đủ − tổng hai biến thể = +0,669 [0,648; 0,690] ở ACIQ INT4, chỉ +0,014 ở Group128 INT4) vì vậy sinh ra khi sai số lan qua nhiều lớp phi tuyến, không phải trong từng phép nhân ma trận. [Số đo](../results/a3/signal_correlation.csv)

<!-- table:signal -->

## 4. Độ phức tạp và chi phí

### 4.1 Chọn biên và lượng tử

MinMax đọc N phần tử; ACIQ đọc N rồi chia đôi K vòng, O(N + K); phương án theo nhóm quét N phần tử và tính ⌈N/G⌉ scale, O(N). Nhánh phân vị trong nhóm dùng introselect, O(G) trung bình mỗi nhóm. Bộ nhớ được đếm trước khi đo từ các mảng trung gian trong [src/ops.py](../src/ops.py). Pha chọn biên per-tensor chỉ giữ một bản abs(w) float64: c = 8 byte/trọng số. Lượng tử per-tensor giữ clipped, restored và ba mảng sai số float64 (40 B), mã int8 (1 B), mảng tạm abs(w) (8 B) và mặt nạ bool (1 B): c = 50. Group128 cộng thêm scale và mảng phân vị theo nhóm (49 + 16/G), Asym thêm zero-point (57 + 56/G). Hệ số góc của peak tracemalloc giữa hai cỡ lớn nhất khớp c lý thuyết tới 0,01%. Peak RSS toàn tiến trình có độ dốc thấp hơn (0,1–0,6) vì có nền cố định của Python và NumPy.

<!-- table:complexity -->

Benchmark đo trung vị 5 lần mỗi cỡ, trong tiến trình riêng, ở 9 cỡ từ 4.096 đến 4.194.304; dải lớn bắt đầu tại 262.144. CI độ dốc lấy lại các lần lặp của từng cỡ. Độ dốc đổi giữa các lần chạy vì máy bận, nên kết luận chỉ dựa trên lượt lớn đã lưu. Bộ làm việc của pha lượng tử (8 + c ≈ 58–65 byte/trọng số) vượt L2 (14 MiB) và L3 (18 MiB) ở N ≈ 224.000–330.000, ngay đầu dải lớn; pha chọn biên (16–24 byte/trọng số) chỉ vượt L3 ở N ≈ 0,8–1,2 triệu. Lượt lớn ([bench_large.py](../scripts/bench_large.py), 11 cỡ tới 16.777.216) cho thấy pha lượng tử chậm 1,39–1,96 lần ngoài L3, pha chọn biên không có bước tăng rõ (0,87–1,28 lần). Điểm đầu dải lớn (N = 262.144) còn nằm trong L3 với mọi phương án; khớp riêng các cỡ vượt hẳn L3 (4–6 điểm, R² 0,991–0,999) cho độ dốc 1,004–1,116, CI 95% chứa 1 ở 4/8 trường hợp. Ngoài bộ đệm độ dốc vẫn sát 1, nên bậc O(N) giữ nguyên; phần nhỉnh hơn 1 là chi phí đọc RAM, không phải do thuật toán. [Lượt lớn](../results/tv3/large/complexity_slopes.csv) · [Ngoài L3](../results/tv3/large/beyond_l3_slopes.csv) · [Mốc bộ đệm](../results/tv3/report_run/cache_levels.csv) · [Đồ thị](../results/tv3/ns_per_weight.png)

### 4.2 Giải lượng tử và nhân ma trận theo định dạng

Khôi phục về FP32 đọc payload và ghi 4N byte, O(N) cho mọi định dạng; khác nhau ở hằng số. INT4 phải tách hai mã mỗi byte rồi nhân scale theo nhóm; INT8 đổi kiểu rồi nhân scale; FP16/BF16 chỉ đổi kiểu. [Thời gian theo N](../results/tv3/report_run/dequant_cost.csv) · [Độ dốc](../results/tv3/report_run/dequant_slopes.csv)

Chi phí suy luận theo định dạng đo bằng một phép y = W·X cỡ projection thật trên CPU. FP16, BF16 và INT8 tốn 7,67, 10,23 và 10,46 lần FP32 vì phải khôi phục 12,6 triệu trọng số trước khi nhân; INT4 tốn 18,95 lần vì thêm bước tách mã. Phép nhân trực tiếp trên FP16 chậm 141,1 lần, vì NumPy nhân FP16 bằng vòng lặp chung, không qua BLAS. Các tỉ lệ này thuộc lượt đo đã lưu và thay đổi theo máy, theo tải. Sai số tương đối của y tăng từ 2·10⁻⁴ (FP16) lên 0,12 (INT4). Trên GPU, ma trận khôi phục về FP32 trước forward, nên forward của mọi biến thể gần như bằng nhau (0,52 s); chỉ thời gian khôi phục từ tệp khác nhau (1,03–1,60 s). [Mã đo](../src/complexity.py)

<!-- table:matmul -->

### 4.3 Byte lưu trữ và cỡ nhóm

Với N chia hết cho G, mã b bit và một scale FP32 mỗi nhóm tốn b + 32/G bit/trọng số; Group128Asym thêm 8/G cho zero-point uint8. Trên nhóm liền kề thật, MSE của Asym bằng 0,67–0,72 lần lưới đối xứng (trung vị theo G), thấp hơn ở cả 21 khối với mọi G. G = 32 → 512 làm MSE INT4 tăng khoảng 2,5 lần trong khi chỉ bớt 0,94 bit/trọng số. Asym G = 256 (4,16 bit) có MSE thấp hơn đối xứng G = 128 (4,25 bit). [Đồ thị](../results/a3/blocks_group_size_tradeoff.png) · [Từng khối](../results/a3/blocks_group_grids.csv)

<!-- table:group_grid -->

## 5. Ưu điểm và nhược điểm

### 5.1 Bảng đối chiếu

| Cơ chế | Ưu điểm đo được | Nhược điểm đo được |
| --- | --- | --- |
| MinMax toàn tensor | MSE cắt = 0; INT8 cho PPL 12,35, tốt hơn ACIQ INT8 (12,64) dù MSE cao hơn khoảng 4 lần. | INT4: 45,6% trọng số fixture về mã 0, PPL 1,6·10⁷. Ngoại lai ×10 làm MSE fixture tăng 10,4 lần. |
| ACIQ-Laplace | MSE fixture INT4 thấp hơn MinMax 3,3 lần; chọn biên O(N + K). | Cắt 0,0028% trọng số ở INT8 mà NLL/token tăng 0,023; mỗi đơn vị MSE cắt hại gấp 11–17 lần MSE tròn. |
| Group128Asym | MSE INT4 thấp hơn Group128 25–37% (trung vị 30%) trên 21/21 khối; PPL thấp nhất ở INT4 và INT8. | Thêm 8/G bit/trọng số; trên nhóm đã khớp lưới đối xứng (dịch tâm 0) MSE 1,687e−3 so với gần 0. |
| Group128 đối xứng | Ngoại lai ×10 chỉ làm MSE fixture tăng 56%; MSE cắt = 0. | Với ngoại lai 4σ và pG = 2, MSE cao hơn ACIQ 6,64e−4 (CI > 0). |

[Số đo fixture](../results/a3/method_comparison.csv) · [Ma trận full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [Dịch tâm](../results/a3/midpoint_shift.csv) · [Theo mật độ](../results/a3/outlier_reversal_summary.csv)

### 5.2 Số mã và dịch tâm

Thử hai lưới affine cùng hai đầu mút với 14 và 15 khoảng. Khi phần dư gần đều, MSE tròn tỉ lệ với s² nên dự báo tỉ lệ (14/15)². Trên mẫu 128 phần tử nằm đúng 15 mức đối xứng, lưới 14 khoảng có MSE 6,4e−33, còn lưới 15 khoảng có MSE 1,41e−3. Khi dịch tâm mẫu tới nửa khoảng, MSE của lưới đối xứng tăng từ gần 0 lên 9,57e−3, còn Group128Asym nằm trong 1,41e−3–1,69e−3. Lợi ích của mã thêm phụ thuộc vị trí trọng số so với lưới. Trên khối thật không nhóm nào nằm đúng lưới đối xứng, nên Asym luôn thắng (§4.3). [Đối chiếu lưới](../results/a3/midpoint_shift.csv)

## 6. Bảng quyết định và thí nghiệm nghịch

### 6.1 Bảng quyết định

<!-- table:decision -->

Áp lên 21 khối thật (max/σ và pG đo trên chính khối): đúng ở 18/18 khối ≥ 8σ. Ba v_proj (6,1–7,3σ, pG ≤ 0,06) rơi vào hàng "4σ, pG ≤ 0,5" nên bảng chọn Group128, nhưng Asym thắng cả ba vì nhóm thật lệch tâm (hàng đó dựng trên Laplace quanh 0). Không khối thật nào có pG ≥ 1 (lớn nhất 0,77); hai hàng ACIQ chỉ có bằng chứng tổng hợp. [Đặc tính](../results/a3/qwen_tensor_traits.csv) · [Từng khối](../results/a3/blocks_decision.csv)

**Luật hậu nghiệm (rút ra sau khi xem dữ liệu, sau E4).** Chọn Group128Asym nếu trung vị độ lệch tâm nhóm |max w + min w|/(max w − min w) ≥ 0,069, nếu không, dùng bảng. Ngưỡng là mức lớn nhất còn đúng 42/42 khối đã dùng (bảng: 23/42). Trên 21 khối lớp 7, 19, 26 trích sau đó: luật 21/21, bảng 7/21. Mọi khối mới lệch tâm 0,074–0,091, trên ngưỡng, nên nhánh bảng chưa được kiểm: thực chất luật là "luôn chọn Asym". [Luật](../results/a3/posthoc_rule_summary.csv) · [Từng khối](../results/a3/posthoc_rule.csv)

**Từ phát hiện đến quy tắc.** Chọn p cực tiểu k·MSE cắt + MSE tròn + MSE chéo trên từng khối, với k đo trên đúng lưới đó. Group128 INT4 (k = 5,1; siêu cộng tính chỉ +0,014): quy tắc dời trung vị p* từ P99,5 lên P99,9. Cả 21/21 khối nằm trong [P99,9; P99,99], ở cả hai đầu CI của k. Group128 INT8: k = 1,34 nên quy tắc trùng cực tiểu MSE, P99,999. ACIQ INT4 bị loại vì phần siêu cộng tính +0,669 lớn hơn cả tác hại riêng của làm tròn.

**Kiểm trên mô hình: quy tắc sai.** Lượt GPU riêng (62 tài liệu, FP32, P100 và P99,9 cùng lượt) cho ΔNLL(P99,9 − P100) = +0,0554 [0,0506; 0,0599]: PPL 15,32 so với 14,50, dù MSE trọng số thấp hơn. Với k = 5,1, quy tắc dự báo ngược lại. Đo tách E5 (§8.1): chỉ cắt ở P99,9 tốn ΔNLL 0,0038, chỉ làm tròn với bước của P99,9 tốn 0,270. Giả định lúc viết (k_tròn không đổi, nên k_cắt/k_tròn ≈ 81) là sai; tác hại trên mỗi đơn vị MSE tròn tăng khi bước nhỏ lại. Ở INT4, P100 vẫn là lựa chọn an toàn. [Lượt GPU](../data/saved_runs/decompose/krule-20261208/full/decompose.json) · [Tương phản](../results/a3/source_contrasts.csv) · [Quy tắc k](../results/a3/k_rule.csv)

### 6.2 Thí nghiệm nghịch

<!-- table:density -->

1. Group128 thắng ở mọi mức ngoại lai 8σ nhưng thua ACIQ khi ngoại lai 4σ mà dày (pG ≥ 2; điểm đổi hạng giữa pG = 0,5 và 2, 30 seed ghép cặp). Khi gần như nhóm nào cũng có ngoại lai, cắt rẻ hơn giãn bước.
2. Group128@P99,75 có MSE trọng số INT4 thấp hơn P100 7,2% nhưng PPL tệ hơn (15,66 so với 14,50): cực tiểu MSE không phải cực tiểu PPL.

[Từng seed](../results/a3/outlier_reversal_runs.csv) · [Hình](../results/a3/outlier_reversal.png)

## 7. Định lượng bất định

<!-- table:model_ci -->

Thống kê: ΣΔLᵢ/Σnᵢ (ΔLᵢ: NLL B trừ A ở tài liệu i; nᵢ: số token). Bootstrap percentile 95% lấy lại 62 ID theo cặp, 2.000 lượt. Độ phủ kiểm bằng plasmode trên 62 cặp thật của Group128 INT4 so với FP32; kịch bản cụm: mỗi tài liệu nhân m lần. [CI ghép cặp](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv)

<!-- table:coverage -->

| Giả định | Kiểm tra | Khi nào hỏng |
| --- | --- | --- |
| Tài liệu độc lập | Plasmode độc lập, 62 tài liệu: 93,4% | Tài liệu theo cụm: 81,6% (m = 2), 63,4% (m = 4) |
| Đủ số tài liệu | Gauss: 86,4% ở 8 tài liệu, 95,2% ở 62 | Dưới 16 tài liệu: < 92% |
| Lưới ngưỡng rời rạc | 16 ứng viên; CI per-tensor INT8 fixture [P99,975; P99,999] | p* giữa hai ứng viên: sai một bước lưới |
| Dữ liệu tổng hợp Laplace | Bảng quyết định: 18/21 khối khớp | Khối < 8σ lệch tâm; khối giữ lại chỉ 5/20 (E4) |
| Tác hại/MSE hằng theo ngưỡng | Lượt GPU P99,9 so với P100 | Hỏng: P99,9 thua (§8.1) |
| Một checkpoint, một miền | Chỉ Qwen3-1.7B, WikiText-2 | Chưa kiểm ở mô hình, miền khác |

CI p* Group128 INT4 suy biến về [P99,5; P99,5]: lưới rời rạc (kề P99,25, P99,75) và 57% khối có đúng p* này, nên mọi mẫu lấy lại cho cùng trung vị; CI bootstrap ở đây vô nghĩa. Bỏ từng lớp (7 khối): trung vị vẫn P99,5, phần tròn 88,5%–91,6%; per-tensor INT4 trong P99,25–P99,375, phần tròn 51,9%–57,8%. [Ngưỡng](../results/a3/threshold_uncertainty.csv) · [Theo seed](../results/a3/regime_runs.csv) · [Bỏ một lớp](../results/a3/blocks_leave_one_layer.csv)

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

### 8.1 Đối chiếu với tệp dự đoán

[du_doan.md](du_doan.md) ghi 14 dự đoán E4–E17 kèm điều kiện bác bỏ trước khi đo các khối giữ lại, nhưng thời điểm ghi chưa được xác minh (không có commit trước lượt đo); kiểm trên 21 khối chưa dùng (32 hàng giữa tensor, lớp 3, 15, 24), manifest chốt trước khi đo ([khối](../data/blocks_holdout/README.md) · [mã](../src/holdout.py) · [E11–E12](../results/tv3/report_run/timing_verdicts.csv)). Đúng 7, sai 7. E11, E12 (bấm giờ, lượt đo đã lưu) lặp 3 vòng, chỉ kết luận khi mọi vòng đồng ý.

<!-- table:predictions -->

**Vì sao sai.** E4, E14, E15 cùng một gốc: chúng dựng trên khối giữ đuôi của §3.1, còn khối giữa tensor chỉ có max/σ 4,66–10,5. *E4:* 15 khối dưới 8σ có pG ≤ 0,5 nên bảng chọn Group128, nhưng Asym thấp nhất ở cả 21 khối vì nhóm thật lệch tâm (§6.1). *E14:* không khối nào có p* INT8 ở P100 (P99,99–P99,999), nên điểm mới sát P100 không dời cực tiểu. *E15:* ở INT8 ngưỡng ACIQ chạm max abs(w) ở 16/21 khối, ACIQ trùng MinMax. *E6:* e꜀ᵀu > 0 ở mọi hàng, nhưng uᵀeᵣ > 0 chỉ ở 295/672: sai số tròn đổi dấu gần như ngẫu nhiên. *E5:* k gần như không đổi (5,28 và 4,77); thứ đổi theo ngưỡng là tác hại của sai số tròn (§6.1). *E13:* R_8/R_all = 0,991, 8 vị trí cuối không lệch. *E11:* sai ở cả 3 vòng, hiệu lạnh/ấm −0,030 đến −0,113: ở N = 65.536 không thấy bước bộ đệm. *E12* đúng: phần giải lượng tử 0,957–0,974 ở T = 1, còn 0,607–0,633 ở T = 128.

**E1–E3** (viết 07/12, trước khi chạy; [chấm](../results/a3/e1_e3_verdicts.csv)): đúng 19/22. Sai: độ trải p* Group128 INT4 giữa các khối, và E3: P99,75 làm PPL tăng 8,0% ở INT4 (đoán giảm), 2,7% ở INT8 (đoán < 0,1%).

### 8.2 Hạn chế và điều sẽ làm khác

- **Tác hại/MSE tròn không cố định** (§6.1, E5): phải đo ΔNLL tách cắt/tròn ở nhiều ngưỡng.
- **pG của 196 tensor chưa đo**; khối giữa (§8.1) khác khối §3.1.
- **Ngân sách 1/10** (156,7 s GPU): giữ FP32 và cùng tập con; 8 tài liệu chỉ phủ 86,4%. [Thời gian GPU](../results/gpu_runs.csv)
