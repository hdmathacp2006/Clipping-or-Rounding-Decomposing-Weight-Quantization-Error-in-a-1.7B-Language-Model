# A3 · Cắt biên hay làm tròn?

Nhóm 01 · Phương pháp số cho Khoa học Dữ liệu · Phân công ở [phan_cong.md](phan_cong.md)

## 1. Bài toán, dữ liệu và sự thật đối chứng

Giữ cố định checkpoint Qwen3-1.7B-Base và WikiText-2 raw test; biến độc lập là lưới lượng tử và cách chọn biên cắt. Dữ liệu CPU chính là 21 khối liền kề (lớp 0, 13, 27 × 7 phép chiếu, mỗi khối 32 hàng nguyên quanh hàng chứa max abs(w), lưu BF16 gốc). Fixture 8.192 trọng số (k_proj lớp đầu, cách 256) dùng cho ca kiểm tay và stress; phép đo cấp mô hình lượng tử 196 projection. Sự thật đối chứng: trọng số gốc cho sai số trọng số; forward FP32 trên cùng cửa sổ cho chất lượng mô hình (lặp lại FP32 cho chênh NLL bằng 0); kiểm thử có đáp số tính tay (NLL của logit đồng đều bằng ln V, phân rã 4 phần tử, Group128 hai nhóm với MSE tròn = 126/39200). [Khối](../data/blocks/README.md) · [Cấu hình](../config.yaml) · [Kiểm thử](../tests/test_numerics.py)

**Trả lời bốn câu hỏi của học phần.**

1. *Cơ chế.* Bốn phương án chỉ khác biên c và bước s: MinMax không cắt, ACIQ cắt theo nghiệm Laplace, Group128 đặt bước riêng mỗi 128 trọng số, Asym thêm zero-point (§2.1).
2. *Độ chính xác và nguồn sai số.* Phép tách đo đúng tới cận làm tròn float64 (phần dư ≤ 2,7·10⁻⁴ lần cận γ, §3.1). Tại cực tiểu INT4 trên 21 khối, làm tròn chiếm 89% MSE (Group128), nhưng mỗi đơn vị MSE cắt làm tăng NLL/token gấp 5,1 lần (Group128) đến 16,9 lần (ACIQ) một đơn vị MSE tròn (§3.4). Dù vậy, tổng tác hại vẫn do làm tròn: ở Group128 P99,75, chỉ cắt tăng NLL 0,026/token, chỉ làm tròn 0,256 (E5, §8.1).
3. *Chi phí.* Mọi pha là O(N) thời gian và c·N byte bộ nhớ; c đếm từ mã khớp tracemalloc, lệch nhiều nhất 0,014% (§4.1). Chỉ khớp các cỡ đã vượt L3, độ dốc thời gian là 1,004–1,116 (§4.1).
4. *Mạnh, yếu.* Asym có MSE thấp nhất ở 196/196 tensor Qwen, cả INT4 và INT8. Nó chỉ mất lợi thế ở INT8 khi độ lệch tâm của nhóm dưới khoảng 0,04, điều dự báo được từ công thức bước và đo thấy khi ép nhóm thật về gần tâm (§6.1). ACIQ chỉ thắng Group128 đối xứng khi ngoại lai nhỏ (4σ) mà dày (pG ≥ 2), trường hợp không tensor Qwen nào gặp.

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

### Ngưỡng tối ưu p* trên 21 khối liền kề giữ đuôi (3 lớp × 7 phép chiếu)

| Lưới | Trung vị p* | CI 95% trung vị (bootstrap tensor) | Khoảng p* | Phần tròn tại p* | Tensor có p* = P100 |
| --- | --- | --- | --- | --- | --- |
| Group128 INT4 | P99,5 | [P99,5; P99,5] | P99 – P99,95 | 89% | 0% |
| Group128Asym INT4 | P99,5 | [P99,5; P99,75] | P99,5 – P99,95 | 94% | 0% |
| Per-tensor INT4 | P99,25 | [P99; P99,5] | P98,5 – P99,5 | 54% | 0% |
| Group128 INT8 | P99,999 | [P99,999; P99,999] | P99,995 – P100 | 100% | 19% |
| Group128Asym INT8 | P99,999 | [P99,999; P99,999] | P99,995 – P100 | 99% | 10% |
| Per-tensor INT8 | P99,999 | [P99,995; P99,999] | P99,995 – P100 | 83% | 5% |

[Nguồn · a3/blocks_summary.csv](../results/a3/blocks_summary.csv)

Ở INT4, ngưỡng tối ưu nằm trong P98,5–P99,95 tùy tensor; tại đó làm tròn chiếm 89% MSE ở Group128 và 54% ở per-tensor. Ở INT8, trung vị p\* là P99,999 và chỉ 5–19% tensor có p\* = P100. Biên độ max/σ của khối từ 6 (v_proj) đến 52 (27.k_proj) giải thích độ trải p\*. Lưới 16 ngưỡng quá thưa để có CI, nên quét lại INT4 với bước 0,05 điểm phần trăm: trung vị p\* của Group128 là P99,55, CI 95% [P99,50; P99,65]; per-tensor P99,30 [P99,10; P99,45]; Asym P99,60 [P99,55; P99,65] ([lưới mịn](../results/a3/blocks_fine_summary.csv)). Với lưới bất đối xứng, p giữ khoảng trung tâm từ phân vị (1−p)/2 đến (1+p)/2 trong từng nhóm. [Đường từng khối](../results/a3/blocks_sweep.csv) · [Hình phụ trên fixture](../results/a3/threshold_curves.png)

Phép đo được kiểm bằng cận làm tròn của chính nó. Phần dư của đồng nhất SSE trên 2.208 hàng quét nhỏ hơn cận γ_(n+10) (u = 2⁻⁵³) ít nhất 3.700 lần. Mô hình khôi phục ŵ ở FP32 còn MSE đo ở FP64; trên 21 khối, chênh lệch nằm trong cận (2u₃₂ + u₃₂²)·abs(ŵ) ở mọi phần tử và MSE chỉ đổi tối đa 2·10⁻⁷ tương đối. Vì vậy MSE đo ở FP64 chính là MSE mô hình thấy.

### Cận sai số làm tròn của chính phép đo

| Kiểm tra | Số hàng | Cận | max (sai lệch / cận) | Vi phạm |
| --- | --- | --- | --- | --- |
| Đồng nhất SSE, fixture | 192 | γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r)) | 0.00027 | 0 |
| Đồng nhất SSE, blocks | 2016 | γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r)) | 3.3e-05 | 0 |
| Khôi phục FP32 so với FP64, 21 khối | 126 | (2u₃₂ + u₃₂²)·abs(ŵ) | 0.93 | 0 (ΔMSE tương đối ≤ 2e-07) |

[Nguồn · a3/identity_bound.csv](../results/a3/identity_bound.csv) · [fp32_dequant_bound.csv](../results/a3/fp32_dequant_bound.csv)

### 3.2 Fixture gốc, ngoại lai và mã 0

### Bốn cấu hình INT4 trên fixture

| Phương án | Mẫu | MSE cắt | MSE tròn | MSE tổng | Tỉ lệ về mã 0 |
| --- | --- | --- | --- | --- | --- |
| minmax | original | 0 | 0.000137 | 0.000137 | 45.6% |
| aciq_laplace | original | 8.57e-06 | 3.25e-05 | 4.11e-05 | 23.9% |
| group128_asym | original | 1.94e-07 | 2.06e-05 | 2.08e-05 | 18.2% |
| group128_quant | original | 0 | 3.27e-05 | 3.27e-05 | 22.2% |

[Nguồn · a3/method_comparison.csv](../results/a3/method_comparison.csv)

Trên fixture INT4, cực tiểu Group128 tại P99,75 giảm MSE 11,5% so với P100; đây là đặc thù của fixture, vì trung vị trên 21 khối là P99,5. Khi tăng biên độ ngoại lai, ACIQ chuyển sang cắt chi phối, còn hai phương án theo nhóm vẫn do làm tròn chi phối. Cột "tỉ lệ về mã 0" cho cơ chế của sai số tròn ở INT4 per-tensor: fixture có max/σ ≈ 7,5, bước MinMax s = max/7 gần bằng σ, nên 45,6% trọng số bị làm tròn về 0 (ACIQ 23,9%, Group128 22,2%, Asym 18,2%). Tensor thật có max/σ trung vị gần gấp đôi (§6.1), bước MinMax còn thô hơn; đó là cơ chế dẫn tới PPL 1,6·10⁷ ở §3.4. [Cực tiểu](../results/a3/threshold_minima.csv) · [Từng cấu hình](../results/a3/method_comparison.csv)

### 3.3 Định dạng và epsilon

FP16 có u = 2⁻¹¹, epsilon 2⁻¹⁰, giá trị hữu hạn lớn nhất 65504. BF16 có u = 2⁻⁸, epsilon 2⁻⁷ và 8 bit mũ như FP32, nên không tràn nhưng mất chữ số. Cận cho số chuẩn là u·abs(w); gần 0 thêm nửa bước số dưới chuẩn. Checkpoint gốc là BF16, và "FP32" trong đồ án là BF16 chuyển chính xác lên FP32. Vì vậy lưu BF16 khôi phục đúng từng bit (logits L2 = 0 ở §3.4). Trên fixture, FP16 đổi 1 giá trị và BF16 không đổi giá trị nào. Ca stress đưa một đầu vào vượt 65504: FP16 tràn đúng 1 lần, BF16 không tràn. Không có vi phạm cận nào. [Số đo và cận](../results/a3/float_storage.csv)

### 3.4 Đo trên toàn mô hình

### Chất lượng và chi phí lưu trữ cấp mô hình

| Cấu hình | PPL | MSE cắt | MSE tròn | Phần cắt / MSE | Trọng số bị cắt | Byte trọng số | Forward (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aciq_laplace_int4 | 85.689 | 2.9e-06 | 2.94e-05 | 9.0% | 0.1525% | 1949885435 | 0.5245 |
| aciq_laplace_int8 | 12.639 | 2.18e-07 | 3.77e-07 | 36.7% | 0.0028% | 2654529099 | 0.5246 |
| bfloat16_storage | 11.579 | — | — | — | — | 4063581558 | 0.5207 |
| float16_storage | 11.579 | — | — | — | — | 4063581241 | 0.5209 |
| fp32_reference | 11.579 | — | — | — | — | 6882415323 | 0.5213 |
| group128_asym_int4 | 14.151 | 1.17e-07 | 1.35e-05 | 0.9% | 0.9515% | 2004977043 | 0.5240 |
| group128_asym_int8 | 11.589 | 3.77e-10 | 4.69e-08 | 0.8% | 0.7849% | 2709620803 | 0.5251 |
| group128_quant_int4 | 14.497 | 0 | 1.92e-05 | 0.0% | 0.0000% | 1993944851 | 0.5236 |
| group128_quant_int8 | 11.629 | 0 | 5.83e-08 | 0.0% | 0.0000% | 2698588459 | 0.5253 |
| minmax_int4 | 1.6251e+07 | 0 | 0.000605 | 0.0% | 0.0000% | 1949883283 | 0.5206 |
| minmax_int8 | 12.352 | 0 | 2.36e-06 | 0.0% | 0.0000% | 2654527291 | 0.5237 |

[Nguồn · matrix/a3-final-20261206-232708/full/format_comparison.csv](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv)

Ma trận full chạy 11 cấu hình trên cùng A100 80GB PCIe, 62 tài liệu, 298.876 token, một đối chứng FP32 chung. Group128Asym có PPL thấp nhất ở INT4 (14,151) và INT8 (11,589). FP16 có logits L2 0,244 nhưng PPL không đổi. Lượt kiểm quy tắc k (§3.5) đo thêm sai số đầu ra trên 18.438 vị trí logit: Group128 INT4@P100 có L2 tương đối 0,146 và KL(FP32 ‖ lượng tử) 0,287 nat/vị trí. ΔNLL của nó (0,2247) khớp ma trận full trên một biến thể A100 khác. [Ma trận full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv)

**MSE trọng số không dự báo được PPL, vì mỗi đơn vị MSE cắt đắt hơn nhiều so với MSE tròn.** ACIQ INT8 có MSE thấp hơn MinMax INT8 khoảng 4 lần và chỉ cắt 0,0028% trọng số, nhưng NLL/token lại cao hơn MinMax 0,023 (CI 95% [0,018; 0,028]). Để đo từng nguồn, một lượt GPU riêng (cùng 62 tài liệu) dựng hai biến thể từ phép phân rã ở §2.1: chỉ cắt, ŵ = x, mang đúng e꜀; và chỉ làm tròn, ŵ = ŵ_đủ + e꜀, mang đúng eᵣ. Kiểm thử xác nhận SSE của hai biến thể bằng đúng SSE cắt và SSE tròn. Với k = ΔNLL/MSE, k_cắt/k_tròn là 16,9 [16,2; 17,6] ở ACIQ INT4, 11,1 [10,2; 12,1] ở ACIQ INT8, và 5,1 [4,7; 5,5] ở Group128 INT4. [Lượt GPU](../data/saved_runs/decompose/e2-20261207/full/decompose.json) · [Mã biến thể](../src/decompose.py)

### Tác hại đo trực tiếp: chỉ cắt và chỉ làm tròn (GPU, 62 tài liệu, CI 95% ghép cặp)

| Phương án | MSE chỉ cắt | ΔNLL/token chỉ cắt | MSE chỉ tròn | ΔNLL/token chỉ tròn | k_cắt / k_tròn |
| --- | --- | --- | --- | --- | --- |
| ACIQ INT4 | 2.9e-06 | +0.8328 [+0.8111; +0.8541] | 2.94e-05 | +0.4998 [+0.4807; +0.5186] | 16.9 [16.2; 17.6] |
| ACIQ INT8 | 2.18e-07 | +0.0703 [+0.0671; +0.0734] | 3.77e-07 | +0.0109 [+0.0101; +0.0118] | 11.1 [10.2; 12.1] |
| Group128@P99,75 INT4 | 3.39e-07 | +0.0261 [+0.0240; +0.0281] | 1.74e-05 | +0.2616 [+0.2535; +0.2700] | 5.12 [4.7; 5.55] |
| Group128@P99,75 INT8 | 3.39e-07 | +0.0261 [+0.0240; +0.0281] | 5.3e-08 | +0.0030 [+0.0026; +0.0035] | 1.34 [1.13; 1.6] |

[Nguồn · a3/source_harm.csv](../results/a3/source_harm.csv)

**Vì sao cắt đắt hơn.** Cắt luôn kéo trọng số lớn nhất về 0, nên sai số đầu ra E꜀·x cùng hướng với tín hiệu: với x ~ N(0, I) trên 21 khối, tương quan trung vị +0,23 (ACIQ INT4) và +0,22 (Group128), còn của sai số tròn nằm trong ±0,012 ([số đo](../results/a3/signal_correlation.csv)). Đầu vào thật nói thêm một điều: đo Σ‖E·x‖² bằng ma trận Gram của đầu vào từng lớp trên cả 196 tensor, mỗi đơn vị MSE cắt gây sai số đầu ra gấp 2,33 lần (ACIQ, trung vị) và 1,56 lần (Group128 P99,75) một đơn vị MSE tròn ([từng lớp](../results/a3/mechanism_k_output.csv)). Con số này nhỏ hơn hẳn 16,9 và 5,1 của cả mô hình, nên độ lớn sai số ở từng lớp chỉ giải thích một phần; phần còn lại chỉ hiện ra khi chạy cả mô hình. Tính cộng cũng vậy: trong một lớp hai nguồn cộng tính (R = 0,999–1,001), nhưng trên mô hình ACIQ INT4 siêu cộng tính +0,669 [0,648; 0,690].

### 3.5 Cực tiểu MSE không phải cực tiểu của mô hình

### Group128 INT4 theo ngưỡng trên toàn mô hình (GPU, 62 tài liệu, CI 95% ghép cặp)

| Ngưỡng | MSE trọng số (×10⁻⁵) | PPL | ΔNLL/token so với FP32 |
| --- | --- | --- | --- |
| P99 | 1,742 | 119,79 | 2,3365 [2,2375; 2,4389] |
| P99,5 | 1,721 | 18,59 | 0,4736 [0,4627; 0,4840] |
| P99,75 | 1,777 | 15,66 | 0,3020 [0,2936; 0,3104] |
| P99,9 | 1,850 | 15,32 | 0,2802 [0,2706; 0,2902] |
| P99,95 | 1,881 | 14,92 | 0,2533 [0,2444; 0,2623] |
| P100 | 1,915 | 14,50 | 0,2247 [0,2160; 0,2334] |

[Nguồn · a3/mechanism_variants.csv](../results/a3/mechanism_variants.csv)

MSE trọng số giảm đều từ P100 xuống P99,5, còn ΔNLL thấp nhất ở P100 và tăng ở mọi ngưỡng thấp hơn. Ở P99, chỉ cắt đã tốn ΔNLL 1,972 trong tổng 2,336. Nhân trọng số cho MSE cắt cũng không cứu được luật: với k = 5,1 đo ở §3.4, cực tiểu k·MSE cắt + MSE tròn dời từ P99,5 lên P99,9, nhưng ΔNLL(P99,9) − ΔNLL(P100) = G = +0,0554 [0,0506; 0,0599]. Chỉ cắt ở P99,9 tốn 0,0038 (E5), nên G đến từ sai số tròn, dù MSE tròn ở P99,9 còn thấp hơn.

**G nằm ở đâu.** Bật P99,9 ở từng phép chiếu một: riêng `down_proj` gây 63% của G, và bảy phép chiếu cộng lại được 95%. Bật ở từng lớp của `down_proj`: riêng lớp 27, lớp cuối, gây ΔNLL 0,025, tức 45% của G; 27 lớp còn lại cộng lại chỉ 0,008 ([từng lớp](../results/a3/mechanism_local_layers.csv)). Đầu ra của lớp 27 vào thẳng chuẩn hóa cuối và logits, không còn lớp nào phía sau.

**Ba cách giải thích bị bác bỏ.** (1) *Nhiễu làm tròn ngẫu nhiên:* xáo chính các ngưỡng P99,9 giữa các nhóm của cùng tensor giữ nguyên phân phối bước mà chỉ còn 28% của G. Mới có 4 lượt xáo nên độ lệch chuẩn 0,008 của chúng rất thô (CI 95% [0,004; 0,028]), nhưng G vẫn vượt khoảng dự đoán cho một lượt xáo nữa (t = 4,7 với 3 bậc tự do, p = 0,009, giả định chuẩn). Vậy điều quan trọng là *nhóm nào* nhận bước nhỏ hơn. (2) *Mất trọng số lớn nhất:* khôi phục đúng trọng số này trong mọi nhóm chỉ lấy lại 18%. (3) *Sai số đầu ra lớn hơn:* trung bình 196 lớp, sai số đầu ra ở P99,9 còn thấp hơn P100 (0,0134 so với 0,0138). Ở lớp 2, sai số đầu ra của `down_proj` tăng 9,3 lần nhưng lớp này chỉ gây 3,6% khoảng chênh của `down_proj`.

**Còn chưa giải thích được:** vì sao lớp 27 nhạy như vậy. Ngay sai số đầu ra của chính lớp này cũng xếp hạng kém ΔNLL của 17 biến thể (Spearman 0,37; [so các thước đo](../results/a3/mechanism_predictors.csv)). Độ lớn sai số không đủ, hướng của sai số so với logits có thể mới là yếu tố quyết định; đồ án chưa đo điều đó.

### Khoảng chênh ΔNLL so với P100 đến từ đâu (Group128 INT4)

| Biến thể | MSE (×10⁻⁵) | ΔNLL − ΔNLL(P100), CI 95% | Phần của G |
| --- | --- | --- | --- |
| P99,9 ở mọi nơi (G) | 1,850 | +0,0554 [+0,0506; +0,0599] | 100% |
| P99,9, giữ đúng trọng số lớn nhất mỗi nhóm | 1,845 | +0,0456 [+0,0405; +0,0502] | 82% |
| P99,9 chỉ ở down_proj | 1,898 | +0,0348 [+0,0313; +0,0385] | 63% |
| P99,9 trừ down_proj | 1,867 | +0,0161 [+0,0135; +0,0189] | 29% |
| P99,9 chỉ ở down_proj lớp 27 | 1,915 | +0,0251 [+0,0226; +0,0278] | 45% |
| P99,9 chỉ ở down_proj lớp 6 | 1,915 | +0,0020 [+0,0016; +0,0023] | 4% |
| P99,9 trừ down_proj lớp 2 | 1,851 | +0,0527 [+0,0480; +0,0571] | 95% |
| Bước P100 × 0,98 … 1,02 (6 lượt, min … max) | 1,841 … 1,997 | +0,0025 … +0,0201 | 5–36% |
| Xáo ngưỡng giữa các nhóm (4 seed, min … max) | 1,860 | +0,0079 … +0,0261 | 14–47% |

[Nguồn · a3/mechanism_variants.csv](../results/a3/mechanism_variants.csv)

## 4. Độ phức tạp và chi phí

### 4.1 Chọn biên và lượng tử

MinMax đọc N phần tử; ACIQ đọc N rồi chia đôi K vòng, O(N + K); phương án theo nhóm quét N phần tử và tính ⌈N/G⌉ scale, O(N). Nhánh phân vị trong nhóm dùng introselect, O(G) trung bình mỗi nhóm. Bộ nhớ được đếm trước khi đo từ các mảng trung gian trong [src/ops.py](../src/ops.py). Pha chọn biên per-tensor chỉ giữ một bản abs(w) float64: c = 8 byte/trọng số. Lượng tử per-tensor giữ clipped, restored và ba mảng sai số float64 (40 B), mã int8 (1 B), mảng tạm abs(w) (8 B) và mặt nạ bool (1 B): c = 50. Group128 cộng thêm scale và mảng phân vị theo nhóm (49 + 16/G), Asym thêm zero-point (57 + 56/G). Hệ số góc của peak tracemalloc giữa hai cỡ lớn nhất lệch c lý thuyết nhiều nhất 0,014%. Peak RSS toàn tiến trình có độ dốc thấp hơn (0,1–0,6) vì có nền cố định của Python và NumPy.

### Thời gian, bộ nhớ và bộ đệm theo N (độ dốc toàn dải / dải lớn, CI 95% bootstrap lần lặp)

| Phương án | Pha | Bậc thời gian | Độ dốc thời gian | Độ dốc cấp phát | c lý thuyết / đo (B/trọng số) | N vượt L3 | ns/trọng số trong L2 / ngoài L3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| minmax | select | O(N) | 1.15 / 0.99 [0.97; 1.03] | 1.000 | 8.00 / 8.00 | 1,179,648 | 3.53 / 3.87 |
| minmax | quantize | O(N) | 1.24 / 0.97 [0.90; 1.02] | 1.000 | 50.00 / 50.00 | 325,420 | 42 / 65 |
| aciq_laplace | select | O(N + K) | 0.93 / 1.02 [0.94; 1.13] | 1.000 | 8.00 / 8.00 | 1,179,648 | 3.92 / 4.19 |
| aciq_laplace | quantize | O(N) | 1.15 / 0.93 [0.88; 1.03] | 1.000 | 50.00 / 50.00 | 325,420 | 39.8 / 53.8 |
| group128_asym | select | O(N) | 0.86 / 1.03 [0.99; 1.13] | 1.000 | 8.31 / 8.31 | 1,157,049 | 6.04 / 5.97 |
| group128_asym | quantize | O(N) | 1.00 / 1.03 [0.97; 1.10] | 1.000 | 57.44 / 57.45 | 288,434 | 75.7 / 66.6 |
| group128_quant | select | O(N) | 0.92 / 1.04 [0.96; 1.16] | 1.000 | 16.06 / 16.06 | 784,389 | 8.71 / 6.26 |
| group128_quant | quantize | O(N) | 1.09 / 0.99 [0.92; 1.04] | 1.000 | 49.12 / 49.12 | 330,405 | 43.6 / 50.4 |

[Nguồn · tv3/report_run/complexity_slopes.csv](../results/tv3/report_run/complexity_slopes.csv) · [memory_constant.csv](../results/tv3/report_run/memory_constant.csv) · [cache_levels.csv](../results/tv3/report_run/cache_levels.csv) · [complexity_summary.csv](../results/tv3/report_run/complexity_summary.csv)

Benchmark đo trung vị 5 lần mỗi cỡ, trong tiến trình riêng, ở 9 cỡ từ 4.096 đến 4.194.304; dải lớn bắt đầu tại 262.144. CI độ dốc lấy lại các lần lặp của từng cỡ. Độ dốc đổi giữa các lần chạy vì máy bận, nên kết luận chỉ dựa trên lượt lớn đã lưu. Bộ làm việc của pha lượng tử (8 + c ≈ 58–65 byte/trọng số) vượt L2 (14 MiB) và L3 (18 MiB) ở N ≈ 224.000–330.000, ngay đầu dải lớn; pha chọn biên (16–24 byte/trọng số) chỉ vượt L3 ở N ≈ 0,8–1,2 triệu. Lượt lớn ([bench_large.py](../scripts/bench_large.py), 11 cỡ tới 16.777.216) cho thấy pha lượng tử chậm 1,39–1,96 lần ngoài L3, pha chọn biên không có bước tăng rõ (0,87–1,28 lần). Điểm đầu dải lớn (N = 262.144) còn nằm trong L3 với mọi phương án; khớp riêng các cỡ vượt hẳn L3 (4–6 điểm, R² 0,991–0,999) cho độ dốc 1,004–1,116, CI 95% chứa 1 ở 4/8 trường hợp. Bậc O(N) vì vậy giữ nguyên. Phần nhỉnh hơn 1 có phải do RAM không? Đối chứng chỉ chép mảng, không tính gì, đo cùng phiên trên một máy khác (Core Ultra 7 155H), cho độ dốc 1,120 [1,077; 1,188] khi cấp phát mới và 1,068 [1,008; 1,181] khi dùng lại mảng; pha lượng tử của MinMax và ACIQ trong phiên đó là 1,107 và 1,123. Riêng bộ nhớ đã tạo được độ lệch cỡ này. Group128 trong cùng phiên lại cho 0,817, nên độ lệch cỡ ±0,2 quanh 1 phản ánh trạng thái máy, không phải thuật toán ([đối chứng](../results/tv3/report_run/copy_slopes.csv)). [Lượt lớn](../results/tv3/large/complexity_slopes.csv) · [Ngoài L3](../results/tv3/large/beyond_l3_slopes.csv) · [Mốc bộ đệm](../results/tv3/report_run/cache_levels.csv) · [Đồ thị](../results/tv3/ns_per_weight.png)

### 4.2 Giải lượng tử và nhân ma trận theo định dạng

Khôi phục về FP32 đọc payload và ghi 4N byte, O(N) cho mọi định dạng; khác nhau ở hằng số. INT4 phải tách hai mã mỗi byte rồi nhân scale theo nhóm; INT8 đổi kiểu rồi nhân scale; FP16/BF16 chỉ đổi kiểu. [Thời gian theo N](../results/tv3/report_run/dequant_cost.csv) · [Độ dốc](../results/tv3/report_run/dequant_slopes.csv)

Chi phí suy luận theo định dạng đo bằng một phép y = W·X cỡ projection thật trên CPU. FP16, BF16 và INT8 tốn 7,67, 10,23 và 10,46 lần FP32 vì phải khôi phục 12,6 triệu trọng số trước khi nhân; INT4 tốn 18,95 lần vì thêm bước tách mã. Phép nhân trực tiếp trên FP16 chậm 141,1 lần, vì NumPy nhân FP16 bằng vòng lặp chung, không qua BLAS. Các tỉ lệ này thuộc lượt đo đã lưu và thay đổi theo máy, theo tải. Sai số tương đối của y tăng từ 2·10⁻⁴ (FP16) lên 0,12 (INT4). Trên GPU, ma trận khôi phục về FP32 trước forward, nên forward của mọi biến thể gần như bằng nhau (0,52 s); chỉ thời gian khôi phục từ tệp khác nhau (1,03–1,60 s). [Mã đo](../src/complexity.py)

### Nhân ma trận y = W·X, W 6144×2048, theo định dạng lưu (CPU, 16 token; shape nhỏ hơn: xem CSV)

| Định dạng | MiB lưu | ms | × FP32 | Sai số tương đối của y |
| --- | --- | --- | --- | --- |
| float32 | 48.0 | 4.75 | 1 | 0 |
| float16_native | 24.0 | 669 | 141 | 0.00036 |
| float16 | 24.0 | 36.4 | 7.67 | 0.00021 |
| bfloat16 | 24.0 | 48.6 | 10.2 | 0.0017 |
| int8_group | 12.4 | 49.6 | 10.5 | 0.0064 |
| int4_group | 6.4 | 89.9 | 18.9 | 0.12 |
| int4_group_blockwise | 6.4 | 103 | 21.7 | 0.12 |

[Nguồn · tv3/report_run/matmul_cost.csv](../results/tv3/report_run/matmul_cost.csv)

### 4.3 Byte lưu trữ và cỡ nhóm

Với N chia hết cho G, mã b bit và một scale FP32 mỗi nhóm tốn b + 32/G bit/trọng số; Group128Asym thêm 8/G cho zero-point uint8. Trên nhóm liền kề thật, MSE của Asym bằng 0,67–0,72 lần lưới đối xứng (trung vị theo G), thấp hơn ở cả 21 khối với mọi G. G = 32 → 512 làm MSE INT4 tăng khoảng 2,5 lần trong khi chỉ bớt 0,94 bit/trọng số. Zero-point còn làm giải lượng tử INT4 chậm 1,24 lần [1,12; 1,28] ([số đo](../results/tv3/report_run/decode_cost.csv)). Asym G = 256 (4,16 bit) có MSE thấp hơn đối xứng G = 128 (4,25 bit). [Đồ thị](../results/a3/blocks_group_size_tradeoff.png) · [Từng khối](../results/a3/blocks_group_grids.csv)

### Cỡ nhóm G trên khối liền kề, INT4: đối xứng và bất đối xứng (trung vị 21 khối; INT8: xem CSV)

| Bit | G | Bit/trọng số sym / asym | MSE/σ² sym | MSE/σ² asym | Asym/Sym | Khối Asym tốt hơn |
| --- | --- | --- | --- | --- | --- | --- |
| INT4 | 32 | 5 / 5.25 | 0.0102 | 0.00684 | 0.671 | 100% |
| INT4 | 64 | 4.5 / 4.62 | 0.0129 | 0.00889 | 0.689 | 100% |
| INT4 | 128 | 4.25 / 4.31 | 0.0161 | 0.0113 | 0.695 | 100% |
| INT4 | 256 | 4.12 / 4.16 | 0.0199 | 0.0141 | 0.705 | 100% |
| INT4 | 512 | 4.06 / 4.08 | 0.0258 | 0.0175 | 0.718 | 100% |

[Nguồn · a3/blocks_group_grid_summary.csv](../results/a3/blocks_group_grid_summary.csv)

## 5. Ưu điểm và nhược điểm

### 5.1 Bảng đối chiếu

| Cơ chế | Ưu điểm đo được | Nhược điểm đo được |
| --- | --- | --- |
| MinMax toàn tensor | MSE cắt = 0; INT8 cho PPL 12,35, tốt hơn ACIQ INT8 (12,64) dù MSE cao hơn khoảng 4 lần. | INT4: 45,6% trọng số fixture về mã 0, PPL 1,6·10⁷. Ngoại lai ×10 làm MSE fixture tăng 10,4 lần. |
| ACIQ-Laplace | MSE fixture INT4 thấp hơn MinMax 3,3 lần; chọn biên O(N + K). | Cắt 0,0028% trọng số ở INT8 mà NLL/token cao hơn MinMax 0,023; mỗi đơn vị MSE cắt hại gấp 11–17 lần MSE tròn. |
| Group128Asym | MSE INT4 thấp hơn Group128 25–37% (trung vị 30%) trên 21/21 khối; PPL thấp nhất ở INT4 và INT8. | Thêm 0,0625 bit/trọng số, giải lượng tử INT4 chậm 1,24 lần; INT8 với nhóm cân tâm (d = 0): MSE cao hơn đối xứng 4,0%. |
| Group128 đối xứng | Ngoại lai ×10 chỉ làm MSE fixture tăng 56%; MSE cắt = 0. | Với ngoại lai 4σ và pG = 2, MSE cao hơn ACIQ 6,64e−4 (CI > 0). |

[Số đo fixture](../results/a3/method_comparison.csv) · [Ma trận full](../results/matrix/a3-final-20261206-232708/full/format_comparison.csv) · [Dịch tâm](../results/a3/midpoint_shift.csv) · [Theo mật độ](../results/a3/outlier_reversal_summary.csv)

### 5.2 Số mã và dịch tâm

Thử hai lưới affine cùng hai đầu mút với 14 và 15 khoảng. Khi phần dư gần đều, MSE tròn tỉ lệ với s² nên dự báo tỉ lệ (14/15)². Trên mẫu 128 phần tử nằm đúng 15 mức đối xứng, lưới 14 khoảng có MSE 6,4e−33, còn lưới 15 khoảng có MSE 1,41e−3. Khi dịch tâm mẫu tới nửa khoảng, MSE của lưới đối xứng tăng từ gần 0 lên 9,57e−3, còn Group128Asym nằm trong 1,37e−3–1,69e−3. Lợi ích của mã thêm phụ thuộc vị trí trọng số so với lưới. Đây là ca dựng tay; §6.2 làm lại trên nhóm thật. [Đối chiếu lưới](../results/a3/midpoint_shift.csv)

## 6. Bảng quyết định và thí nghiệm nghịch

### 6.1 Bảng quyết định

**Đặc tính quyết định.** Độ lệch tâm của nhóm là d = |max w + min w|/(max w − min w), lấy trung vị trên các nhóm của tensor. Bước đối xứng là max|w|/Q, bước bất đối xứng là (max w − min w)/(2^b − 1), và MSE tròn tỉ lệ với bình phương bước, nên MSE Asym/đối xứng ≈ (2Q/((2^b − 1)(1 + d)))². Zero-point tốn 8/G = 0,0625 bit, tương đương MSE nhân 0,917 (6,02 dB mỗi bit). Vì vậy Asym đáng dùng khi tỉ số dưới 0,917: ở INT8 là d > 0,040, ở INT4 là mọi d.

### Bảng quyết định: đo d và pG trên trọng số, rồi chọn

| Đặc tính đo được | Chọn | Bằng chứng | Giá phải trả |
| --- | --- | --- | --- |
| INT8, d ≥ 0,04 | Group128Asym | 196/196 tensor Qwen: MSE Asym/đối xứng 0,76–0,84; điểm đổi đo được: 1/21 khối ở d = 0,04, 21/21 ở d = 0,05 | +0,0625 bit/trọng số; giải lượng tử INT4 chậm 1,24 lần [1,12; 1,28] |
| INT8, d < 0,04 | Group128 đối xứng | Khối thật ép d = 0: Asym/đối xứng 1,04, Asym đáng thêm bit ở 0/21 khối | Mất phần lợi của Asym nếu đo sai d |
| INT4, d ≥ 0,01 | Group128Asym | 196/196 tensor: MSE Asym/đối xứng 0,67–0,73; ép d = 0,01: 21/21 khối, d = 0: 13/21 | Như hàng đầu |
| INT4 theo nhóm, chọn ngưỡng cho mô hình | P100 (không cắt) | ΔNLL thấp nhất trong 6 ngưỡng; ngưỡng gần nhất, P99,95, thêm +0,029 [0,026; 0,031] | MSE trọng số cao hơn |
| INT8, chỉ được một scale mỗi tensor | MinMax | ΔNLL ACIQ − MinMax +0,023 [0,018; 0,028] | MSE cao hơn khoảng 4 lần |
| Cấm zero-point, ngoại lai 4σ, pG ≤ 0,5 (tổng hợp) | Group128 | Δ MSE Group − ACIQ −0,00072 [−0,0011; −0,00031] | +0,25 bit/trọng số so với ACIQ |
| Cấm zero-point, ngoại lai 4σ, pG = 1 (tổng hợp) | Chưa phân biệt | Δ MSE Group − ACIQ −0,00014 [−0,00046; 0,00019] | — |
| Cấm zero-point, ngoại lai 4σ, pG ≥ 2 (tổng hợp) | ACIQ | Δ MSE Group − ACIQ 0,00066 [0,00039; 0,00095] | Có MSE cắt |

[Nguồn · a3/tensor_decision.csv](../results/a3/tensor_decision.csv) · [switch_summary.csv](../results/a3/switch_summary.csv) · [mechanism_variants.csv](../results/a3/mechanism_variants.csv) · [outlier_reversal_summary.csv](../results/a3/outlier_reversal_summary.csv)

**Kiểm trên 196 tensor đầy đủ** (133 tensor thuộc 19 lớp chưa dùng để dựng luật nào): d trung vị nằm trong 0,075–0,101, công thức sai trung bình 4,3% ở INT4 và dự báo đúng bên thắng trong 392/392 trường hợp. Bảng cũ của nhóm, chỉ dựa trên max/σ và pG, chọn sai 13/196 tensor ở mỗi mức bit, có khi mất tới 39,6% MSE, vì nó dựng trên dữ liệu Laplace đối xứng quanh 0 và không đo d. Không tensor nào có pG ≥ 1 (lớn nhất 0,75), nên ba hàng cuối chỉ có bằng chứng tổng hợp. [Từng tensor](../results/a3/tensor_decision.csv) · [So các luật](../results/a3/tensor_decision_summary.csv)

### 6.2 Thí nghiệm nghịch

**Làm Asym thua.** Mọi tensor thật đều có d trên điểm đổi, nên phải ép: lấy 1.024 nhóm thật mỗi khối, giữ nguyên phía chứa trọng số lớn nhất, co phía kia để d nhận đúng giá trị định trước. Ở INT8, số khối mà Asym đáng thêm bit nhảy từ 1/21 lên 21/21 giữa d = 0,04 và 0,05, đúng chỗ công thức dự báo. Tại d = 0 đo được 1,040 thay vì 0,992 như công thức: làm tròn zero-point dịch lưới khỏi hai đầu mút, công thức bỏ qua việc này.

### Thí nghiệm nghịch: MSE Asym/đối xứng khi ép độ lệch tâm d trên nhóm thật (trung vị [min; max] 21 khối)

| d | INT4 dự báo | INT4 đo | Đáng thêm bit | INT8 dự báo | INT8 đo | Đáng thêm bit |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0,871 | 0,914 [0,904; 0,953] | 13/21 | 0,992 | 1,040 [1,027; 1,063] | 0/21 |
| 0,02 | 0,837 | 0,848 [0,842; 0,863] | 21/21 | 0,954 | 0,953 [0,941; 0,970] | 0/21 |
| 0,04 | 0,805 | 0,794 [0,777; 0,807] | 21/21 | 0,917 | 0,939 [0,916; 0,970] | 1/21 |
| 0,05 | 0,790 | 0,785 [0,763; 0,798] | 21/21 | 0,900 | 0,903 [0,871; 0,917] | 21/21 |
| 0,1 | 0,720 | 0,726 [0,714; 0,736] | 21/21 | 0,820 | 0,828 [0,792; 0,846] | 21/21 |

[Nguồn · a3/switch_summary.csv](../results/a3/switch_summary.csv)

**Làm Group128 thua ACIQ.** Trên dữ liệu tổng hợp INT4, Group128 thắng ở mọi mật độ ngoại lai 8σ nhưng thua khi ngoại lai 4σ mà dày (pG ≥ 2; 30 seed ghép cặp). Khi gần như nhóm nào cũng có ngoại lai, giãn bước cho mọi nhóm đắt hơn cắt. Lặp lại với 10 bộ 30 seed khác: bên thắng không lần nào đảo, nhưng ở hai điểm sát điểm đổi (pG = 0,5 và pG = 2) CI chứa 0 trong 2/10 lần, nên vùng chưa phân biệt rộng hơn một điểm pG = 1 ([lặp lại](../results/a3/seed_check.csv)). [Từng seed](../results/a3/outlier_reversal_runs.csv) · [Hình](../results/a3/outlier_reversal.png)

**Làm luật cực tiểu MSE thua.** Luật chọn ngưỡng theo MSE, kể cả khi nhân trọng số k, đã thua trên mô hình ở P99,9 (§3.5).

## 7. Định lượng bất định

### CI ghép cặp theo tài liệu

| A | B | Số tài liệu | Δ NLL/token (B − A) | CI 95% |
| --- | --- | --- | --- | --- |
| fp32_reference | group128_asym_int4 | 62 | +0.20057 | [+0.19326; +0.20765] |
| fp32_reference | group128_quant_int4 | 62 | +0.22473 | [+0.21605; +0.23339] |
| fp32_reference | group128_quant_int8 | 62 | +0.00426 | [+0.00386; +0.00473] |
| aciq_laplace_int4 | group128_quant_int4 | 62 | -1.77677 | [-1.81276; -1.73947] |
| group128_asym_int4 | group128_quant_int4 | 62 | +0.02416 | [+0.01752; +0.03040] |
| aciq_laplace_int8 | minmax_int8 | 62 | -0.02302 | [-0.02789; -0.01822] |
| float16_storage | bfloat16_storage | 62 | -0.00000 | [-0.00000; +0.00000] |

[Nguồn · matrix/a3-final-20261206-232708/full/paired_ci.csv](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv)

Thống kê: ΣΔLᵢ/Σnᵢ (ΔLᵢ: NLL B trừ A ở tài liệu i; nᵢ: số token). Bootstrap percentile 95% lấy lại 62 ID theo cặp, 2.000 lượt. Độ phủ kiểm bằng plasmode trên 62 cặp thật của Group128 INT4 so với FP32; kịch bản cụm: mỗi tài liệu nhân m lần. **Các CI trên giả định tài liệu độc lập.** Nếu tài liệu đi theo cụm m = 4, bề rộng đúng phải gấp √m = 2 lần. Mọi cặp trong bảng, trừ FP16–BF16, vẫn giữ dấu: ở cặp sát nhất, Asym và Group128 INT4, hiệu lớn gấp 3,6 lần khoảng cách tới cận gần 0. Riêng Asym INT8 so với FP32 (+0,0008) thì nằm ngay ranh giới: tỉ số 1,96. [CI ghép cặp](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv)

### Độ phủ thực của CI 95% bootstrap tài liệu

| Kịch bản | Số tài liệu | Cỡ cụm m | Độ phủ | Wilson 95% |
| --- | --- | --- | --- | --- |
| Gauss tổng hợp | 8 | 1 | 86.4% | [84.1%; 88.4%] |
| Gauss tổng hợp | 62 | 1 | 95.2% | [93.7%; 96.4%] |
| Plasmode độc lập | 8 | 1 | 87.6% | [85.4%; 89.5%] |
| Plasmode độc lập | 16 | 1 | 88.5% | [86.4%; 90.3%] |
| Plasmode độc lập | 32 | 1 | 94.5% | [92.9%; 95.8%] |
| Plasmode độc lập | 62 | 1 | 93.4% | [91.7%; 94.8%] |
| Plasmode cụm | 62 | 2 | 81.6% | [79.1%; 83.9%] |
| Plasmode cụm | 62 | 4 | 63.4% | [60.4%; 66.3%] |

[Nguồn · tv3/coverage.csv](../results/tv3/coverage.csv)

| Giả định | Kiểm tra | Khi nào hỏng |
| --- | --- | --- |
| Tài liệu độc lập | Plasmode độc lập, 62 tài liệu: 93,4% | Tài liệu theo cụm: 81,6% (m = 2), 63,4% (m = 4) |
| Đủ số tài liệu | Gauss: 86,4% ở 8 tài liệu, 95,2% ở 62 | Từ 16 tài liệu trở xuống: cao nhất 91,4% |
| Lưới ngưỡng đủ mịn | Lưới thô: CI p\* suy biến [P99,5; P99,5]; lưới mịn: [P99,50; P99,65] | Khi hơn nửa số khối cùng một p\*, CI bootstrap vô nghĩa |
| Dữ liệu tổng hợp Laplace | Bảng cũ trên 196 tensor: sai 13 | Nhóm thật lệch tâm (§6.1) |
| Tác hại/MSE hằng theo ngưỡng | 6 ngưỡng trên mô hình | Hỏng: ΔNLL tăng khi MSE giảm (§3.5) |
| CI chỉ gồm sai số lấy mẫu tài liệu | Đổi bước ±2%: ΔNLL lệch 0,003–0,020 | Chênh dưới khoảng 0,02 có CI > 0 vẫn có thể chỉ do mẫu làm tròn |
| Một checkpoint, một miền | Chỉ Qwen3-1.7B, WikiText-2 | Chưa kiểm ở mô hình, miền khác |

Hàng áp chót quan trọng nhất khi đọc các bảng trên: sáu lượt đổi bước không mang thông tin gì về phương án mà CI vẫn loại 0. Bootstrap tài liệu trả lời "tài liệu khác có cho cùng dấu không", không trả lời "lưới gần giống có cho cùng dấu không". Bỏ từng lớp (7 khối), trung vị p\* lưới thô của Group128 INT4 vẫn là P99,5. [Ngưỡng](../results/a3/threshold_uncertainty.csv) · [Theo seed](../results/a3/regime_runs.csv) · [Bỏ một lớp](../results/a3/blocks_leave_one_layer.csv)

## 8. Hạn chế, dự đoán sai và điều sẽ làm khác

### 8.1 Đối chiếu với tệp dự đoán

**Bảy dự đoán tuần 8** ([du_doan.md](du_doan.md)) là nhóm dự đoán chính, nội dung trùng bản 07/12: đúng 6/7. Ba dự đoán λ có commit trước số liệu của mô hình 1.7B (05/12), khi đã biết kết quả trên fixture cũ. Bốn dự đoán TV1–TV4 đề ngày 06/12 và ghi là viết trước khi đo, nhưng commit cùng đợt với kết quả (07/12), nên git không chứng thực được thứ tự; chúng do người tích hợp đề xuất sau khi đã xem fixture và ma trận cũ. Phần E1–E3 từng được nối vào tệp này ngày 21/12, nay tách riêng.

### Đối chiếu 7 dự đoán tuần 8 (du_doan.md)

| Mã | Dự đoán | Đo được | Kết quả |
| --- | --- | --- | --- |
| λ-1 | Tăng λ: ngưỡng không giảm, MSE cắt không tăng | đúng ở 4/4 ca (gốc, ngoại lai × INT4, INT8) | Đúng |
| λ-2 | INT4: λ = 5 giảm MSE cắt nhưng tăng MSE tổng so với λ = 1; ngoại lai ×10 làm bước ở λ = 5 tăng | MSE cắt 1.51e-05 → 4.19e-06, tổng 3.83e-05 → 5.06e-05; bước 0.0236 → 0.1082 | Đúng |
| λ-3 | Mô hình INT4: NLL/token của λ = 5 thấp hơn λ = 1 | NLL5 − NLL1 = -1.1577 [-1.1906; -1.1274], PPL 273.4 → 85.9 | Đúng |
| TV1 | Laplace sạch, INT4: Group128 giảm MSE ≥ 50% so với MinMax (30 seed) | giảm 65.3% | Đúng |
| TV2 | Ngoại lai 8σ: ACIQ vượt Group128 ở điểm đầu tiên có pG ≥ 1 | pG = 1: MSE ACIQ 0.1728, Group128 0.0720 | Sai |
| TV3 | Mọi điểm có độ lệch tâm dương đều ưu tiên Asym | Asym thấp hơn ở 9/9 điểm | Đúng |
| TV4 | p = 1/32, 8σ: > 95% nhóm chứa ngoại lai và MSE Group128 trong 5% của MinMax | 98.2% nhóm, chênh MSE 2.2% | Đúng |

[Nguồn · a3/week8_verdicts.csv](../results/a3/week8_verdicts.csv)

*Vì sao TV2 sai.* Dự đoán cho rằng ngoại lai 8σ có mặt ở nhiều nhóm sẽ làm bước Group128 giãn đến mức thua ACIQ. Tại pG = 1, 63,2% nhóm có ngoại lai, nhưng giãn bước tới 8σ/7 chỉ tốn khoảng (8/7)²/12 = 0,109σ² ở các nhóm đó. ACIQ thì cắt mọi trọng số 8σ xuống gần 4σ, mỗi lần mất hơn 16σ², chia cho 128 đã trên 0,125σ². MSE đo được là 0,072 so với 0,173. Chi phí cắt tăng theo bình phương phần vượt ngưỡng, nên điểm đổi chỉ có ở ngoại lai nhỏ (4σ, §6.2).

**E4–E17** ([du_doan_E4_E17.md](du_doan_E4_E17.md)) viết sau tuần 8 và không có commit trước lượt đo, nên chỉ là đối chiếu phụ, không tính vào dự đoán tuần 8: đúng 6, sai 6, hai phép bấm giờ (E11, E12) không kết luận, trên 21 khối chưa dùng (lớp 3, 15, 24; [manifest](../data/blocks_holdout/README.md) · [mã](../src/holdout.py)). Bảng ghi các dự đoán không đúng; đủ 14 dòng ở [phán quyết](../results/a3/holdout/holdout_verdicts.csv).

### Các dự đoán E4–E17 không đúng (du_doan_E4_E17.md)

| Mã (người dự đoán) | Dự đoán | Đo được | Kết quả |
| --- | --- | --- | --- |
| E4 (TV4, TV2) | Bảng chọn đúng ≥ 2/3 khối có phương án; nhánh ≥ 8σ: Asym thấp nhất ở > 1/2 khối | bảng đúng 5/20 (1 khối ngoài miền); ≥ 8σ: Asym thấp nhất 5/5; Asym trên biên Pareto 21/21 | **Sai** |
| E14 (TV2) | Thêm P99,9995 và P99,9999: cực tiểu đổi ở ≥ 3/21 khối INT8, ≤ 2/21 khối INT4 | đổi ở INT8 0/21, INT4 0/21; khối chọn P100: INT8 0 → 0, INT4 0 → 0 | **Sai** |
| E15 (TV1) | Per-tensor INT8: MinMax thấp hơn ACIQ ở ≥ 11/21 khối; INT4: ACIQ thấp hơn ở ≥ 19/21 | INT8: MinMax thấp hơn ở 1/21; INT4: ACIQ thấp hơn ở 21/21 | **Sai** |
| E5 (TV4) | k(P99,9)/k(P99,75) trong [5; 40], cận dưới CI ≥ 2 | k(P99,75) 5.28, k(P99,9) 4.77, tỉ số 0.904 [0.768; 1.02] | **Sai** |
| E6 (TV2) | Hạng chéo 2·e_cᵀΣe_r > 0 ở ≥ 60% hàng hợp lệ | dương ở 295/672 hàng (0.439); Σ = I: max abs(2·e_cᵀe_r) = 0 | **Sai** |
| E11 (TV3, TV1) | Tỉ số lạnh/ấm ở N = 65536 lớn hơn ở N = 2097152 ít nhất 0.1 | hiệu lạnh/ấm theo vòng: -0.030, -0.085, -0.113 (3 vòng, mỗi vòng trung vị 3 tiến trình) | Không kết luận |
| E12 (TV4, TV3) | Phần giải lượng tử ≥ 0.8 ở T = 1, giảm ≥ 0.3 ở T = 128 | phần giải lượng tử theo vòng: T = 1: 0.974, 0.957, 0.962; T = 128: 0.633, 0.617, 0.607; 1 luồng BLAS | Không kết luận |
| E13 (TV1, TV3) | R_8/R_all ≥ 1.05 ở P99,9; R_all(P100) < R_all(P99,9) | R_8/R_all 0.991 ở P99,9; R_all 0.1485 (P100), 0.1555 (P99,9) | **Sai** |

[Nguồn · a3/holdout/holdout_verdicts.csv](../results/a3/holdout/holdout_verdicts.csv)

**Vì sao sai.** E4, E14, E15 cùng một gốc: chúng dựng trên khối giữ đuôi của §3.1, còn khối giữa tensor chỉ có max/σ 4,66–10,5. *E4:* 15 khối dưới 8σ có pG ≤ 0,5 nên bảng chọn Group128, nhưng Asym thấp nhất ở cả 21 khối vì nhóm thật lệch tâm (§6.1). *E14:* không khối nào có p\* INT8 ở P100 (P99,99–P99,999), nên điểm mới sát P100 không dời cực tiểu. *E15:* ở INT8 ngưỡng ACIQ chạm max abs(w) ở 16/21 khối, ACIQ trùng MinMax. *E6:* e꜀ᵀu > 0 ở mọi hàng, nhưng uᵀeᵣ > 0 chỉ ở 295/672: sai số tròn đổi dấu gần như ngẫu nhiên. *E5:* k gần như không đổi (5,28 và 4,77); thứ đổi theo ngưỡng là tác hại của sai số tròn (§3.5). *E13:* R_8/R_all = 0,991, 8 vị trí cuối không lệch. *E11* và *E12* đổi phán quyết giữa bảy lượt nên không kết luận được: hiệu lạnh/ấm của E11 đi từ −0,113 đến 0,281; ở E12 phần giải lượng tử luôn giảm khi T tăng, nhưng mức giảm 0,268–0,486 nằm hai bên ngưỡng đã ghi ([mọi lượt](../results/tv3/report_run/timing_verdicts_all_runs.csv)).

**E1–E3** ([du_doan_bo_sung.md](du_doan_bo_sung.md), 07/12; bản gốc ghi rõ AI viết): đúng 19/22 ([chấm](../results/a3/e1_e3_verdicts.csv)). Sai: độ trải p\* Group128 INT4 giữa các khối, và E3: P99,75 làm PPL tăng 8,0% ở INT4 (đoán giảm), 2,7% ở INT8 (đoán gần như không đổi).

**P1–P7 và Q1–Q4** ([giao_thuc_P999.md](giao_thuc_P999.md), AI viết, commit trước lượt đo đầy đủ): đúng 7/11 ([chấm](../results/a3/mechanism_verdicts.csv)). Bốn dự đoán sai (P1, P2, P4, Q1) chính là các cách giải thích bị bác bỏ ở §3.5; riêng P1 chỉ sai theo giá trị đo, còn CI của độ lệch chuẩn vẫn chứa ngưỡng đã ghi. P6 chỉ đúng về hình thức: sai số đầu ra xếp hạng ΔNLL "tốt hơn" MSE, nhưng Spearman là −0,01 so với −0,71, cả hai đều không dùng để chọn ngưỡng được.

### 8.2 Hạn chế và điều sẽ làm khác

- **Một checkpoint, một miền văn bản.** Điểm đổi d ≈ 0,04 suy từ công thức bước nên có thể dùng cho mô hình khác, nhưng kết luận "P100 tốt nhất" thì chưa.
- **Một lưới lượng tử là một mẫu làm tròn.** Lần sau: mỗi phương án chạy vài lưới dịch nhẹ và báo cáo độ lệch chuẩn giữa các lưới cạnh CI tài liệu.
- **Chọn ngưỡng bằng MSE là sai mục tiêu.** Lần sau: đo ΔNLL ở vài ngưỡng trước khi quét MSE, và thử giữ riêng `down_proj` lớp cuối ở INT8.
- **Ngân sách 1/10** (156,7 s GPU): giữ FP32 và cùng tập con tài liệu, bỏ các cấu hình INT8; 8 tài liệu chỉ phủ 86,4%. [Thời gian GPU](../results/gpu_runs.csv)
