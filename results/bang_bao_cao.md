# Bảng số liệu dùng trong báo cáo

<!-- threshold -->
### Cực tiểu trên lưới phân vị

| Mẫu | Bit | Lưới | Phân vị | MSE cắt | MSE tròn | MSE tổng |
| --- | --- | --- | --- | --- | --- | --- |
| original | 4 | tensor | P99.25 | 1.53309413141e-05 | 2.29914840014e-05 | 3.83224253155e-05 |
| original | 4 | group | P99.75 | 1.61346091099e-06 | 2.73269944782e-05 | 2.89404553892e-05 |
| original | 4 | group_asym | P99.75 | 9.34073389445e-07 | 1.9097165734e-05 | 2.00312391235e-05 |
| original | 8 | tensor | P99.995 | 2.67317537478e-08 | 3.75023799803e-07 | 4.01755553551e-07 |
| original | 8 | group | P99.999 | 2.58153745755e-11 | 9.76873111228e-08 | 9.77131264974e-08 |
| original | 8 | group_asym | P99.999 | 6.27380749279e-10 | 7.12275690536e-08 | 7.18549498029e-08 |

[Nguồn · a3/threshold_minima.csv](../results/a3/threshold_minima.csv)

<!-- methods -->
### Bốn cấu hình INT4 trên fixture

| Phương án | Mẫu | MSE cắt | MSE tròn | MSE tổng | Tỉ lệ về mã 0 |
| --- | --- | --- | --- | --- | --- |
| minmax | original | 0 | 0.000137 | 0.000137 | 45.6% |
| aciq_laplace | original | 8.57e-06 | 3.25e-05 | 4.11e-05 | 23.9% |
| group128_asym | original | 1.94e-07 | 2.06e-05 | 2.08e-05 | 18.2% |
| group128_quant | original | 0 | 3.27e-05 | 3.27e-05 | 22.2% |

[Nguồn · a3/method_comparison.csv](../results/a3/method_comparison.csv)

<!-- density -->
### Đổi hạng tại G = 128, INT4

| Biên độ/σ | pG | Nhóm có ngoại lai | Δ MSE¹ | CI 95% | Ưu tiên |
| --- | --- | --- | --- | --- | --- |
| 4 | 0.5 | 39.01% | -0.0007178 | [-0.001108; -0.000308] | group128_quant |
| 4 | 1 | 63.23% | -0.0001391 | [-0.0004595; 0.0001863] | uncertain |
| 4 | 2 | 87.08% | 0.0006644 | [0.0003934; 0.0009474] | aciq_laplace |
| 4 | 4 | 98.23% | 0.001531 | [0.001305; 0.00175] | aciq_laplace |
| 8 | 0.5 | 39.01% | -0.05021 | [-0.05152; -0.04894] | group128_quant |
| 8 | 1 | 63.23% | -0.1008 | [-0.1023; -0.0992] | group128_quant |
| 8 | 2 | 87.08% | -0.1947 | [-0.197; -0.1925] | group128_quant |
| 8 | 4 | 98.23% | -0.3188 | [-0.3219; -0.3158] | group128_quant |

[Nguồn · a3/outlier_reversal_summary.csv](../results/a3/outlier_reversal_summary.csv)

<!-- float -->
### Kiểm sai số làm tròn của lưu trữ dấu phẩy động

| Mẫu | Định dạng | Unit roundoff | Số đổi | Tràn | Vi phạm cận |
| --- | --- | --- | --- | --- | --- |
| fixture | float16_storage | 0.00048828125 | 1 | 0 | 0 |
| fixture | bfloat16_storage | 0.00390625 | 0 | 0 | 0 |
| stress | float16_storage | 0.00048828125 | 3 | 1 | 0 |
| stress | bfloat16_storage | 0.00390625 | 3 | 0 | 0 |

[Nguồn · a3/float_storage.csv](../results/a3/float_storage.csv)

<!-- threshold_ci -->
### CI percentile cho vị trí ngưỡng đối xứng per-tensor

| Bit | Số hàng | Ngưỡng | CI 95% | Lượt |
| --- | --- | --- | --- | --- |
| 4 | 1024 | 0.11746 | [0.1104; 0.12402] | 2000 |
| 8 | 1024 | 0.27036 | [0.23335; 0.2822] | 2000 |

[Nguồn · a3/threshold_uncertainty.csv](../results/a3/threshold_uncertainty.csv)

<!-- sources -->
### Tác hại đo trực tiếp: chỉ cắt và chỉ làm tròn (GPU, 62 tài liệu, CI 95% ghép cặp)

| Phương án | MSE chỉ cắt | ΔNLL/token chỉ cắt | MSE chỉ tròn | ΔNLL/token chỉ tròn | k_cắt / k_tròn |
| --- | --- | --- | --- | --- | --- |
| ACIQ INT4 | 2.9e-06 | +0.8328 [+0.8111; +0.8541] | 2.94e-05 | +0.4998 [+0.4807; +0.5186] | 16.9 [16.2; 17.6] |
| ACIQ INT8 | 2.18e-07 | +0.0703 [+0.0671; +0.0734] | 3.77e-07 | +0.0109 [+0.0101; +0.0118] | 11.1 [10.2; 12.1] |
| Group128@P99,75 INT4 | 3.39e-07 | +0.0261 [+0.0240; +0.0281] | 1.74e-05 | +0.2616 [+0.2535; +0.2700] | 5.12 [4.7; 5.55] |
| Group128@P99,75 INT8 | 3.39e-07 | +0.0261 [+0.0240; +0.0281] | 5.3e-08 | +0.0030 [+0.0026; +0.0035] | 1.34 [1.13; 1.6] |

[Nguồn · a3/source_harm.csv](../results/a3/source_harm.csv)

<!-- blocks -->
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

<!-- complexity -->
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

<!-- decision -->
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

<!-- traits -->
### Đặc tính đo được của tensor thật

| Tensor | max abs(w)/σ | Kurtosis | pG (abs(w) ≥ 4σ) | pG (abs(w) ≥ 8σ) |
| --- | --- | --- | --- | --- |
| fixture original | 7.52 (ước √2·β: 6.99) | 4.95 | 0.281 | 0 |
| fixture outlier | 57.9 (ước √2·β: 69.1) | 1.38e+03 | 0.0781 | 0.0156 |
| Qwen, 196/196 tensor (σ = √2·β ước từ ACIQ) | P10/P50/P90 = 8.33/14.7/21.7; ≥ 8σ: 91%; ≥ 32σ: 1% | — | — | — |

[Nguồn · a3/fixture_traits.csv](../results/a3/fixture_traits.csv) · [qwen_tensor_traits.csv](../results/a3/qwen_tensor_traits.csv)

<!-- dequant -->
### Giải lượng tử về FP32 (độ dốc toàn dải / dải lớn; N = 4,194,304)

| Định dạng | Độ dốc | ns/trọng số | GB/s |
| --- | --- | --- | --- |
| int4_group | 1.045 / 0.974 | 6.08 | 0.746 |
| int8_group | 1.217 / 0.964 | 3.2 | 1.57 |
| float16 | 1.105 / 0.929 | 2.29 | 2.62 |
| bfloat16 | 1.186 / 0.907 | 2.58 | 2.33 |

[Nguồn · tv3/report_run/dequant_cost.csv](../results/tv3/report_run/dequant_cost.csv) · [dequant_slopes.csv](../results/tv3/report_run/dequant_slopes.csv)

<!-- block_decision -->
### Bảng quyết định áp lên 21 khối thật (INT4, MSE tổng)

| Bảng chọn | Số khối | Khớp cực tiểu đo | Phương án thắng đo được |
| --- | --- | --- | --- |
| group128_asym | 18 | 18/18 | group128_asym ×18 |
| group128_quant | 3 | 0/3 | group128_asym ×3 |
| Tổng | 21 | 18/21 | — |

[Nguồn · a3/blocks_decision.csv](../results/a3/blocks_decision.csv)

<!-- k_rule -->
### Quy tắc k: cực tiểu k·MSE cắt + MSE tròn + MSE chéo trên 21 khối (hai đầu CI của k: xem CSV)

| Nguồn k | Lựa chọn | k | Trung vị p*_k | Khoảng | p*_k = P100 | ΔNLL siêu cộng tính |
| --- | --- | --- | --- | --- | --- | --- |
| group128_p9975 INT4 | k = 1 (cực tiểu MSE) | 1 | P99,5 | P99 – P99,95 | 0% | +0.014 |
| group128_p9975 INT4 | k điểm | 5.12 | P99,9 | P99,9 – P99,99 | 0% | +0.014 |
| group128_p9975 INT8 | k = 1 (cực tiểu MSE) | 1 | P99,999 | P99,995 – P100 | 19% | +0.001 |
| group128_p9975 INT8 | k điểm | 1.34 | P99,999 | P99,995 – P100 | 19% | +0.001 |
| aciq_laplace INT4 | k = 1 (cực tiểu MSE) | 1 | P99,25 | P98,5 – P99,5 | 0% | +0.669 |
| aciq_laplace INT4 | k điểm | 16.9 | P99,975 | P99,9 – P99,995 | 0% | +0.669 |

[Nguồn · a3/k_rule.csv](../results/a3/k_rule.csv)

<!-- signal -->
### Sai số đầu ra một lớp y = E·x so với tín hiệu W·x (21 khối, 64 đầu vào N(0, I))

| Phương án | Tỉ lệ bị cắt | corr(y_cắt, Wx) trung vị [min; max] | corr(y_tròn, Wx) trung vị [min; max] | R tương tác |
| --- | --- | --- | --- | --- |
| aciq_laplace INT4 | 0.23% | +0.229 [+0.08; +0.46] | +0.001 [-0.04; +0.05] | 0.9990 |
| aciq_laplace INT8 | 0.01% | +0.106 [+0.00; +0.29] | +0.012 [-0.15; +0.05] | 1.0000 |
| group128_p9975 INT4 | 0.77% | +0.219 [+0.15; +0.30] | -0.001 [-0.05; +0.09] | 1.0006 |
| group128_p9975 INT8 | 0.77% | +0.219 [+0.15; +0.30] | +0.008 [-0.05; +0.06] | 1.0012 |

[Nguồn · a3/signal_correlation_summary.csv](../results/a3/signal_correlation_summary.csv)

<!-- bounds -->
### Cận sai số làm tròn của chính phép đo

| Kiểm tra | Số hàng | Cận | max (sai lệch / cận) | Vi phạm |
| --- | --- | --- | --- | --- |
| Đồng nhất SSE, fixture | 192 | γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r)) | 0.00027 | 0 |
| Đồng nhất SSE, blocks | 2016 | γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r)) | 3.3e-05 | 0 |
| Khôi phục FP32 so với FP64, 21 khối | 126 | (2u₃₂ + u₃₂²)·abs(ŵ) | 0.93 | 0 (ΔMSE tương đối ≤ 2e-07) |

[Nguồn · a3/identity_bound.csv](../results/a3/identity_bound.csv) · [fp32_dequant_bound.csv](../results/a3/fp32_dequant_bound.csv)

<!-- memory -->
### Hằng số bộ nhớ c (byte/trọng số): lý thuyết và đo tracemalloc; mốc bộ đệm

| Phương án | Pha | c lý thuyết | c đo | Lệch | N vượt L2 / L3 | ns/trọng số trong L2 / ngoài L3 |
| --- | --- | --- | --- | --- | --- | --- |
| minmax | select | 8.00 | 8.00 | +0.0% | 917,504 / 1,179,648 | 3.53 / 3.87 |
| minmax | quantize | 50.00 | 50.00 | +0.0% | 253,105 / 325,420 | 42 / 65 |
| aciq_laplace | select | 8.00 | 8.00 | +0.0% | 917,504 / 1,179,648 | 3.92 / 4.19 |
| aciq_laplace | quantize | 50.00 | 50.00 | +0.0% | 253,105 / 325,420 | 39.8 / 53.8 |
| group128_asym | select | 8.31 | 8.31 | +0.0% | 899,927 / 1,157,049 | 6.04 / 5.97 |
| group128_asym | quantize | 57.44 | 57.45 | +0.0% | 224,337 / 288,434 | 75.7 / 66.6 |
| group128_quant | select | 16.06 | 16.06 | +0.0% | 610,081 / 784,389 | 8.71 / 6.26 |
| group128_quant | quantize | 49.12 | 49.12 | +0.0% | 256,981 / 330,405 | 43.6 / 50.4 |

[Nguồn · tv3/report_run/memory_constant.csv](../results/tv3/report_run/memory_constant.csv) · [cache_levels.csv](../results/tv3/report_run/cache_levels.csv)

<!-- matmul -->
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

<!-- coverage -->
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

<!-- group_grid -->
### Cỡ nhóm G trên khối liền kề, INT4: đối xứng và bất đối xứng (trung vị 21 khối; INT8: xem CSV)

| Bit | G | Bit/trọng số sym / asym | MSE/σ² sym | MSE/σ² asym | Asym/Sym | Khối Asym tốt hơn |
| --- | --- | --- | --- | --- | --- | --- |
| INT4 | 32 | 5 / 5.25 | 0.0102 | 0.00684 | 0.671 | 100% |
| INT4 | 64 | 4.5 / 4.62 | 0.0129 | 0.00889 | 0.689 | 100% |
| INT4 | 128 | 4.25 / 4.31 | 0.0161 | 0.0113 | 0.695 | 100% |
| INT4 | 256 | 4.12 / 4.16 | 0.0199 | 0.0141 | 0.705 | 100% |
| INT4 | 512 | 4.06 / 4.08 | 0.0258 | 0.0175 | 0.718 | 100% |

[Nguồn · a3/blocks_group_grid_summary.csv](../results/a3/blocks_group_grid_summary.csv)

<!-- predictions -->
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

<!-- switch -->
### Thí nghiệm nghịch: MSE Asym/đối xứng khi ép độ lệch tâm d trên nhóm thật (trung vị [min; max] 21 khối)

| d | INT4 dự báo | INT4 đo | Đáng thêm bit | INT8 dự báo | INT8 đo | Đáng thêm bit |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0,871 | 0,914 [0,904; 0,953] | 13/21 | 0,992 | 1,040 [1,027; 1,063] | 0/21 |
| 0,02 | 0,837 | 0,848 [0,842; 0,863] | 21/21 | 0,954 | 0,953 [0,941; 0,970] | 0/21 |
| 0,04 | 0,805 | 0,794 [0,777; 0,807] | 21/21 | 0,917 | 0,939 [0,916; 0,970] | 1/21 |
| 0,05 | 0,790 | 0,785 [0,763; 0,798] | 21/21 | 0,900 | 0,903 [0,871; 0,917] | 21/21 |
| 0,1 | 0,720 | 0,726 [0,714; 0,736] | 21/21 | 0,820 | 0,828 [0,792; 0,846] | 21/21 |

[Nguồn · a3/switch_summary.csv](../results/a3/switch_summary.csv)

<!-- threshold_curve -->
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

<!-- mechanism -->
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

<!-- week8 -->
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

<!-- p999_verdicts -->
### Dự đoán P1–P7 và Q1–Q4 (giao_thuc_P999.md, AI viết)

| Mã | Dự đoán | Đo được | Kết quả |
| --- | --- | --- | --- |
| P1 | Độ lệch chuẩn ΔNLL của 4 lượt xáo ≥ 0,02 | 0.0076 | **Sai** |
| P2 | Giữ đỉnh lấy lại ≥ 50% G; xáo tệ hơn P100 ≥ 0,5·G | giữ đỉnh lấy lại 18%; xáo trung bình 0.28·G | **Sai** |
| P3 | Một phép chiếu chiếm ≥ 50% G | lớn nhất: down_proj 63% | Đúng |
| P4 | Sai số đầu ra trung bình 196 lớp ở P99,9 cao hơn P100 | 0.01342 so với 0.01377 | **Sai** |
| P5 | ΔNLL thấp nhất ở P100 trong 6 ngưỡng | thấp nhất ở P100 | Đúng |
| P6 | Spearman(sai số đầu ra, ΔNLL) > Spearman(MSE, ΔNLL) | -0.012 so với -0.706 trên 17 biến thể | Đúng |
| P7 | Asym có MSE INT4 thấp nhất ở ≥ 190/196 tensor | 196/196 | Đúng |
| Q1 | Riêng down_proj lớp 2 gây ≥ 25% khoảng chênh của down_proj | 3.6% (lớn nhất: lớp 27, 72.1%) | **Sai** |
| Q2 | Tổng 28 khoảng chênh một lớp nằm trong ±25% của down_proj | 0.95 lần | Đúng |
| Q3 | P99,9 trừ down_proj còn ≤ 0,45·G | 0.29·G | Đúng |
| Q4 | Bỏ down_proj lớp 2 lấy lại ≤ 35% G | 4.9% | Đúng |

[Nguồn · a3/mechanism_verdicts.csv](../results/a3/mechanism_verdicts.csv)

<!-- model -->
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

<!-- model_ci -->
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

<!-- harm -->
### Chặn dưới tác hại của MSE cắt so với MSE tròn (INT8, cùng 62 tài liệu)

| Đổi phương án | Δ MSE cắt | Δ MSE tròn | Δ NLL/token, CI 95% | k_cắt / k_tròn | k_cắt (nat/token trên 1 MSE) |
| --- | --- | --- | --- | --- | --- |
| MinMax INT8 → ACIQ INT8 | +2.18e-07 | -1.98e-06 | +0.0230 [+0.0182; +0.0279] | > 9.08 | > 8.34e+04 |

[Nguồn · matrix/a3-final-20261206-232708/full/paired_ci.csv](../results/matrix/a3-final-20261206-232708/full/paired_ci.csv)
