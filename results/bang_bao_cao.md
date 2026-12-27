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
### Ba phương án không cần cả cột, INT4 trên fixture

| Phương án | Mẫu | MSE cắt | MSE tròn | MSE tổng | Tỉ lệ về mã 0 |
| --- | --- | --- | --- | --- | --- |
| minmax | original | 0 | 0.000137 | 0.000137 | 45.6% |
| group128_quant | original | 0 | 3.27e-05 | 3.27e-05 | 22.2% |
| group128_asym | original | 1.94e-07 | 2.06e-05 | 2.08e-05 | 18.2% |

[Nguồn · a3/method_comparison.csv](../results/a3/method_comparison.csv)

<!-- density -->
### Mật độ ngoại lai và lợi thế theo nhóm (G = 128, INT4, tổng hợp)

| Biên độ/σ | pG | Nhóm có ngoại lai | MSE Group128/MinMax | MSE Asym/MinMax | Δ MSE Group128 − MinMax, CI 95% |
| --- | --- | --- | --- | --- | --- |
| 4 | 0 | 0.0% | 0.347 | 0.229 | -0.048 [-0.0536; -0.043] |
| 4 | 0.125 | 12.1% | 0.357 | 0.236 | -0.0471 [-0.0527; -0.042] |
| 4 | 0.25 | 22.0% | 0.364 | 0.242 | -0.0466 [-0.0522; -0.0415] |
| 4 | 0.5 | 39.0% | 0.376 | 0.254 | -0.0457 [-0.0514; -0.0405] |
| 4 | 1 | 63.2% | 0.393 | 0.275 | -0.0445 [-0.0501; -0.0394] |
| 4 | 2 | 87.1% | 0.408 | 0.305 | -0.0433 [-0.049; -0.0381] |
| 4 | 4 | 98.2% | 0.418 | 0.344 | -0.0418 [-0.0473; -0.0368] |
| 8 | 0 | 0.0% | 0.347 | 0.229 | -0.048 [-0.0536; -0.043] |
| 8 | 0.125 | 12.1% | 0.342 | 0.202 | -0.0664 [-0.0681; -0.0652] |
| 8 | 0.25 | 22.0% | 0.414 | 0.238 | -0.059 [-0.0607; -0.0578] |
| 8 | 0.5 | 39.0% | 0.540 | 0.304 | -0.0463 [-0.048; -0.0449] |
| 8 | 1 | 63.2% | 0.718 | 0.428 | -0.0283 [-0.0303; -0.0267] |
| 8 | 2 | 87.1% | 0.895 | 0.616 | -0.0104 [-0.0122; -0.00908] |
| 8 | 4 | 98.2% | 0.978 | 0.841 | -0.00218 [-0.00409; -0.00107] |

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
| Group128@P99,75 INT4 | 3.39e-07 | +0.0261 [+0.0240; +0.0281] | 1.74e-05 | +0.2616 [+0.2535; +0.2700] | 5.12 [4.7; 5.55] |
| Group128@P99,75 INT8 | 3.39e-07 | +0.0261 [+0.0240; +0.0281] | 5.3e-08 | +0.0030 [+0.0026; +0.0035] | 1.34 [1.13; 1.6] |
| SINQ128@P99,75 INT4 | 3.35e-07 | +0.0440 [+0.0422; +0.0457] | 1.27e-05 | +0.0865 [+0.0817; +0.0913] | 19.3 [18.3; 20.3] |
| SINQ128@P99,75 INT8 | 1.66e-07 | +0.0435 [+0.0418; +0.0453] | 4.38e-08 | +0.0013 [+0.0012; +0.0015] | 8.65 [7.67; 9.88] |

[Nguồn · a3/source_harm.csv](../results/a3/source_harm.csv)

<!-- tiles -->
### Ngưỡng tối ưu p* trên 21 mảnh đủ hàng (3 lớp × 7 phép chiếu)

| Phương án | Trung vị p* | CI 95% (lấy lại mảnh) | CI 95% (lấy lại lớp) | Khoảng p* | Phần tròn tại p* | MSE giảm so với P100 |
| --- | --- | --- | --- | --- | --- | --- |
| MinMax (per-tensor) INT4 | P98,95 | [P98,85; P99,15] | [P98,95; P99,05] | P98,75 – P99,55 | 65,4% | 95,76% |
| Group128 INT4 | P99,45 | [P99,4; P99,45] | [P99,4; P99,45] | P98,95 – P99,95 | 90,1% | 10,38% |
| Group128Asym INT4 | P99,5 | [P99,5; P99,55] | [P99,5; P99,55] | P99,4 – P99,9 | 93,6% | 4,84% |
| SINQ128 INT4 | P99,5 | [P99,45; P99,55] | [P99,5; P99,55] | P99,4 – P99,9 | 93,7% | 5,03% |
| MinMax (per-tensor) INT8 | P99,998 | [P99,998; P99,999] | [P99,998; P99,998] | P99,995 – P99,999 | 60,8% | 49,61% |
| Group128 INT8 | P99,997 | [P99,996; P99,998] | [P99,997; P99,997] | P99,995 – P99,999 | 99,9% | 0,08% |
| Group128Asym INT8 | P99,998 | [P99,998; P99,998] | [P99,998; P99,998] | P99,996 – P99,999 | 99,1% | 0,03% |
| SINQ128 INT8 | P99,998 | [P99,998; P99,999] | [P99,998; P99,999] | P99,997 – P100 | 99,1% | 0,02% |

[Nguồn · a3/tiles_summary.csv](../results/a3/tiles_summary.csv)

<!-- tile_methods -->
### MSE trọng số của SINQ128 so với Group128Asym (P100)

| Tập | Bit | Mảnh SINQ128 thấp hơn | Tỉ số trung vị | Khoảng tỉ số | Sai số lớn nhất của công thức ρ |
| --- | --- | --- | --- | --- | --- |
| Lớp 0, 13, 27 | INT4 | 13/21 | 0,997 | 0,937 – 1,024 | 1,8% |
| Lớp 0, 13, 27 | INT8 | 13/21 | 0,997 | 0,947 – 1,031 | 0,5% |
| Lớp 3, 15, 24 (giữ lại) | INT4 | 15/21 | 0,989 | 0,922 – 1,015 | 0,6% |
| Lớp 3, 15, 24 (giữ lại) | INT8 | 15/21 | 0,989 | 0,926 – 1,016 | 0,8% |

[Nguồn · a3/tiles_methods.csv](../results/a3/tiles_methods.csv)

<!-- sinq_reversal -->
### Thí nghiệm nghịch của SINQ128: MSE so với Group128Asym (INT4, 30 seed ghép cặp)

| Đặc tính bị đổi | MSE thay đổi | Công thức ρ dự báo | CI 95% của Δ MSE | MSE thấp hơn |
| --- | --- | --- | --- | --- |
| σ cột chênh κ = 1 lần | −0,2% | −0,2% | [−2,5e−05; −1,3e−05] | SINQ128 |
| σ cột chênh κ = 2 lần | −14,2% | −14,3% | [−0,00092; −0,00089] | SINQ128 |
| σ cột chênh κ = 5 lần | −37,9% | −37,9% | [−0,0018; −0,0018] | SINQ128 |
| σ cột chênh κ = 10 lần | −49,3% | −49,5% | [−0,0021; −0,0021] | SINQ128 |
| σ cột chênh κ = 30 lần | −54,9% | −59,9% | [−0,0018; −0,0018] | SINQ128 |
| σ cột chênh κ = 100 lần | −52,0% | −66,5% | [−0,0012; −0,0012] | SINQ128 |
| κ = 1, 8 ngoại lai 8σ | −0,3% | −0,3% | [−3,4e−05; −2e−05] | SINQ128 |
| κ = 1, 8 ngoại lai 16σ | −0,6% | −0,7% | [−8,1e−05; −6,1e−05] | SINQ128 |
| κ = 1, 8 ngoại lai 32σ | −2,2% | −2,5% | [−0,00031; −0,00028] | SINQ128 |
| κ = 1, 8 ngoại lai 64σ | −1,5% | −6,2% | [−0,00029; −0,00024] | SINQ128 |
| κ = 1, 8 ngoại lai 128σ | +0,3% | −9,6% | [5e−05; 6,8e−05] | Group128Asym |
| 64 cột σ lớn, đỉnh 0σ ở cột khác | −19,3% | −18,0% | [−0,013; −0,013] | SINQ128 |
| 64 cột σ lớn, đỉnh 4σ ở cột khác | +38,3% | +41,2% | [0,026; 0,026] | Group128Asym |
| 64 cột σ lớn, đỉnh 8σ ở cột khác | +130,8% | +129,7% | [0,1; 0,1] | Group128Asym |
| 64 cột σ lớn, đỉnh 16σ ở cột khác | +34,6% | +34,8% | [0,059; 0,076] | Group128Asym |
| 64 cột σ lớn, đỉnh 32σ ở cột khác | −7,2% | −0,4% | [−0,041; −0,039] | SINQ128 |

[Nguồn · a3/sinq_reversal.csv](../results/a3/sinq_reversal.csv)

<!-- sinq_traits -->
### Tương quan Spearman với MSE SINQ128/Asym, INT4 (khảo sát, chọn đặc tính sau khi thấy số)

| Đặc tính của mảnh | 21 mảnh lớp 0, 13, 27 | 21 mảnh giữ lại | Cả 42, CI 95% |
| --- | --- | --- | --- |
| Phần cực trị hàng nằm ở 8 cột σ lớn nhất | −0,55 | −0,65 | −0,64 [−0,80; −0,41] |
| σ cột lớn nhất / nhỏ nhất | −0,27 | −0,54 | −0,33 [−0,58; 0,02] |
| Mất cân bằng I trước khi chạy | −0,18 | −0,18 | −0,05 [−0,33; 0,23] |
| Công thức ρ | 0,99 | 0,99 | 0,99 [0,97; 1,00] |

[Nguồn · a3/sinq_traits.csv](../results/a3/sinq_traits.csv)

<!-- sinq_verdicts -->
### Dự đoán S1–S6 (du_doan_sinq.md)

| Mã | Dự đoán | Đo được | Kết quả |
| --- | --- | --- | --- |
| S1 | INT4, tập giữ lại: SINQ128 không luôn giảm MSE trọng số so với Group128Asym | SINQ128 thấp hơn ở 15/21 mảnh | Đúng |
| S2 | INT4: sai số đầu ra của SINQ128 thấp hơn ở ≥ 118/196 ma trận | SINQ128 thấp hơn ở 192/196 ma trận | Đúng |
| S3 | INT4: PPL của SINQ128 thấp hơn Group128Asym, CI ghép cặp dưới 0 | NLL(SINQ128) − NLL(Asym) = -0.0990 [-0.1057; -0.0921] | Đúng |
| S4 | INT8: chênh NLL/token trong ±0,005 | NLL(SINQ128) − NLL(Asym) = -0.0008 [-0.0012; -0.0004] | Đúng |
| S5 | INT4: trung vị phân vị tối ưu của SINQ128 trong [P99; P99,9], làm tròn trên 50 % MSE | trung vị P99.50, làm tròn 93.7 % | Đúng |
| S6 | κ = 1: SINQ128 không thấp hơn; κ = 100: thấp hơn | κ = 1: Δ MSE -1.92e-05 [-2.52e-05; -1.27e-05]; κ = 100: Δ MSE -0.00116 [-0.00117; -0.00115] | **Sai** |

[Nguồn · a3/sinq_verdicts.csv](../results/a3/sinq_verdicts.csv)

<!-- complexity -->
### Thời gian, bộ nhớ và bộ đệm theo N (độ dốc toàn dải / dải lớn, CI 95% bootstrap lần lặp)

| Phương án | Pha | Bậc thời gian | Độ dốc thời gian | Độ dốc cấp phát | c lý thuyết / đo (B/trọng số) | N vượt L3 | ns/trọng số trong L2 / ngoài L3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| minmax | select | O(N) | 1.28 / 1.15 [1.01; 1.29] | 1.000 | 8.00 / 8.00 | 1,572,864 | 3.75 / 5.49 |
| minmax | quantize | O(N) | 1.31 / 1.08 [0.85; 1.14] | 1.000 | 50.00 / 50.00 | 433,894 | 59.2 / 76.5 |
| group128_quant | select | O(N) | 0.97 / 1.33 [1.25; 1.39] | 1.000 | 16.06 / 16.06 | 1,045,852 | 5.77 / 7.1 |
| group128_quant | quantize | O(N) | 1.05 / 0.98 [0.71; 1.07] | 1.000 | 49.12 / 49.12 | 440,540 | 45.6 / 53.1 |
| group128_asym | select | O(N) | 0.86 / 0.92 [0.70; 0.97] | 1.000 | 8.31 / 8.31 | 1,542,733 | 4.41 / 3.73 |
| group128_asym | quantize | O(N) | 1.10 / 1.14 [0.95; 1.32] | 1.000 | 57.44 / 57.45 | 384,578 | 63.8 / 74.9 |
| sinq128 | select | O(N·R) | 0.89 / 0.76 [0.69; 0.90] | 0.996 | 24.44 / 24.31 | 775,825 | 615 / 356 |
| sinq128 | quantize | O(N·R) | 1.05 / 1.07 [1.00; 1.15] | 1.000 | 73.56 / 73.51 | 308,547 | 391 / 470 |

[Nguồn · tv3/report_run/complexity_slopes.csv](../results/tv3/report_run/complexity_slopes.csv) · [memory_constant.csv](../results/tv3/report_run/memory_constant.csv) · [cache_levels.csv](../results/tv3/report_run/cache_levels.csv) · [complexity_summary.csv](../results/tv3/report_run/complexity_summary.csv)

<!-- decision -->
### Bảng quyết định: đo đặc tính của trọng số, rồi chọn

| Đặc tính đo được | Chọn | Bằng chứng | Giá phải trả |
| --- | --- | --- | --- |
| Dưới 62% nhóm có trọng số vượt 8σ (68–69% nếu ngoại lai cao 16–24σ) | Chia nhóm | 21 mảnh Qwen: nhiều nhất 0,8% nhóm; 196/196 tensor Qwen: MinMax/Group128 ≥ 3,9 lần | +0,25 bit/trọng số |
| Nhiều hơn mức đó | MinMax | Ở 87% nhóm, Group128 chỉ còn giảm 10% MSE, không bù được 0,25 bit (tổng hợp) | Mất phần lợi nếu ngoại lai thưa đi |
| Đã chia nhóm, d ≥ 0,04 ở INT8 hoặc d ≥ 0,01 ở INT4 | Group128Asym | 196/196 tensor: MSE Asym/đối xứng 0,76–0,84 ở INT8, 0,67–0,73 ở INT4; điểm đổi đo được ở INT8: 1/21 khối ở d = 0,04, 21/21 ở d = 0,05 | +0,0625 bit/trọng số; giải lượng tử INT4 chậm 1,32 lần Group128 [1,21; 1,85] |
| Đã chia nhóm, d nhỏ hơn mức đó | Group128 | Khối thật ép d = 0: chỉ đáng thêm bit ở 0/21 khối INT8, 13/21 khối INT4 | Mất phần lợi của Asym nếu đo sai d |
| INT4, ρ_v < 1 hoặc đo thấy sai số đầu ra thấp hơn | SINQ128 | PPL 12,82 so với 14,15 của Asym, ΔNLL −0,099 [−0,106; −0,092]; sai số đầu ra thấp hơn ở 192/196 ma trận | Thêm một scale mỗi cột; giải lượng tử INT4 chậm 1,44 lần Group128 [1,27; 1,59] |
| INT4, cột trọng số lớn nhận đầu vào lớn: ρ_v > 1 | Group128Asym | Đặt v_j = t_j²: SINQ128 kém hơn ở 17/21 mảnh thật | Phải chạy mô hình để có v_j |
| INT4, chỉ cần MSE trọng số nhỏ | SINQ128 nếu ρ < 1, Group128Asym nếu ρ > 1 | Dấu của ρ − 1 đúng ở 41/42 mảnh thật; σ cột chênh 10 lần: −49% (Δ MSE [−0,0021; −0,0021]); đỉnh 8σ ở cột σ nhỏ: +131% (Δ MSE [0,1; 0,1]) | Không dùng để chọn cho mô hình: 53/53 ma trận Qwen có MSE của SINQ128 cao hơn vẫn có sai số đầu ra thấp hơn |
| INT4 theo nhóm, chọn ngưỡng cho mô hình | P100 (không cắt) | SINQ128: PPL 13,44 ở P99,75 so với 12,82 ở P100. Group128: ΔNLL thấp nhất trong 6 ngưỡng; ngưỡng gần nhất, P99,95, thêm +0,029 [0,026; 0,031] | MSE trọng số cao hơn |
| INT8 theo nhóm | P100 (không cắt) | Ngưỡng tốt nhất chỉ giảm 0,08% MSE (trung vị 21 mảnh) | — |

[Nguồn · a3/tensor_decision_summary.csv](../results/a3/tensor_decision_summary.csv) · [switch_summary.csv](../results/a3/switch_summary.csv) · [sinq_reversal.csv](../results/a3/sinq_reversal.csv) · [tiles_methods.csv](../results/a3/tiles_methods.csv) · [mechanism_variants.csv](../results/a3/mechanism_variants.csv) · [outlier_reversal_summary.csv](../results/a3/outlier_reversal_summary.csv) · [outlier_break_even.csv](../results/a3/outlier_break_even.csv) · [tiles_outlier_groups.csv](../results/a3/tiles_outlier_groups.csv) · [input_power.csv](../results/a3/input_power.csv)

ρ chỉ dự báo MSE trọng số, không dự báo sai số đầu ra. ρ = mean(r²)·mean(t²)/mean(s²): bình phương bước của SINQ128 chia cho của Group128Asym; r, t là scale hàng và cột, s là scale của Asym. Tính ρ chỉ cần chạy bước cân bằng, không cần lượng tử. ρ_v thay mean(t²) bằng trung bình của t² theo trọng số v_j, năng lượng đầu vào của cột j.

<!-- sinq_output -->
### SINQ128 so với Group128Asym trên 196 ma trận, đầu vào thật của mô hình

| Phép chiếu | Sai số đầu ra thấp hơn | Tỉ số đầu ra (trung vị) | MSE trọng số thấp hơn | Tỉ số MSE (trung vị) | R² giữa 1/σ cột và độ lớn đầu vào |
| --- | --- | --- | --- | --- | --- |
| Mọi phép chiếu INT4 | 192/196 | 0,756 | 143/196 | 0,990 | 0,125 |
| q_proj INT4 | 28/28 | 0,619 | 24/28 | 0,992 | 0,065 |
| Mọi phép chiếu INT8 | 193/196 | 0,756 | 147/196 | 0,990 | 0,125 |
| k_proj INT4 | 26/28 | 0,802 | 26/28 | 0,984 | 0,055 |
| v_proj INT4 | 28/28 | 0,507 | 25/28 | 0,978 | 0,353 |
| o_proj INT4 | 28/28 | 0,859 | 26/28 | 0,989 | 0,174 |
| gate_proj INT4 | 27/28 | 0,898 | 8/28 | 1,004 | 0,001 |
| up_proj INT4 | 28/28 | 0,700 | 6/28 | 1,003 | 0,055 |
| down_proj INT4 | 27/28 | 0,794 | 28/28 | 0,965 | 0,221 |

[Nguồn · a3/sinq_output_summary.csv](../results/a3/sinq_output_summary.csv)

Nhóm 64 trọng số, INT4 (cỡ nhóm của paper): PPL SINQ 12,51, Asym 14,09; ΔNLL/token −0,1190 [−0,1260; −0,1114] ([source_contrasts.csv](../results/a3/source_contrasts.csv)).

<!-- traits -->
### Đặc tính đo được của tensor thật

| Tensor | max abs(w)/σ | pG (abs(w) ≥ 4σ) | Độ lệch tâm d |
| --- | --- | --- | --- |
| fixture original | 7.52 | 0.281 | — |
| fixture outlier | 57.9 | 0.0781 | — |
| Qwen, 196 tensor đầy đủ (P10/P50/P90) | 9.18/15.9/24.1 | 0.0377/0.0964/0.35 | 0.0778/0.0821/0.0877 |

[Nguồn · a3/tensor_decision.csv](../results/a3/tensor_decision.csv) · [fixture_traits.csv](../results/a3/fixture_traits.csv)

<!-- dequant -->
### Giải lượng tử về FP32 (độ dốc toàn dải / dải lớn; N = 4,194,304)

| Định dạng | Độ dốc | ns/trọng số | GB/s |
| --- | --- | --- | --- |
| int4_group | 1.290 / 1.722 | 20.6 | 0.22 |
| int8_group | 1.364 / 1.160 | 5.4 | 0.932 |
| float16 | 1.397 / 1.725 | 6.82 | 0.88 |
| bfloat16 | 1.395 / 1.387 | 3.92 | 1.53 |

[Nguồn · tv3/report_run/dequant_cost.csv](../results/tv3/report_run/dequant_cost.csv) · [dequant_slopes.csv](../results/tv3/report_run/dequant_slopes.csv)

<!-- k_rule -->
### Quy tắc k: cực tiểu k·MSE cắt + MSE tròn + MSE chéo trên 21 khối (hai đầu CI của k: xem CSV)

| Nguồn k | Lựa chọn | k | Trung vị p*_k | Khoảng | p*_k = P100 | ΔNLL siêu cộng tính |
| --- | --- | --- | --- | --- | --- | --- |
| group128_p9975 INT4 | k = 1 (cực tiểu MSE) | 1 | P99,5 | P99 – P99,95 | 0% | +0.014 |
| group128_p9975 INT4 | k điểm | 5.12 | P99,9 | P99,9 – P99,99 | 0% | +0.014 |
| group128_p9975 INT8 | k = 1 (cực tiểu MSE) | 1 | P99,999 | P99,995 – P100 | 19% | +0.001 |
| group128_p9975 INT8 | k điểm | 1.34 | P99,999 | P99,995 – P100 | 19% | +0.001 |

[Nguồn · a3/k_rule.csv](../results/a3/k_rule.csv)

<!-- signal -->
### Sai số đầu ra một lớp y = E·x so với tín hiệu W·x (21 khối, 64 đầu vào N(0, I))

| Phương án | Tỉ lệ bị cắt | corr(y_cắt, Wx) trung vị [min; max] | corr(y_tròn, Wx) trung vị [min; max] | R tương tác |
| --- | --- | --- | --- | --- |
| group128_p9975 INT4 | 0.77% | +0.219 [+0.15; +0.30] | -0.001 [-0.05; +0.09] | 1.0006 |
| group128_p9975 INT8 | 0.77% | +0.219 [+0.15; +0.30] | +0.008 [-0.05; +0.06] | 1.0012 |

[Nguồn · a3/signal_correlation_summary.csv](../results/a3/signal_correlation_summary.csv)

<!-- bounds -->
### Cận sai số làm tròn của chính phép đo

| Kiểm tra | Số hàng | Cận | max (sai lệch / cận) | Vi phạm |
| --- | --- | --- | --- | --- |
| Đồng nhất SSE, fixture | 192 | γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r)) | 0.00027 | 0 |
| Đồng nhất SSE, blocks | 2016 | γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r)) | 3.3e-05 | 0 |
| Đồng nhất SSE, 21 mảnh, đủ bốn phương án | 5124 | như trên; SINQ128 thêm 4u·√MSE·(rms(W) + √MSE) | 4.5e-05 | 0 |
| Khôi phục FP32 so với FP64, ba phương án không có scale cột, 21 khối | 126 | (2u₃₂ + u₃₂²)·abs(ŵ) | 0.93 | 0 (ΔMSE tương đối ≤ 2e-07) |
| Khôi phục FP32 so với FP64, SINQ128, 21 mảnh | 42 | ((1 + u₃₂)⁴ − 1)·abs(ŵ) | 0.88 | 0 (ΔMSE tương đối ≤ 7e-08) |

[Nguồn · a3/identity_bound.csv](../results/a3/identity_bound.csv) · [tiles_identity_bound.csv](../results/a3/tiles_identity_bound.csv) · [fp32_dequant_bound.csv](../results/a3/fp32_dequant_bound.csv)

<!-- memory -->
### Hằng số bộ nhớ c (byte/trọng số): lý thuyết và đo tracemalloc; mốc bộ đệm

| Phương án | Pha | c lý thuyết | c đo | Lệch | N vượt L2 / L3 | ns/trọng số trong L2 / ngoài L3 |
| --- | --- | --- | --- | --- | --- | --- |
| minmax | select | 8.00 | 8.00 | +0.0% | 1,179,648 / 1,572,864 | 3.75 / 5.49 |
| minmax | quantize | 50.00 | 50.00 | +0.0% | 325,420 / 433,894 | 59.2 / 76.5 |
| group128_quant | select | 16.06 | 16.06 | +0.0% | 784,389 / 1,045,852 | 5.77 / 7.1 |
| group128_quant | quantize | 49.12 | 49.12 | +0.0% | 330,405 / 440,540 | 45.6 / 53.1 |
| group128_asym | select | 8.31 | 8.31 | +0.0% | 1,157,049 / 1,542,733 | 4.41 / 3.73 |
| group128_asym | quantize | 57.44 | 57.45 | +0.0% | 288,434 / 384,578 | 63.8 / 74.9 |
| sinq128 | select | 24.44 | 24.31 | -0.5% | 581,869 / 775,825 | 615 / 356 |
| sinq128 | quantize | 73.56 | 73.51 | -0.1% | 231,410 / 308,547 | 391 / 470 |

[Nguồn · tv3/report_run/memory_constant.csv](../results/tv3/report_run/memory_constant.csv) · [cache_levels.csv](../results/tv3/report_run/cache_levels.csv)

<!-- copy_model -->
### Độ dốc thời gian lệch khỏi 1 vì bộ nhớ: ns(N) = a + k·c(N), kiểm trên hai N lớn nhất

| Máy | Phương án | Độ dốc | a (ns) | k | Sai số của mô hình | Sai số khi coi ns không đổi |
| --- | --- | --- | --- | --- | --- | --- |
| laptop | minmax | 1,16 | 22,0 | 11,1 | 15% | 34% |
| laptop | group128_quant | 1,16 | 15,4 | 13,6 | 23% | 31% |
| laptop | group128_asym | 1,14 | 31,4 | 10,2 | 13% | 29% |
| laptop | sinq128 | 1,09 | 202,6 | 53,4 | 10% | 21% |
| server | minmax | 0,88 | 17,6 | 3,4 | 3% | 36% |
| server | group128_quant | 0,88 | 15,0 | 3,9 | 6% | 33% |
| server | group128_asym | 0,87 | 22,8 | 4,2 | 5% | 37% |
| server | sinq128 | 1,05 | 110,4 | 8,6 | 27% | 18% |

[Nguồn · tv3/copy_model.csv](../results/tv3/copy_model.csv)

<!-- matmul -->
### Nhân ma trận y = W·X, W 6144×2048, theo định dạng lưu (CPU, 16 token; shape nhỏ hơn: xem CSV)

| Định dạng | MiB lưu | ms | × FP32 | Sai số tương đối của y |
| --- | --- | --- | --- | --- |
| float32 | 48.0 | 9.89 | 1 | 0 |
| float16_native | 24.0 | 753 | 76.2 | 0.00036 |
| float16 | 24.0 | 50.5 | 5.11 | 0.00021 |
| bfloat16 | 24.0 | 54.3 | 5.49 | 0.0017 |
| int8_group | 12.4 | 61.7 | 6.24 | 0.0064 |
| int4_group | 6.4 | 122 | 12.4 | 0.12 |
| int4_group_blockwise | 6.4 | 1.1e+03 | 111 | 0.12 |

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

<!-- intervals -->
### ΔNLL trung bình qua 8 lưới: hai nguồn dao động và độ phủ của CI

| Bit | Cặp | Hiệu | SE do lưới | SE do tài liệu | CI bốc lại cả hai (độ phủ) | CI Student (độ phủ) |
| --- | --- | --- | --- | --- | --- | --- |
| INT4 | sinq128 − group128_asym | −0,1134 | 0,00344 | 0,00362 | [−0,1227; −0,1043] (91,8%) | [−0,1252; −0,1016] (97,2%) |
| INT4 | group128_quant − group128_asym | 0,0260 | 0,00419 | 0,00389 | [0,0155; 0,0368] (93,2%) | [0,0124; 0,0395] (97,8%) |
| INT8 | sinq128 − group128_asym | −0,0002 | 0,00039 | 0,00018 | [−0,0011; 0,0006] (92,0%) | [−0,0013; 0,0008] (96,3%) |
| INT8 | group128_quant − group128_asym | 0,0023 | 0,00055 | 0,00011 | [0,0012; 0,0033] (90,4%) | [0,0010; 0,0036] (96,2%) |
| INT8 | sinq128 − fp32_reference | 0,0002 | 0,00025 | 0,00009 | [−0,0003; 0,0007] (90,9%) | [−0,0004; 0,0008] (97,2%) |

[Nguồn · a3/two_sources.csv](../results/a3/two_sources.csv)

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
### Các dự đoán E5–E14 không đúng (du_doan_E5_E14.md)

| Mã (người dự đoán) | Dự đoán | Đo được | Kết quả |
| --- | --- | --- | --- |
| E14 (TV2) | Thêm P99,9995 và P99,9999: cực tiểu đổi ở ≥ 3/21 khối INT8, ≤ 2/21 khối INT4 | đổi ở INT8 0/21, INT4 0/21; khối chọn P100: INT8 0 → 0, INT4 0 → 0 | **Sai** |
| E5 (TV4) | k(P99,9)/k(P99,75) trong [5; 40], cận dưới CI ≥ 2 | k(P99,75) 5.28, k(P99,9) 4.77, tỉ số 0.904 [0.768; 1.02] | **Sai** |
| E6 (TV2) | Hạng chéo 2·e_cᵀΣe_r > 0 ở ≥ 60% hàng hợp lệ | dương ở 295/672 hàng (0.439); Σ = I: max abs(2·e_cᵀe_r) = 0 | **Sai** |
| E11 (TV3, TV1) | Tỉ số lạnh/ấm ở N = 65536 lớn hơn ở N = 2097152 ít nhất 0.1 | hiệu lạnh/ấm theo vòng: 0.210, 0.042, 0.203 (3 vòng, mỗi vòng trung vị 3 tiến trình) | Không kết luận |
| E12 (TV4, TV3) | Phần giải lượng tử ≥ 0.8 ở T = 1, giảm ≥ 0.3 ở T = 128 | phần giải lượng tử theo vòng: T = 1: 0.984, 0.973, 0.971; T = 128: 0.662, 0.698, 0.656; 1 luồng BLAS | Không kết luận |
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
### Đối chiếu dự đoán tuần 8 (du_doan.md)

| Mã | Dự đoán | Đo được | Kết quả |
| --- | --- | --- | --- |
| TV1 | Laplace sạch, INT4: Group128 giảm MSE ≥ 50% so với MinMax (30 seed) | giảm 65.3% | Đúng |
| TV3 | Mọi điểm có độ lệch tâm dương đều ưu tiên Asym | Asym thấp hơn ở 9/9 điểm | Đúng |
| TV4 | p = 1/32, 8σ: > 95% nhóm chứa ngoại lai và MSE Group128 trong 5% của MinMax | 98.2% nhóm, chênh MSE 2.2% | Đúng |

[Nguồn · a3/week8_verdicts.csv](../results/a3/week8_verdicts.csv)

<!-- p999_verdicts -->
### Dự đoán P1–P7 và Q1–Q4 (giao_thuc_P999.md)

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

<!-- limits_verdicts -->
### Dự đoán H1–H9 (du_doan_han_che.md)

| Mã | Đo được | Kết quả |
| --- | --- | --- |
| H1 | trung vị: chỗ đặt −0,221, độ lớn −0,010 | Đúng |
| H2 | đảo cột sai số làm mất 2,48 lợi thế | Đúng |
| H3 | 3/3 seed tệ hơn Asym; ΔNLL 0,394; 0,305; 0,275 | Đúng |
| H4 | ΔNLL 0,1022 so với 0,1015; 37 ma trận bị bỏ cân bằng | Đúng |
| H5 | trung bình −0,1134 [−0,1216; −0,1053], thấp hơn ở 8/8 lưới | Đúng |
| H6 | trung bình −0,0260 [−0,0359; −0,0160], thấp hơn ở 8/8 lưới | Đúng |
| H7 | độ lệch chuẩn 0,0088; 0,0040; 0,0043 | Đúng |
| H8 | group128_asym P100; group128_quant P99,99; sinq128 P99,9 | **Sai** |
| H9 | P99,99 − P100: group128_asym 0,0000; group128_quant −0,0020; sinq128 0,0004; P99,95 − P100: group128_asym 0,0086; sinq128 −0,0008 | **Sai** |

[Nguồn · a3/limits_verdicts.csv](../results/a3/limits_verdicts.csv)

<!-- limits_split -->
### Ba phần của sai số đầu ra, hiệu so với Group128Asym

| Phương án | Projection | Tỉ số sai số đầu ra | Độ lớn | Chỗ đặt | Tương quan | Chỗ đặt thấp hơn |
| --- | --- | --- | --- | --- | --- | --- |
| sinq128 | all | 0.756 | -0.010 | -0.221 | 0.000 | 191.0/196.0 |
| sinq128 | q_proj | 0.619 | -0.008 | -0.369 | 0.005 | 27.0/28.0 |
| sinq128 | k_proj | 0.802 | -0.017 | -0.185 | 0.002 | 26.0/28.0 |
| sinq128 | v_proj | 0.507 | -0.026 | -0.469 | -0.005 | 28.0/28.0 |
| sinq128 | o_proj | 0.859 | -0.012 | -0.127 | -0.000 | 28.0/28.0 |
| sinq128 | gate_proj | 0.898 | 0.004 | -0.099 | 0.002 | 27.0/28.0 |
| sinq128 | up_proj | 0.700 | 0.003 | -0.314 | 0.002 | 28.0/28.0 |
| sinq128 | down_proj | 0.794 | -0.038 | -0.165 | -0.000 | 27.0/28.0 |
| group128_quant | all | 1.388 | 0.408 | -0.008 | 0.001 | 146.0/196.0 |
| group128_quant | q_proj | 1.405 | 0.414 | -0.010 | 0.004 | 23.0/28.0 |
| group128_quant | k_proj | 1.410 | 0.427 | -0.021 | 0.009 | 27.0/28.0 |
| group128_quant | v_proj | 1.341 | 0.467 | -0.107 | -0.006 | 28.0/28.0 |
| group128_quant | o_proj | 1.368 | 0.373 | -0.007 | -0.001 | 18.0/28.0 |
| group128_quant | gate_proj | 1.394 | 0.395 | -0.003 | 0.000 | 18.0/28.0 |
| group128_quant | up_proj | 1.389 | 0.391 | -0.003 | 0.003 | 20.0/28.0 |
| group128_quant | down_proj | 1.416 | 0.417 | 0.001 | 0.001 | 12.0/28.0 |

[Nguồn · a3/limits_split_summary.csv](../results/a3/limits_split_summary.csv)

<!-- limits_noise -->
### ΔNLL trên tám lưới

| Phương án | Số lưới | Trung bình | SD | Khoảng |
| --- | --- | --- | --- | --- |
| group128_asym | 8.0 | 0.2135 | 0.0088 | 0.1990 – 0.2242 |
| group128_quant | 8.0 | 0.2394 | 0.0040 | 0.2332 – 0.2449 |
| sinq128 | 8.0 | 0.1001 | 0.0043 | 0.0922 – 0.1075 |

[Nguồn · a3/limits_grid_noise.csv](../results/a3/limits_grid_noise.csv)

<!-- limits_pairs -->
### Hiệu ΔNLL trung bình trên tám lưới

| So sánh | Trung bình | Khoảng t giữa các lưới | CI lưới và tài liệu | Cặp lưới thấp hơn |
| --- | --- | --- | --- | --- |
| sinq128 − group128_asym | -0.1134 | [-0.1216, -0.1053] | [-0.1227, -0.1043] | 64.0/64.0 |
| group128_asym − group128_quant | -0.0260 | [-0.0359, -0.0160] | [-0.0368, -0.0155] | 64.0/64.0 |
| sinq128 − group128_quant | -0.1394 | [-0.1436, -0.1352] | [-0.1478, -0.1313] | 64.0/64.0 |

[Nguồn · a3/limits_grid_pairs.csv](../results/a3/limits_grid_pairs.csv)

<!-- limits_scores -->
### Mọi biến thể của ba thí nghiệm, INT4

| Thí nghiệm | Bối cảnh | Biến thể | ΔNLL | MSE |
| --- | --- | --- | --- | --- |
| output_split | Qwen3-1.7B-Base/WikiText-2 | error_perm_601 | 0.3071 [0.2962, 0.3164] | 1.353e-05 |
| output_split | Qwen3-1.7B-Base/WikiText-2 | error_perm_602 | 0.4261 [0.4141, 0.4380] | 1.353e-05 |
| output_split | Qwen3-1.7B-Base/WikiText-2 | error_perm_603 | 0.3084 [0.2998, 0.3172] | 1.353e-05 |
| output_split | Qwen3-1.7B-Base/WikiText-2 | group128_asym | 0.2006 [0.1933, 0.2076] | 1.366e-05 |
| output_split | Qwen3-1.7B-Base/WikiText-2 | kurtosis_gate | 0.1022 [0.0971, 0.1075] | 1.354e-05 |
| output_split | Qwen3-1.7B-Base/WikiText-2 | scale_perm_601 | 0.3936 [0.3816, 0.4058] | 1.744e-05 |
| output_split | Qwen3-1.7B-Base/WikiText-2 | scale_perm_602 | 0.3047 [0.2963, 0.3129] | 1.741e-05 |
| output_split | Qwen3-1.7B-Base/WikiText-2 | scale_perm_603 | 0.2746 [0.2651, 0.2845] | 1.744e-05 |
| output_split | Qwen3-1.7B-Base/WikiText-2 | sinq128 | 0.1015 [0.0973, 0.1057] | 1.353e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_asym@100 | 0.1869 [0.1771, 0.2029] | 1.366e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_asym@99.5 | 0.2398 [0.2278, 0.2498] | 1.301e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_asym@99.9 | 0.1968 [0.1881, 0.2112] | 1.341e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_asym@99.95 | 0.1962 [0.1881, 0.2096] | 1.353e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_asym@99.99 | 0.1872 [0.1781, 0.2024] | 1.363e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_quant@100 | 0.2098 [0.1981, 0.2217] | 1.915e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_quant@99.5 | 0.4734 [0.4450, 0.5000] | 1.721e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_quant@99.9 | 0.2608 [0.2469, 0.2791] | 1.85e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_quant@99.95 | 0.2333 [0.2191, 0.2477] | 1.881e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | group128_quant@99.99 | 0.2075 [0.1950, 0.2190] | 1.908e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | sinq128@100 | 0.0941 [0.0897, 0.1028] | 1.353e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | sinq128@99.5 | 0.2371 [0.2236, 0.2491] | 1.285e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | sinq128@99.9 | 0.0915 [0.0848, 0.1024] | 1.328e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | sinq128@99.95 | 0.0928 [0.0871, 0.1036] | 1.339e-05 |
| thresholds_choose | Qwen3-1.7B-Base/WikiText-2 validation | sinq128@99.99 | 0.0942 [0.0893, 0.1029] | 1.35e-05 |
| thresholds_confirm | Qwen3-1.7B-Base/WikiText-2 | group128_asym@100 | 0.2006 [0.1933, 0.2076] | 1.366e-05 |
| thresholds_confirm | Qwen3-1.7B-Base/WikiText-2 | group128_asym@99.95 | 0.2091 [0.2017, 0.2161] | 1.353e-05 |
| thresholds_confirm | Qwen3-1.7B-Base/WikiText-2 | group128_asym@99.99 | 0.2006 [0.1934, 0.2075] | 1.363e-05 |
| thresholds_confirm | Qwen3-1.7B-Base/WikiText-2 | group128_quant@100 | 0.2247 [0.2160, 0.2334] | 1.915e-05 |
| thresholds_confirm | Qwen3-1.7B-Base/WikiText-2 | group128_quant@99.99 | 0.2227 [0.2140, 0.2316] | 1.908e-05 |
| thresholds_confirm | Qwen3-1.7B-Base/WikiText-2 | sinq128@100 | 0.1015 [0.0973, 0.1057] | 1.353e-05 |
| thresholds_confirm | Qwen3-1.7B-Base/WikiText-2 | sinq128@99.95 | 0.1007 [0.0963, 0.1054] | 1.339e-05 |
| thresholds_confirm | Qwen3-1.7B-Base/WikiText-2 | sinq128@99.99 | 0.1019 [0.0974, 0.1063] | 1.35e-05 |

[Nguồn · a3/limits_scores.csv](../results/a3/limits_scores.csv)

<!-- threshold_choice -->
### Chọn ngưỡng bằng n tài liệu, Group128 INT4

| Số tài liệu | Ngưỡng | Tỉ lệ được chọn | NLL mất thêm trung bình |
| --- | --- | --- | --- |
| 1.0 | P99.75 | 1.5% | 0.0012 |
| 1.0 | P100 | 98.5% | 0.0012 |
| 2.0 | P100 | 100.0% | 0.0000 |
| 4.0 | P100 | 100.0% | 0.0000 |
| 8.0 | P100 | 100.0% | 0.0000 |
| 16.0 | P100 | 100.0% | 0.0000 |

[Nguồn · a3/threshold_choice.csv](../results/a3/threshold_choice.csv)

<!-- budget -->
### Ngân sách GPU

| Phương án | Phút GPU | So với 1/10 ngân sách |
| --- | --- | --- |
| every GPU run of the project | 551.9 | 1000% |
| one tenth of it | 55.2 | 100% |
| 11 configurations, 62 documents | 22.5 | 41% |
| FP32 and four INT4, 62 documents | 10.2 | 18% |
| one more threshold, 62 documents | 2.0 | 4% |

[Nguồn · a3/budget.csv](../results/a3/budget.csv)

<!-- budget_documents -->
### Bớt tài liệu thì mất gì

| Số tài liệu | So sánh | Đúng dấu | SD |
| --- | --- | --- | --- |
| 4.0 | sinq128_int4 − group128_asym_int4 | 100.0% | 0.0132 |
| 4.0 | group128_asym_int4 − group128_quant_int4 | 96.6% | 0.0119 |
| 8.0 | sinq128_int4 − group128_asym_int4 | 100.0% | 0.0092 |
| 8.0 | group128_asym_int4 − group128_quant_int4 | 99.6% | 0.0087 |
| 16.0 | sinq128_int4 − group128_asym_int4 | 100.0% | 0.0059 |
| 16.0 | group128_asym_int4 − group128_quant_int4 | 100.0% | 0.0059 |
| 32.0 | sinq128_int4 − group128_asym_int4 | 100.0% | 0.0034 |
| 32.0 | group128_asym_int4 − group128_quant_int4 | 100.0% | 0.0032 |

[Nguồn · a3/budget_documents.csv](../results/a3/budget_documents.csv)

<!-- deployment_verdicts -->
### Dự đoán K1–K4, R1–R6 (du_doan_kernel_do_nhay.md)

| Mã | Đo được | Kết quả |
| --- | --- | --- |
| K1 | lệch ΔNLL 0,0004; 0,0005; 0,0019 (SINQ128; Group128Asym; Group128); thứ hạng giữ nguyên | Đúng |
| K2 | đọc cửa sổ 2,2%; sinh token 7,4% | **Sai** |
| K3 | lệch dung lượng tệp −31,6; −31,6; −31,2% | **Sai** |
| K4 | một phép nhân bằng 1,31; 0,78; 0,78 lần BF16; sinh token nhanh hơn 3,0; 9,2; 10,3% | **Sai** |
| R1 | sinq128 0,1321; asym128 0,2709; group128 0,3083 | Đúng |
| R2 | P100 0,3083; P99,9 0,3385 | Đúng |
| R3 | group128 6,1 lần; sinq128 18,9 lần | Đúng |
| R4 | layer 27 down_proj +0,0316; layer 4 up_proj +0,0052 | Đúng |
| R5 | bậc một 0,0008 [−0,0012; 0,0027] | **Sai** |
| R6 | dự báo bằng 1,37 lần ΔNLL đo được | Đúng |

[Nguồn · a3/deployment_verdicts.csv](../results/a3/deployment_verdicts.csv)

<!-- kernel_quality -->
### INT4 chạy thật trên GPU: chất lượng và bộ nhớ

| Mô hình | PPL | ΔNLL so với FP32 | ΔNLL khi khôi phục về FP32 | ΔNLL so với BF16 | GB trên GPU | GB tệp |
| --- | --- | --- | --- | --- | --- | --- |
| bf16 | 11.5941 | 0.0013 [0.0011, 0.0014] | 0.0000 | 0.0000 [0.0000, 0.0000] | 3.441 | 4.064 |
| group128_quant | 14.5243 | 0.2266 [0.2180, 0.2353] | 0.2247 | 0.2253 [0.2167, 0.2339] | 1.371 | 1.994 |
| group128_asym | 14.1576 | 0.2010 [0.1936, 0.2082] | 0.2006 | 0.1998 [0.1923, 0.2070] | 1.371 | 2.005 |
| sinq128 | 12.8217 | 0.1019 [0.0977, 0.1062] | 0.1015 | 0.1006 [0.0963, 0.1049] | 1.372 | 2.007 |

[Nguồn · a3/kernel_quality.csv](../results/a3/kernel_quality.csv)

<!-- kernel_speed -->
### INT4 chạy thật trên GPU: thời gian

| Phép đo | Mô hình | Trung vị (ms) | Nhanh nhất – chậm nhất | So với BF16 | So với Group128Asym |
| --- | --- | --- | --- | --- | --- |
| prefill | fp32 | 68.17 | 63.99 – 70.56 | 1.43 | 1.29 |
| decode | fp32 | 25.53 | 25.45 – 27.86 | 0.89 | 0.99 |
| prefill | bf16 | 46.89 | 44.47 – 56.21 | 1.00 | 0.90 |
| decode | bf16 | 28.57 | 28.34 – 36.66 | 1.00 | 1.10 |
| prefill | group128_quant | 56.72 | 54.57 – 59.21 | 1.21 | 1.09 |
| decode | group128_quant | 25.92 | 25.6 – 28.54 | 0.90 | 1.00 |
| prefill | group128_asym | 52.21 | 52.03 – 54.5 | 1.11 | 1.00 |
| decode | group128_asym | 25.82 | 25.69 – 26 | 0.91 | 1.00 |
| prefill | sinq128 | 53.33 | 53.22 – 55.78 | 1.14 | 1.02 |
| decode | sinq128 | 27.72 | 27.51 – 28.13 | 0.97 | 1.07 |
| matmul_1 | fp32 | 0.03768 | 0.03763 – 0.03769 | 1.85 | 2.39 |
| matmul_1 | bf16 | 0.02031 | 0.02016 – 0.02038 | 1.00 | 1.29 |
| matmul_1 | group128_quant | 0.01584 | 0.01575 – 0.01593 | 0.78 | 1.01 |
| matmul_1 | group128_asym | 0.01578 | 0.01558 – 0.0158 | 0.78 | 1.00 |
| matmul_1 | sinq128 | 0.02656 | 0.02634 – 0.02673 | 1.31 | 1.69 |
| matmul_256 | fp32 | 0.3981 | 0.3979 – 0.3981 | 12.16 | 1.11 |
| matmul_256 | bf16 | 0.03273 | 0.03269 – 0.03281 | 1.00 | 0.09 |
| matmul_256 | group128_quant | 0.358 | 0.358 – 0.3589 | 10.94 | 1.00 |
| matmul_256 | group128_asym | 0.358 | 0.358 – 0.3596 | 10.95 | 1.00 |
| matmul_256 | sinq128 | 0.3642 | 0.3641 – 0.3652 | 11.13 | 1.02 |

[Nguồn · a3/kernel_speed.csv](../results/a3/kernel_speed.csv)

<!-- sensitivity_variants -->
### ΔNLL dự báo từ gradient và ma trận Fisher

| Biến thể | Nguồn | Bậc một | Bậc hai | Bậc hai, từng ma trận | Tổng dự báo | Đo được |
| --- | --- | --- | --- | --- | --- | --- |
| group128_p100 | full | -0.0244 [-0.0304, -0.0184] | 0.3328 [0.3065, 0.3622] | 0.3214 | 0.3083 | 0.2247 |
| group128_p100 | clip | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 |  |
| group128_p100 | round | -0.0244 [-0.0304, -0.0184] | 0.3328 [0.3065, 0.3622] | 0.3214 | 0.3083 |  |
| group128_p99.9 | full | -0.0073 [-0.0134, -0.0014] | 0.3457 [0.3228, 0.3698] | 0.3418 | 0.3385 | 0.2802 |
| group128_p99.9 | clip | 0.0003 [-0.0005, 0.0011] | 0.0065 [0.0062, 0.0069] | 0.0049 | 0.0068 |  |
| group128_p99.9 | round | -0.0076 [-0.0140, -0.0015] | 0.3502 [0.3260, 0.3760] | 0.3470 | 0.3426 |  |
| group128_p99.75 | full | -0.0027 [-0.0085, 0.0027] | 0.3630 [0.3408, 0.3868] | 0.3496 | 0.3603 | 0.3020 |
| group128_p99.75 | clip | 0.0008 [-0.0012, 0.0027] | 0.0406 [0.0385, 0.0432] | 0.0307 | 0.0414 | 0.0261 |
| group128_p99.75 | round | -0.0034 [-0.0097, 0.0024] | 0.3531 [0.3314, 0.3777] | 0.3442 | 0.3497 | 0.2616 |
| asym128_p100 | full | 0.0054 [0.0006, 0.0101] | 0.2655 [0.2465, 0.2855] | 0.2505 | 0.2709 | 0.2006 |
| asym128_p100 | clip | 0.0020 [0.0017, 0.0023] | 0.0015 [0.0014, 0.0016] | 0.0014 | 0.0035 |  |
| asym128_p100 | round | 0.0034 [-0.0013, 0.0080] | 0.2669 [0.2482, 0.2867] | 0.2524 | 0.2703 |  |
| sinq128_p100 | full | 0.0271 [0.0239, 0.0303] | 0.1050 [0.0966, 0.1132] | 0.1059 | 0.1321 | 0.1015 |
| sinq128_p100 | clip | 0.0064 [0.0060, 0.0069] | 0.0020 [0.0019, 0.0022] | 0.0018 | 0.0085 |  |
| sinq128_p100 | round | 0.0207 [0.0176, 0.0236] | 0.1042 [0.0960, 0.1123] | 0.1051 | 0.1249 |  |
| sinq128_p99.75 | full | 0.0291 [0.0246, 0.0334] | 0.1340 [0.1247, 0.1436] | 0.1190 | 0.1631 | 0.1488 |
| sinq128_p99.75 | clip | 0.0179 [0.0164, 0.0194] | 0.0342 [0.0321, 0.0364] | 0.0222 | 0.0521 | 0.0440 |
| sinq128_p99.75 | round | 0.0112 [0.0076, 0.0147] | 0.0932 [0.0858, 0.1010] | 0.0991 | 0.1045 | 0.0865 |

[Nguồn · a3/sensitivity_variants.csv](../results/a3/sensitivity_variants.csv)

<!-- sensitivity_tensors -->
### Mười ma trận có mức tăng dự báo lớn nhất từ P100 lên P99,9 (Group128)

| Layer | Projection | P100 | P99,9 | Tăng |
| --- | --- | --- | --- | --- |
| 27.0 | down_proj | 0.0909 | 0.1225 | 0.0316 |
| 4.0 | up_proj | 0.0005 | 0.0056 | 0.0052 |
| 2.0 | up_proj | 0.0017 | 0.0036 | 0.0018 |
| 10.0 | down_proj | -0.0002 | 0.0014 | 0.0017 |
| 1.0 | down_proj | 0.0045 | 0.0061 | 0.0015 |
| 5.0 | up_proj | 0.0015 | 0.0030 | 0.0015 |
| 6.0 | up_proj | 0.0006 | 0.0019 | 0.0014 |
| 6.0 | down_proj | 0.0002 | 0.0015 | 0.0013 |
| 8.0 | down_proj | 0.0013 | 0.0026 | 0.0013 |
| 15.0 | up_proj | 0.0008 | 0.0019 | 0.0012 |

[Nguồn · a3/sensitivity_tensors.csv](../results/a3/sensitivity_tensors.csv)

<!-- server_doubling -->
### N gấp đôi thì thời gian tăng mấy lần, trên máy chủ

| Phương án | Pha | ns/weight ở N nhỏ hơn | ns/weight ở N gấp đôi | Thời gian tăng |
| --- | --- | --- | --- | --- |
| minmax | select | 1.46 | 1.63 | 2.24 |
| minmax | quantize | 21.9 | 20.2 | 1.84 |
| group128_quant | select | 3.47 | 2.9 | 1.67 |
| group128_quant | quantize | 20.9 | 19.7 | 1.89 |
| group128_asym | select | 3.39 | 3.16 | 1.87 |
| group128_asym | quantize | 29.4 | 25.6 | 1.74 |
| sinq128 | select | 129 | 125 | 1.95 |
| sinq128 | quantize | 165 | 157 | 1.91 |

[Nguồn · tv3/server/doubling.csv](../results/tv3/server/doubling.csv)

<!-- balance_rounds -->
### Thời gian cân bằng của SINQ128 theo số vòng K, trên máy chủ

| Số giá trị K | ns/weight mỗi vòng | ns/weight cố định | Độ dốc log–log |
| --- | --- | --- | --- |
| 5 | 4.21 | 3.80 | 0.80 [0.7520, 0.8381] |

[Nguồn · tv3/server/balance_slope.csv](../results/tv3/server/balance_slope.csv)

<!-- four_verdicts -->
### Dự đoán M1–M12 (du_doan_bon_phuong_an.md)

| Mã | Đo được | Kết quả |
| --- | --- | --- |
| M1 | tốt nhất ở P99,9: ΔNLL 1,8869 | Đúng |
| M2 | MinMax P99,9 1,8869; Group128 P100 0,2247 | Đúng |
| M3 | ngưỡng tốt nhất cho mô hình là P99,9 | Đúng |
| M4 | trừ P100: group128_asym P99 0,3064; group128_asym P99,5 0,0554; group128_asym P99,9 0,0078; sinq128 P99 0,5746; sinq128 P99,5 0,1416; sinq128 P99,9 −0,0032 | **Sai** |
| M5 | k_clip/k_round 22,79 [21,94; 23,70] | Đúng |
| M6 | k_clip/k_round 2,58 [2,36; 2,79] | **Sai** |
| M7 | group128_quant P99,997 0,0006; group128_asym P99,998 −0,0005; sinq128 P99,998 0,0000 | Đúng |
| M8 | ΔNLL giảm −7,0% | **Sai** |
| M9 | sinq128 − group128_asym −0,0002 [−0,0011; 0,0006]; group128_asym − group128_quant −0,0023 [−0,0033; −0,0012] | **Sai** |
| M10 | group128_quant thấp hơn ở 64/64 cặp; group128_asym thấp hơn ở 64/64 cặp; sinq128 thấp hơn ở 64/64 cặp | Đúng |
| M11 | FP16 lệch PPL 0,0008; INT8 lệch ΔNLL 0,0010 | Đúng |
| M12 | INT8 sinh token mất 1,19–1,25 lần thời gian của BF16 qua 2 lượt | Đúng |

[Nguồn · a3/four_methods_verdicts.csv](../results/a3/four_methods_verdicts.csv)

<!-- four_thresholds -->
### ΔNLL theo ngưỡng cắt, bốn phương án

| Phương án | Bit | Ngưỡng | MSE | PPL | ΔNLL so với FP32 | Hiệu so với P100 | Cực tiểu |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MinMax (per-tensor) | INT4 | P98 | 2.618e-05 | 705,2336 | 4,1093 [4,0379; 4,1828] | −10,0451 [−10,1310; −9,9464] |  |
| MinMax (per-tensor) | INT4 | P98,95 | 2.393e-05 | 304,1730 | 3,2684 [3,2016; 3,3347] | −10,8861 [−10,9719; −10,7781] |  |
| MinMax (per-tensor) | INT4 | P99 | 2.390e-05 | 327,4160 | 3,3420 [3,2756; 3,4063] | −10,8124 [−10,9008; −10,7055] | MSE thấp nhất |
| MinMax (per-tensor) | INT4 | P99,5 | 2.491e-05 | 193,1545 | 2,8143 [2,7613; 2,8650] | −11,3402 [−11,4210; −11,2394] |  |
| MinMax (per-tensor) | INT4 | P99,75 | 2.788e-05 | 108,0947 | 2,2338 [2,1781; 2,2888] | −11,9206 [−12,0167; −11,8029] |  |
| MinMax (per-tensor) | INT4 | P99,9 | 3.398e-05 | 76,4079 | 1,8869 [1,8425; 1,9301] | −12,2676 [−12,3655; −12,1576] | ΔNLL thấp nhất |
| MinMax (per-tensor) | INT4 | P99,95 | 4.027e-05 | 78,8390 | 1,9182 [1,8716; 1,9633] | −12,2362 [−12,3253; −12,1405] |  |
| MinMax (per-tensor) | INT4 | P99,99 | 6.353e-05 | 120,2756 | 2,3406 [2,2817; 2,3937] | −11,8139 [−11,9213; −11,6982] |  |
| MinMax (per-tensor) | INT4 | P100 | 6.049e-04 | 16250839,0000 | 14,1544 [14,0708; 14,2337] | 0,0000 [0,0000; 0,0000] |  |
| Group128 | INT4 | P99 | 1.742e-05 | 119,7869 | 2,3365 [2,2375; 2,4389] | 2,1118 [2,0179; 2,2093] |  |
| Group128 | INT4 | P99,5 | 1.721e-05 | 18,5929 | 0,4736 [0,4627; 0,4840] | 0,2488 [0,2416; 0,2561] | MSE thấp nhất |
| Group128 | INT4 | P99,75 | 1.777e-05 | 15,6622 | 0,3020 [0,2936; 0,3104] | 0,0773 [0,0723; 0,0822] |  |
| Group128 | INT4 | P99,9 | 1.850e-05 | 15,3234 | 0,2802 [0,2706; 0,2902] | 0,0554 [0,0506; 0,0599] |  |
| Group128 | INT4 | P99,95 | 1.881e-05 | 14,9178 | 0,2533 [0,2444; 0,2623] | 0,0286 [0,0261; 0,0308] |  |
| Group128 | INT4 | P99,99 | 1.908e-05 | 14,4684 | 0,2227 [0,2140; 0,2316] | −0,0020 [−0,0031; −0,0009] | ΔNLL thấp nhất |
| Group128 | INT4 | P100 | 1.915e-05 | 14,4972 | 0,2247 [0,2160; 0,2334] | 0,0000 [0,0000; 0,0000] |  |
| Group128Asym | INT4 | P99 | 1.385e-05 | 19,2257 | 0,5070 [0,4942; 0,5191] | 0,3064 [0,2953; 0,3168] |  |
| Group128Asym | INT4 | P99,5 | 1.301e-05 | 14,9574 | 0,2560 [0,2475; 0,2638] | 0,0554 [0,0504; 0,0606] | MSE thấp nhất |
| Group128Asym | INT4 | P99,75 | 1.315e-05 | 14,5136 | 0,2259 [0,2184; 0,2328] | 0,0253 [0,0217; 0,0283] |  |
| Group128Asym | INT4 | P99,9 | 1.341e-05 | 14,2620 | 0,2084 [0,2014; 0,2150] | 0,0078 [0,0054; 0,0099] |  |
| Group128Asym | INT4 | P99,95 | 1.353e-05 | 14,2728 | 0,2091 [0,2017; 0,2161] | 0,0086 [0,0069; 0,0100] |  |
| Group128Asym | INT4 | P99,99 | 1.363e-05 | 14,1515 | 0,2006 [0,1934; 0,2075] | 0,0000 [−0,0008; 0,0008] |  |
| Group128Asym | INT4 | P100 | 1.366e-05 | 14,1512 | 0,2006 [0,1933; 0,2076] | 0,0000 [0,0000; 0,0000] | ΔNLL thấp nhất |
| SINQ128 | INT4 | P99 | 1.360e-05 | 22,7674 | 0,6761 [0,6624; 0,6900] | 0,5746 [0,5631; 0,5863] |  |
| SINQ128 | INT4 | P99,5 | 1.285e-05 | 14,7662 | 0,2431 [0,2357; 0,2508] | 0,1416 [0,1353; 0,1478] | MSE thấp nhất |
| SINQ128 | INT4 | P99,75 | 1.301e-05 | 13,4367 | 0,1488 [0,1421; 0,1555] | 0,0472 [0,0425; 0,0515] |  |
| SINQ128 | INT4 | P99,9 | 1.328e-05 | 12,7757 | 0,0983 [0,0936; 0,1035] | −0,0032 [−0,0054; −0,0009] | ΔNLL thấp nhất |
| SINQ128 | INT4 | P99,95 | 1.339e-05 | 12,8063 | 0,1007 [0,0963; 0,1054] | −0,0008 [−0,0025; 0,0011] |  |
| SINQ128 | INT4 | P99,99 | 1.350e-05 | 12,8218 | 0,1019 [0,0974; 0,1063] | 0,0004 [−0,0003; 0,0010] |  |
| SINQ128 | INT4 | P100 | 1.353e-05 | 12,8170 | 0,1015 [0,0973; 0,1057] | 0,0000 [0,0000; 0,0000] |  |
| MinMax (per-tensor) | INT8 | P99,75 | 2.997e-06 | 36,6088 | 1,1511 [1,1233; 1,1792] | 1,0865 [1,0598; 1,1144] |  |
| MinMax (per-tensor) | INT8 | P99,998 | 5.129e-07 | 12,4077 | 0,0691 [0,0664; 0,0717] | 0,0045 [0,0000; 0,0088] | MSE thấp nhất |
| MinMax (per-tensor) | INT8 | P100 | 2.360e-06 | 12,3516 | 0,0646 [0,0616; 0,0678] | 0,0000 [0,0000; 0,0000] | ΔNLL thấp nhất |
| Group128 | INT8 | P99,75 | 3.922e-07 | 11,9393 | 0,0306 [0,0285; 0,0327] | 0,0263 [0,0242; 0,0284] |  |
| Group128 | INT8 | P99,997 | 5.828e-08 | 11,6360 | 0,0049 [0,0045; 0,0054] | 0,0006 [0,0005; 0,0007] | MSE thấp nhất |
| Group128 | INT8 | P100 | 5.833e-08 | 11,6288 | 0,0043 [0,0039; 0,0047] | 0,0000 [0,0000; 0,0000] | ΔNLL thấp nhất |
| Group128Asym | INT8 | P99,75 | 2.175e-07 | 11,7776 | 0,0170 [0,0157; 0,0182] | 0,0161 [0,0150; 0,0172] |  |
| Group128Asym | INT8 | P99,998 | 4.729e-08 | 11,5835 | 0,0004 [−0,0001; 0,0008] | −0,0005 [−0,0005; −0,0004] | ΔNLL thấp nhất, MSE thấp nhất |
| Group128Asym | INT8 | P100 | 4.731e-08 | 11,5892 | 0,0008 [0,0004; 0,0013] | 0,0000 [0,0000; 0,0000] |  |
| SINQ128 | INT8 | P99,75 | 2.099e-07 | 12,1131 | 0,0451 [0,0433; 0,0469] | 0,0450 [0,0433; 0,0468] |  |
| SINQ128 | INT8 | P99,998 | 4.682e-08 | 11,5800 | 0,0001 [−0,0002; 0,0003] | 0,0000 [−0,0000; 0,0001] | MSE thấp nhất |
| SINQ128 | INT8 | P100 | 4.683e-08 | 11,5798 | 0,0000 [−0,0002; 0,0002] | 0,0000 [0,0000; 0,0000] | ΔNLL thấp nhất |

[Nguồn · a3/four_thresholds.csv](../results/a3/four_thresholds.csv)

<!-- four_sources -->
### Tách riêng cắt và làm tròn ở P99,75, bốn phương án

| Phương án | Bit | MSE cắt | MSE làm tròn | ΔNLL cắt | ΔNLL làm tròn | k_clip/k_round |
| --- | --- | --- | --- | --- | --- | --- |
| MinMax (per-tensor) | INT4 | 2.921e-06 | 2.496e-05 | 1,1230 [1,0963; 1,1514] | 0,4211 [0,4080; 0,4336] | 22,79 [21,94; 23,70] |
| Group128 | INT4 | 3.392e-07 | 1.744e-05 | 0,0261 [0,0240; 0,0281] | 0,2616 [0,2535; 0,2700] | 5,12 [4,70; 5,55] |
| Group128Asym | INT4 | 3.464e-07 | 1.281e-05 | 0,0148 [0,0136; 0,0159] | 0,2121 [0,2049; 0,2192] | 2,58 [2,36; 2,79] |
| SINQ128 | INT4 | 3.350e-07 | 1.268e-05 | 0,0440 [0,0422; 0,0457] | 0,0865 [0,0817; 0,0913] | 19,26 [18,33; 20,33] |
| MinMax (per-tensor) | INT8 | 2.921e-06 | 7.621e-08 | 1,1230 [1,0963; 1,1514] | −0,0000 [−0,0005; 0,0005] | không xác định |
| Group128 | INT8 | 3.392e-07 | 5.301e-08 | 0,0261 [0,0240; 0,0281] | 0,0030 [0,0026; 0,0035] | 1,34 [1,13; 1,60] |
| Group128Asym | INT8 | 1.732e-07 | 4.424e-08 | 0,0124 [0,0112; 0,0135] | 0,0040 [0,0036; 0,0045] | 0,79 [0,69; 0,91] |
| SINQ128 | INT8 | 1.661e-07 | 4.378e-08 | 0,0435 [0,0418; 0,0453] | 0,0013 [0,0012; 0,0015] | 8,65 [7,67; 9,88] |

[Nguồn · a3/four_sources.csv](../results/a3/four_sources.csv)

<!-- four_noise -->
### ΔNLL trên tám lưới, INT4 và INT8

| Phương án | Bit | Số lưới | Trung bình | SD | Khoảng |
| --- | --- | --- | --- | --- | --- |
| MinMax (per-tensor) | INT4 | 8 | 3,2634 | 0,0347 | 3,2112 – 3,3178 |
| Group128 | INT4 | 8 | 0,2394 | 0,0040 | 0,2332 – 0,2449 |
| Group128Asym | INT4 | 8 | 0,2135 | 0,0088 | 0,1990 – 0,2242 |
| SINQ128 | INT4 | 8 | 0,1001 | 0,0043 | 0,0922 – 0,1075 |
| MinMax (per-tensor) | INT8 | 8 | 0,0645 | 0,0021 | 0,0608 – 0,0671 |
| Group128 | INT8 | 8 | 0,0027 | 0,0011 | 0,0013 – 0,0041 |
| Group128Asym | INT8 | 8 | 0,0004 | 0,0006 | −0,0002 – 0,0014 |
| SINQ128 | INT8 | 8 | 0,0002 | 0,0007 | −0,0007 – 0,0011 |

[Nguồn · a3/four_grid_noise.csv](../results/a3/four_grid_noise.csv)

<!-- four_pairs -->
### Hiệu ΔNLL trung bình trên tám lưới, INT4 và INT8

| Bit | So sánh | Trung bình | CI lưới và tài liệu | Cặp lưới thấp hơn |
| --- | --- | --- | --- | --- |
| INT4 | SINQ128 − Group128Asym | −0,1134 | [−0,1227; −0,1043] | 64/64 |
| INT4 | Group128Asym − Group128 | −0,0260 | [−0,0368; −0,0155] | 64/64 |
| INT4 | SINQ128 − Group128 | −0,1394 | [−0,1478; −0,1313] | 64/64 |
| INT4 | Group128 − MinMax (per-tensor) | −3,0239 | [−3,0893; −2,9572] | 64/64 |
| INT4 | Group128Asym − MinMax (per-tensor) | −3,0499 | [−3,1181; −2,9809] | 64/64 |
| INT4 | SINQ128 − MinMax (per-tensor) | −3,1633 | [−3,2289; −3,0960] | 64/64 |
| INT8 | SINQ128 − Group128Asym | −0,0002 | [−0,0011; 0,0006] | 41/64 |
| INT8 | Group128Asym − Group128 | −0,0023 | [−0,0033; −0,0012] | 63/64 |
| INT8 | SINQ128 − Group128 | −0,0025 | [−0,0032; −0,0018] | 64/64 |
| INT8 | Group128 − MinMax (per-tensor) | −0,0618 | [−0,0652; −0,0584] | 64/64 |
| INT8 | Group128Asym − MinMax (per-tensor) | −0,0640 | [−0,0674; −0,0611] | 64/64 |
| INT8 | SINQ128 − MinMax (per-tensor) | −0,0643 | [−0,0680; −0,0609] | 64/64 |

[Nguồn · a3/four_grid_pairs.csv](../results/a3/four_grid_pairs.csv)

<!-- format_quality -->
### Năm định dạng chạy thật trên GPU: chất lượng và bộ nhớ

| Mô hình | PPL | ΔNLL so với FP32 | GB trên GPU |
| --- | --- | --- | --- |
| bf16 | 11,5941 | 0,0013 [0,0011; 0,0014] | 3,441 |
| fp16 | 11,5803 | 0,0001 [0,0000; 0,0001] | 3,441 |
| fp32 | 11,5794 | 0,0000 [0,0000; 0,0000] | 6,882 |
| int4 | 14,5243 | 0,2266 [0,2180; 0,2353] | 1,371 |
| int8 | 11,6400 | 0,0052 [0,0048; 0,0057] | 2,054 |

[Nguồn · a3/format_quality.csv](../results/a3/format_quality.csv)

<!-- format_speed -->
### Các định dạng chạy thật trên GPU: thời gian qua các lượt đo

| Phép đo | Mô hình | Số lượt | Trung vị (ms) | So với BF16, thấp nhất – cao nhất |
| --- | --- | --- | --- | --- |
| prefill | fp32 | 4 | 66,66 | 1,14 – 1,94 |
| decode | fp32 | 4 | 26,83 | 0,86 – 0,89 |
| prefill | fp16 | 2 | 48,11 | 1,00 – 1,01 |
| decode | fp16 | 2 | 27,71 | 1,01 – 1,03 |
| prefill | bf16 | 4 | 52,03 | 1,00 – 1,00 |
| decode | bf16 | 4 | 29,66 | 1,00 – 1,00 |
| prefill | int8_group128_quant | 2 | 51,14 | 1,09 – 1,21 |
| decode | int8_group128_quant | 2 | 32,53 | 1,19 – 1,25 |
| prefill | int4_group128_quant | 4 | 55,61 | 0,95 – 1,59 |
| decode | int4_group128_quant | 4 | 27,31 | 0,90 – 0,91 |
| matmul_1 | fp32 | 4 | 0,03943 | 1,52 – 2,50 |
| matmul_1 | fp16 | 2 | 0,01803 | 1,01 – 1,02 |
| matmul_1 | bf16 | 4 | 0,01998 | 1,00 – 1,00 |
| matmul_1 | int8_group128_quant | 2 | 0,1363 | 6,95 – 8,60 |
| matmul_1 | int4_group128_quant | 4 | 0,01568 | 0,78 – 0,92 |
| matmul_256 | fp32 | 4 | 0,3997 | 11,90 – 12,16 |
| matmul_256 | fp16 | 2 | 0,04363 | 1,31 – 1,31 |
| matmul_256 | bf16 | 4 | 0,03324 | 1,00 – 1,00 |
| matmul_256 | int8_group128_quant | 2 | 0,1579 | 4,68 – 4,79 |
| matmul_256 | int4_group128_quant | 4 | 0,3615 | 10,67 – 11,02 |
| prefill | int4_group128_asym | 2 | 57,68 | 0,98 – 1,11 |
| decode | int4_group128_asym | 2 | 31,09 | 0,89 – 0,91 |
| prefill | int4_sinq128 | 2 | 59,31 | 1,01 – 1,14 |
| decode | int4_sinq128 | 2 | 33,73 | 0,97 – 0,98 |
| matmul_1 | int4_group128_asym | 2 | 0,01881 | 0,78 – 0,84 |
| matmul_1 | int4_sinq128 | 2 | 0,03104 | 1,31 – 1,34 |
| matmul_256 | int4_group128_asym | 2 | 0,3582 | 10,67 – 10,95 |
| matmul_256 | int4_sinq128 | 2 | 0,3643 | 10,85 – 11,13 |

[Nguồn · a3/format_repeats.csv](../results/a3/format_repeats.csv)

<!-- model -->
### Chất lượng và chi phí lưu trữ cấp mô hình

| Cấu hình | PPL | MSE cắt | MSE tròn | Phần cắt / MSE | Trọng số bị cắt | Byte trọng số | Forward (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bfloat16_storage | 11.579 | — | — | — | — | 4063581558 | 0.5171 |
| float16_storage | 11.579 | — | — | — | — | 4063581241 | 0.5155 |
| fp32_reference | 11.579 | — | — | — | — | 6882415323 | 0.5131 |
| group128_asym_int4 | 14.151 | 1.17e-07 | 1.35e-05 | 0.9% | 0.9515% | 2004977043 | 0.5164 |
| group128_asym_int8 | 11.589 | 3.77e-10 | 4.69e-08 | 0.8% | 0.7849% | 2709620803 | 0.5168 |
| group128_quant_int4 | 14.497 | 0 | 1.92e-05 | 0.0% | 0.0000% | 1993944851 | 0.5187 |
| group128_quant_int8 | 11.629 | 0 | 5.83e-08 | 0.0% | 0.0000% | 2698588459 | 0.5191 |
| minmax_int4 | 1.6251e+07 | 0 | 0.000605 | 0.0% | 0.0000% | 1949883283 | 0.5170 |
| minmax_int8 | 12.352 | 0 | 2.36e-06 | 0.0% | 0.0000% | 2654527291 | 0.5164 |
| sinq128_int4 | 12.817 | 1.14e-07 | 1.34e-05 | 0.8% | 0.9598% | 2007063475 | 0.5173 |
| sinq128_int8 | 11.58 | 3.63e-10 | 4.65e-08 | 0.8% | 0.7905% | 2711707235 | 0.5165 |

[Nguồn · matrix/a3-sinq-20261224/full/format_comparison.csv](../results/matrix/a3-sinq-20261224/full/format_comparison.csv)

<!-- model_ci -->
### CI ghép cặp theo tài liệu

| A | B | Số tài liệu | Δ NLL/token (B − A) | CI 95% |
| --- | --- | --- | --- | --- |
| fp32_reference | group128_asym_int4 | 62 | +0.20057 | [+0.19326; +0.20765] |
| fp32_reference | group128_quant_int4 | 62 | +0.22473 | [+0.21605; +0.23339] |
| fp32_reference | group128_quant_int8 | 62 | +0.00426 | [+0.00386; +0.00473] |
| group128_asym_int4 | group128_quant_int4 | 62 | +0.02416 | [+0.01752; +0.03040] |
| group128_asym_int4 | sinq128_int4 | 62 | -0.09903 | [-0.10573; -0.09208] |
| group128_quant_int4 | minmax_int4 | 62 | +13.92970 | [+13.84075; +14.01313] |
| group128_asym_int8 | sinq128_int8 | 62 | -0.00081 | [-0.00121; -0.00039] |
| float16_storage | bfloat16_storage | 62 | -0.00000 | [-0.00000; +0.00000] |

[Nguồn · matrix/a3-sinq-20261224/full/paired_ci.csv](../results/matrix/a3-sinq-20261224/full/paired_ci.csv)
