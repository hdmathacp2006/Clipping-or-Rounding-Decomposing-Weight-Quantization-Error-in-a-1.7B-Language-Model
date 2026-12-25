# Phân công nhóm 01 · A3

| Khóa trong `config.yaml` / `ket_qua.csv` | Thành viên | Phương án số học, phần phụ trách | Mục báo cáo | Duyệt |
|---|---|---|---|---|
| `ThanhVien1` | Phi Hùng (TV1) | MinMax; lưu trữ FP16/BF16; đối chứng MSE và bảng chính; cận γ của phân rã và cận khôi phục FP32; hình chính 21 mảnh | §1, §2.2, §3.1–3.2 | TV3 |
| `ThanhVien2` | Quang Nhật (TV2) | Group128Asym; độ lệch tâm và điểm đổi của zero-point; điều phối Modal; tương quan sai số với tín hiệu (siêu cộng tính) | §2.4, §3.4, §5.1, §5.3 | TV4 |
| `ThanhVien3` | Phước Hùng (TV3) | SINQ128; thí nghiệm nghịch theo chênh lệch cột; CI cấp mô hình; evaluator (KL, L2 tương đối); benchmark, hằng số bộ nhớ, bộ đệm, nhân ma trận; độ phủ plasmode | §2.5, §3.3, §3.6, §4.1–4.2, §5.4, §7 | TV1 |
| `ThanhVien4` | Phúc Tài (TV4) | Group128; thí nghiệm mật độ; codec INT4/INT8 và benchmark giải lượng tử; parity NumPy–PyTorch; quy tắc k; bảng quyết định; quét G trên khối; đóng gói | §2.3, §3.5, §4.3–4.4, §5.2, §6.1–6.2, §8 | TV2 |

Mỗi chủ phương án chạy, đo và đối chiếu kết quả của mình; cột `ghi_chu` của [ket_qua.csv](../results/ket_qua.csv) ghi khóa người phụ trách cho từng dòng. TV1 tích hợp kết quả chung, TV2 biên dịch báo cáo, TV3 kiểm chạy sạch.

**Đổi phương án ngày 24/12/2026.** ACIQ-Laplace được thay bằng SINQ128 (theo bài *SINQ*, arXiv 2509.22944). Quang Nhật nhận Group128Asym, trước do Phước Hùng phụ trách; Phước Hùng nhận SINQ128. Các tệp dự đoán cũ giữ nguyên tên người đã ghi dự đoán. Phán quyết của những dự đoán cần ACIQ nằm ở [data/lich_su](../data/lich_su/README.md).

**Phần bổ sung ngày 24/12/2026** do công cụ AI (Claude) viết theo yêu cầu của nhóm, chưa có thành viên nhận phụ trách: mã SINQ128 và các nghiên cứu trên mảnh ([tv3_sinq.py](../src/quant/tv3_sinq.py), [tiles.py](../src/experiments/tiles.py)), dự đoán [S1–S6](du_doan_sinq.md), lượt GPU về P99,9 ([threshold_mechanism.py](../src/gpu/threshold_mechanism.py), [mechanism.py](../src/predictions/mechanism.py)), điểm đổi theo độ lệch tâm (`switch_sweep` trong [curve_bands.py](../src/experiments/curve_bands.py)), đối chứng chép bộ nhớ ([complexity.py](../src/experiments/complexity.py)), chấm dự đoán tuần 8 ([week8.py](../src/predictions/week8.py)), bảng nguồn số ([traceability.py](../src/reporting/traceability.py)), sắp xếp lại mã ([result_rows.py](../src/reporting/result_rows.py), [scoring.py](../src/core/scoring.py), sơ đồ mã trong README và [test_structure.py](../tests/test_structure.py)), các ca kiểm tính tay cho làm tròn, zero-point và bề rộng CI ([test_numerics.py](../tests/test_numerics.py)); toàn bộ lời văn, bảng và hình của báo cáo LaTeX ([bao_cao.tex](bao_cao.tex), [latex.py](../src/reporting/latex.py), [render_report.py](../scripts/render_report.py)). Mỗi thành viên phải đọc, kiểm và sửa các mục mình phụ trách trước khi nộp.

**Phần bổ sung ngày 25/12/2026** cũng do công cụ AI (Claude) viết theo yêu cầu của nhóm: chia `src/` thành bảy thư mục, viết docstring, chạy từng thí nghiệm bằng `run_all.py --only` ([registry.py](../src/pipeline/registry.py), [runner.py](../src/pipeline/runner.py)); dự đoán [H1–H12](du_doan_han_che.md), mã bốn thí nghiệm GPU ([output_split.py](../src/gpu/output_split.py), [grids.py](../src/gpu/grids.py), [thresholds.py](../src/gpu/thresholds.py), [generalize.py](../src/gpu/generalize.py)) và phần chấm ([limits.py](../src/predictions/limits.py)); hai nghiên cứu CPU ([threshold_choice.py](../src/experiments/threshold_choice.py), [budget.py](../src/experiments/budget.py)). Tên người phụ trách ghi trong docstring là người cần đọc và nhận phần đó, không phải người đã viết mã.

**Dự đoán E4–E17 trên tập khối giữ lại** ([du_doan_E4_E17.md](du_doan_E4_E17.md), mã [holdout.py](../src/experiments/holdout.py) và [gpu_holdout.py](../src/gpu/gpu_holdout.py), phán quyết ở [holdout_verdicts.csv](../results/a3/holdout/holdout_verdicts.csv)). Dự đoán có hai người ghi theo thứ tự trong tiêu đề của `du_doan_E4_E17.md`; cột `owner` của tệp phán quyết ghi cùng khóa.

| Thành viên | Dự đoán phụ trách |
|---|---|
| TV1 | E7 cận giải lượng tử FP32; E8 nguồn sai số tại cực tiểu; E13 vị trí logits (cùng TV3); E15 MinMax và ACIQ theo số bit; E17 thí nghiệm nghịch (cùng TV2); E11 bộ đệm (cùng TV3) |
| TV2 | E6 hạng tương tác; E14 hai điểm sát P100; E16 ACIQ theo độ nặng đuôi; E17 thí nghiệm nghịch; E4 bảng quyết định (cùng TV4) |
| TV3 | E9 lưới Asym theo độ lệch nhóm; E10 độ phủ bootstrap theo cụm; E11 bộ đệm ấm/lạnh; E12 chi phí giải lượng tử (cùng TV4); E13 (cùng TV1) |
| TV4 | E4 bảng quyết định trên khối giữ lại; E5 tác hại tương đối k theo ngưỡng (GPU); E12 chi phí giải lượng tử theo số token |

Mã từng phương án: [TV1](../src/quant/tv1_minmax.py) · [TV2](../src/quant/tv2_group128_asym.py) · [TV3](../src/quant/tv3_sinq.py) · [TV4](../src/quant/tv4_group128.py).
