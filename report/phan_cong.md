# Phân công nhóm 01 · A3

| Khóa trong `config.yaml` / `ket_qua.csv` | Thành viên | Phương án số học, phần phụ trách | Mục báo cáo | Duyệt |
|---|---|---|---|---|
| `ThanhVien1` | Phi Hùng (TV1) | MinMax; lưu trữ FP16/BF16; đối chứng MSE và bảng chính; cận γ của phân rã và cận khôi phục FP32; hình chính 21 khối | §1, §2.1, §3.1–3.2 | TV3 |
| `ThanhVien2` | Quang Nhật (TV2) | ACIQ-Laplace; kiểm proxy; thí nghiệm theo ngoại lai; điều phối Modal; tương quan sai số với tín hiệu (siêu cộng tính) | §2.2, §3.3, §5.1–5.2 | TV4 |
| `ThanhVien3` | Phước Hùng (TV3) | Group128Asym; dịch tâm; CI cấp mô hình; evaluator (KL, L2 tương đối); benchmark, hằng số bộ nhớ, bộ đệm, nhân ma trận; độ phủ plasmode | §3.4, §4.1–4.2, §7 | TV1 |
| `ThanhVien4` | Phúc Tài (TV4) | Group128; thí nghiệm mật độ; codec INT4/INT8 và benchmark giải lượng tử; parity NumPy–PyTorch; quy tắc k và bảng quyết định trên khối thật; quét G trên khối; đóng gói | §4.3, §6.1–6.2, §8 | TV2 |

Mỗi chủ phương án chạy, đo và đối chiếu kết quả của mình; cột `ghi_chu` của [ket_qua.csv](../results/ket_qua.csv) ghi khóa người phụ trách cho từng dòng. TV1 tích hợp kết quả chung, TV2 biên dịch báo cáo, TV3 kiểm chạy sạch.

**Phần bổ sung ngày 24/12/2026** do công cụ AI (Claude) viết theo yêu cầu của nhóm, chưa có thành viên nhận phụ trách: lượt GPU về P99,9 ([threshold_mechanism.py](../src/threshold_mechanism.py), [mechanism_analysis.py](../src/mechanism_analysis.py)), điểm đổi theo độ lệch tâm (`switch_sweep` trong [block_studies.py](../src/block_studies.py)), quét lưới mịn (`fine_minima` trong [blocks.py](../src/blocks.py)), đối chứng chép bộ nhớ ([complexity.py](../src/complexity.py)), chấm dự đoán tuần 8 ([week8_predictions.py](../src/week8_predictions.py)), bảng nguồn số ([traceability.py](../src/traceability.py)), sắp xếp lại mã ([result_rows.py](../src/result_rows.py), [scoring.py](../src/scoring.py), sơ đồ mã trong README và [test_structure.py](../tests/test_structure.py)), các ca kiểm tính tay cho làm tròn, zero-point và bề rộng CI ([test_numerics.py](../tests/test_numerics.py)); lời văn §3.5, §6.1, §6.2, §7, §8 của báo cáo được viết lại theo các phần này.

**Dự đoán E4–E17 trên tập khối giữ lại** ([du_doan_E4_E17.md](du_doan_E4_E17.md), mã [holdout.py](../src/holdout.py) và [gpu_holdout.py](../src/gpu_holdout.py), phán quyết ở [holdout_verdicts.csv](../results/a3/holdout/holdout_verdicts.csv)). Dự đoán có hai người ghi theo thứ tự trong tiêu đề của `du_doan_E4_E17.md`; cột `owner` của tệp phán quyết ghi cùng khóa.

| Thành viên | Dự đoán phụ trách |
|---|---|
| TV1 | E7 cận giải lượng tử FP32; E8 nguồn sai số tại cực tiểu; E13 vị trí logits (cùng TV3); E15 MinMax và ACIQ theo số bit; E17 thí nghiệm nghịch (cùng TV2); E11 bộ đệm (cùng TV3) |
| TV2 | E6 hạng tương tác; E14 hai điểm sát P100; E16 ACIQ theo độ nặng đuôi; E17 thí nghiệm nghịch; E4 bảng quyết định (cùng TV4) |
| TV3 | E9 lưới Asym theo độ lệch nhóm; E10 độ phủ bootstrap theo cụm; E11 bộ đệm ấm/lạnh; E12 chi phí giải lượng tử (cùng TV4); E13 (cùng TV1) |
| TV4 | E4 bảng quyết định trên khối giữ lại; E5 tác hại tương đối k theo ngưỡng (GPU); E12 chi phí giải lượng tử theo số token |

Mã từng phương án: [TV1](../src/tv1_minmax.py) · [TV2](../src/tv2_aciq.py) · [TV3](../src/tv3_group128_asym.py) · [TV4](../src/tv4_group128.py).

