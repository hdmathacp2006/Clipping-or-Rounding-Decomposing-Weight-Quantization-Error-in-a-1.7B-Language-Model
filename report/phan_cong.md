# Tuyên bố phân công · Nhóm 01 · A3

| Thành viên | Phương án số học | Phần việc | Mục báo cáo |
|---|---|---|---|
| Nguyễn Phi Hùng (TV1) | **MinMax** ([mã](../src/quant/tv1_minmax.py)) | Lưu FP16/BF16, đối chứng MSE, cận sai số của phép tách, cận khôi phục FP32, hình chính, đối chiếu dự đoán | §1, §2.1–2.3, §3.1–3.3, §3.7, §8 |
| Tô Quang Nhật (TV2) | **Group128Asym** ([mã](../src/quant/tv2_group128_asym.py)) | Độ lệch tâm, tương quan giữa sai số và tín hiệu, tác hại của từng nguồn, chạy GPU trên Modal | §2.5, §3.5, §5.1, §5.3, Phụ lục A |
| Đặng Phước Hùng (TV3) | **SINQ128** ([mã](../src/quant/tv3_sinq.py)) | Thí nghiệm nghịch theo cột, CI và độ phủ, đo bộ nhớ, kiểm chạy từ bản sạch | §2.6–2.8, §3.4, §3.8, §4.1–4.2, §5.4, §7 |
| Trần Phúc Tài (TV4) | **Group128** ([mã](../src/quant/tv4_group128.py)) | Mật độ ngoại lai, codec INT4/INT8, chi phí giải lượng tử, cỡ nhóm, bảng quyết định, đóng gói | §2.4, §3.6, §4.3–4.4, §5.2, §6 |

**Phần mã và dự đoán.** Mỗi người chịu trách nhiệm chạy lại, sửa và giải thích phần của mình khi bảo vệ. Dòng `Phụ trách` ở đầu tệp mã ghi cùng phân công này; tệp không có dòng đó là phần dùng chung.

| Thành viên | Mã | Dự đoán |
|---|---|---|
| Phi Hùng (TV1) | Độ nhạy của NLL ([sensitivity](../src/gpu/sensitivity.py)), ngân sách ([budget](../src/experiments/budget.py)), chấm tuần 8 ([week8](../src/predictions/week8.py)), chạy và ghép kết quả ([registry](../src/pipeline/registry.py), [runner](../src/pipeline/runner.py), [result_rows](../src/reporting/result_rows.py)), ca kiểm tính tay ([test_numerics](../tests/test_numerics.py)) | [R1–R6](du_doan_kernel_do_nhay.md) |
| Quang Nhật (TV2) | Điểm đổi của zero-point (`switch_sweep` trong [switch_point](../src/experiments/switch_point.py)), đo trên hai GPU của Kaggle ([live](../src/gpu/live.py), [multi_gpu](../src/gpu/multi_gpu.py)), dựng bảng, hình và PDF ([latex](../src/reporting/latex.py), [render_report](../scripts/render_report.py)) | [E1–E3](du_doan_bo_sung.md) |
| Phước Hùng (TV3) | SINQ128 và nghiên cứu trên mảnh ([tv3_sinq](../src/quant/tv3_sinq.py), [tiles](../src/experiments/tiles.py)), lặp trên nhiều lưới và chấm dự đoán H1–H9 ([output_split](../src/gpu/output_split.py), [grids](../src/gpu/grids.py), [limits](../src/predictions/limits.py)), đo bốn phương án ở cùng ngưỡng, cùng tám lưới ([four_methods](../src/gpu/four_methods.py), [phát lại](../src/predictions/four_methods.py)), chấm NLL và CI ([scoring](../src/core/scoring.py)), dò số trong báo cáo về nguồn ([traceability](../src/reporting/traceability.py)), đo thời gian ([complexity](../src/experiments/complexity.py), [balance_cost](../src/experiments/balance_cost.py)), [test_structure](../tests/test_structure.py) | [S1–S6](du_doan_sinq.md), [H1–H9](du_doan_han_che.md), [M1–M10](du_doan_bon_phuong_an.md) |
| Phúc Tài (TV4) | P99,9 so với P100 ([threshold_mechanism](../src/gpu/threshold_mechanism.py), [mechanism](../src/predictions/mechanism.py)), chọn threshold ([thresholds](../src/gpu/thresholds.py), [threshold_choice](../src/experiments/threshold_choice.py)), kernel INT4 và năm định dạng chạy thật ([int4_kernel](../src/gpu/int4_kernel.py), [formats](../src/gpu/formats.py), [deployment](../src/predictions/deployment.py)) | [P1–P7, Q1–Q4](giao_thuc_P999.md), [K1–K4](du_doan_kernel_do_nhay.md), [M11–M12](du_doan_bon_phuong_an.md) |

`ThanhVien1`–`ThanhVien4` trong cột `ghi_chu` của [ket_qua.csv](../results/ket_qua.csv) là TV1–TV4. Duyệt chéo: TV3 duyệt TV1, TV4 duyệt TV2, TV1 duyệt TV3, TV2 duyệt TV4.

**Người phụ trách Group128Asym.** Trước ngày 24/12/2026 là Phước Hùng, nay là Quang Nhật; Phước Hùng nhận SINQ128. Vì vậy các tệp dự đoán cũ ghi Group128Asym dưới tên TV3.

**Phụ trách dự đoán.** Tuần 8: TV1, TV3 và TV4 mỗi người một dự đoán về phương án mình phụ trách lúc đó ([du_doan.md](du_doan.md)). E5–E14 ([tệp dự đoán](du_doan_E5_E14.md), [phán quyết](../results/a3/holdout/holdout_verdicts.csv)): TV1 phụ trách E7, E8, E11 và E13 (cùng TV3); TV2 phụ trách E6, E14; TV3 phụ trách E9, E10, E11 và E13 (cùng TV1), E12 (cùng TV4); TV4 phụ trách E5, E12 (cùng TV3). Các bộ còn lại theo bảng trên.
