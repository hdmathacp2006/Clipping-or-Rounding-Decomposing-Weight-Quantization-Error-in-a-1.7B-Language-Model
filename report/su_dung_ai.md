# Phần do công cụ AI viết · Nhóm 01 · A3

Nhóm dùng công cụ AI (Claude) để viết mã, chạy thí nghiệm và soạn báo cáo. Tệp này liệt kê những phần đó và người trong nhóm phụ trách từng phần, chia theo phương án số học của mỗi người ([phan_cong.md](phan_cong.md)).

**Phụ trách** nghĩa là đọc, chạy lại, đối chiếu kết quả và giải thích được phần đó khi bảo vệ, không phải là người đã viết mã. Tên người phụ trách trong docstring cũng hiểu như vậy.

| Phụ trách | Mã do AI viết | Dự đoán do AI viết |
|---|---|---|
| **Phi Hùng (TV1)**, MinMax và đối chứng FP32 | Độ nhạy của NLL theo hướng sai số ([sensitivity.py](../src/gpu/sensitivity.py)); ngân sách một phần mười ([budget.py](../src/experiments/budget.py)); chấm dự đoán tuần 8 ([week8.py](../src/predictions/week8.py)); chạy từng thí nghiệm ([registry.py](../src/pipeline/registry.py), [runner.py](../src/pipeline/runner.py)); ghép kết quả và nguồn từng số ([result_rows.py](../src/reporting/result_rows.py), [scoring.py](../src/core/scoring.py), [traceability.py](../src/reporting/traceability.py)); ca kiểm tính tay ([test_numerics.py](../tests/test_numerics.py)) | R1–R6 ([tệp](du_doan_kernel_do_nhay.md)) |
| **Quang Nhật (TV2)**, Group128Asym | Điểm đổi của zero-point theo độ lệch tâm (`switch_sweep` trong [curve_bands.py](../src/experiments/curve_bands.py)); dựng bảng, hình và PDF ([latex.py](../src/reporting/latex.py), [render_report.py](../scripts/render_report.py)) | E1–E3 ([tệp](du_doan_bo_sung.md)) |
| **Phước Hùng (TV3)**, SINQ128 | SINQ128 và các nghiên cứu trên mảnh ([tv3_sinq.py](../src/quant/tv3_sinq.py), [tiles.py](../src/experiments/tiles.py)); vì sao sai số đầu ra thấp hơn, đổi lưới, đổi mô hình và văn bản ([output_split.py](../src/gpu/output_split.py), [grids.py](../src/gpu/grids.py), [generalize.py](../src/gpu/generalize.py), [limits.py](../src/predictions/limits.py)); đo thời gian: đối chứng chép bộ nhớ, số vòng K, máy chủ ([complexity.py](../src/experiments/complexity.py), [balance_cost.py](../src/experiments/balance_cost.py)); sơ đồ mã ([test_structure.py](../tests/test_structure.py)) | S1–S6 ([tệp](du_doan_sinq.md)), H1–H12 ([tệp](du_doan_han_che.md)) |
| **Phúc Tài (TV4)**, Group128 | Vì sao P99,9 hại hơn P100 ([threshold_mechanism.py](../src/gpu/threshold_mechanism.py), [mechanism.py](../src/predictions/mechanism.py)); chọn threshold cho mô hình ([thresholds.py](../src/gpu/thresholds.py), [threshold_choice.py](../src/experiments/threshold_choice.py)); kernel INT4 trên GPU ([int4_kernel.py](../src/gpu/int4_kernel.py), [deployment.py](../src/predictions/deployment.py)) | P1–P7, Q1–Q4 ([tệp](giao_thuc_P999.md)), K1–K4 ([tệp](du_doan_kernel_do_nhay.md)) |

**Báo cáo.** Lời văn, bảng và hình của [bao_cao.tex](bao_cao.tex) cũng do công cụ AI soạn. Mỗi người phụ trách các mục ghi tên mình trong [phan_cong.md](phan_cong.md): đọc, kiểm và sửa trước khi nộp.

**Thời điểm.** Các phần trên được viết ngày 24 và 25/12/2026, riêng E1–E3 ngày 07/12/2026. Lúc viết từng bộ dự đoán và commit của nó ghi ở đầu tệp tương ứng. Việc chia `src/` thành bảy thư mục, viết docstring và viết lại hai tệp phân công cũng do công cụ AI làm.
