# A3 · Clipping or Rounding? Decomposing Weight Quantization Error in a 1.7B Language Model

**Tên tiếng Việt:** Cắt biên hay làm tròn: nguồn sai số nào lớn hơn

**Mã đề tài:** A3 (⋆⋆⋆) · **Nhóm:** 01 · Phương pháp số cho Khoa học Dữ liệu

Đồ án tách sai số cắt biên và sai số làm tròn khi lượng tử trọng số Qwen3-1.7B-Base, quét ngưỡng cắt để tìm cực tiểu, rồi đo hậu quả trên perplexity WikiText-2. Mô hình và dữ liệu cố định; biến độc lập là lưới lượng tử và luật chọn ngưỡng.

![Trên một trục số có các vạch của lưới: weight w1 nằm giữa hai vạch bị kéo về vạch gần nhất (rounding error), weight w2 nằm ngoài threshold c bị kéo về c (clipping error)](report/latex/hinh/co_che.png)

*Hai nguồn sai số trên lưới INT4. Kết quả đo ở [mục 6](#6-kết-quả-chính), bản đầy đủ trong [báo cáo PDF](report/Nhom01_BaoCao.pdf).*

## 1. Thành viên và phương án phụ trách

| Khóa trong `config.yaml` | Thành viên | Phương án | Mã |
| --- | --- | --- | --- |
| `ThanhVien1` | Phi Hùng | MinMax toàn tensor; lưu trữ FP16/BF16 | [src/quant/tv1_minmax.py](src/quant/tv1_minmax.py) |
| `ThanhVien2` | Quang Nhật | Group128Asym (zero-point nguyên) | [src/quant/tv2_group128_asym.py](src/quant/tv2_group128_asym.py) |
| `ThanhVien3` | Phước Hùng | SINQ128 (cân bằng hàng và cột rồi lượng tử như Asym) | [src/quant/tv3_sinq.py](src/quant/tv3_sinq.py) |
| `ThanhVien4` | Phúc Tài | Group128 đối xứng; codec INT4/INT8 | [src/quant/tv4_group128.py](src/quant/tv4_group128.py) |

Chi tiết phân công và mục báo cáo: [report/phan_cong.md](report/phan_cong.md). Khai báo dùng công cụ AI: [report/su_dung_ai.md](report/su_dung_ai.md).

### Sơ đồ mã trong `src/`

`scripts/run_all.py` đọc tham số rồi gọi `src/pipeline/runner.py`; danh sách thí nghiệm nằm ở `src/pipeline/registry.py`. Mã chia bảy thư mục, xếp thành sáu tầng. Một tệp chỉ được gọi tệp cùng tầng hoặc tầng dưới.

| Tầng | Thư mục | Việc |
| --- | --- | --- |
| 1 | `src/core/` | Nền: cấu hình, đọc ghi tệp, bootstrap, luật chấm |
| 2 | `src/quant/` | Lượng tử: bốn phương án và phép tách sai số |
| 3 | `src/experiments/` | Thí nghiệm CPU, mỗi tệp một câu hỏi |
| 3 | `src/gpu/` | Thí nghiệm GPU, chạy trên Modal |
| 4 | `src/predictions/` | Chấm dự đoán viết trước khi đo |
| 5 | `src/reporting/` | Dựng `ket_qua.csv`, bảng, dữ liệu hình và dò số của báo cáo |
| 6 | `src/pipeline/` | Danh sách thí nghiệm và cách chạy |

- **Thêm phương án:** viết một tệp ở `src/quant/` theo giao diện `strategy.py`, đăng ký trong `strategies.py`, khai người phụ trách trong `config.yaml`.
- **Thêm thí nghiệm:** viết một tệp ở `src/experiments/` có hàm `run(config)`, rồi thêm một mục vào `registry.py`.
- [tests/test_structure.py](tests/test_structure.py) báo lỗi khi bảng dưới thiếu tệp, một tệp gọi lên tầng trên, một tệp dài từ 500 dòng, một hàm dài quá 60 dòng, hoặc thiếu docstring.

<details>
<summary>Danh sách mọi tệp (84 tệp)</summary>

| Tầng | Tệp | Việc |
| --- | --- | --- |
| 1 | [core/config.py](src/core/config.py) | Đọc `config.yaml`, kiểm tra các mục bắt buộc và tính mã băm SHA-256 của cấu hình. |
| 1 | [core/history.py](src/core/history.py) | Phán quyết không tính lại được nữa, vì phương án mà chúng nói tới đã bị bỏ khỏi đồ án. |
| 1 | [core/io.py](src/core/io.py) | Đọc ghi CSV/JSON, kiểm SHA-256 và đo đỉnh bộ nhớ. Mọi tệp được ghi qua tệp tạm nên không bao giờ dở dang. |
| 1 | [core/scoring.py](src/core/scoring.py) | Luật chấm dùng chung cho mọi thí nghiệm: hòa, thắng, hạng và phán quyết. |
| 1 | [core/synthetic.py](src/core/synthetic.py) | Dữ liệu tổng hợp có seed, dùng chung cho các thí nghiệm CPU. |
| 1 | [core/uncertainty.py](src/core/uncertainty.py) | CI bootstrap ghép cặp theo tài liệu, và phép kiểm xem CI đó phủ giá trị đúng bao nhiêu phần trăm. |
| 2 | [quant/ops.py](src/quant/ops.py) | Chọn bộ phép toán NumPy hay PyTorch theo kiểu của mảng, để mã lượng tử chỉ viết một lần. |
| 2 | [quant/ops_base.py](src/quant/ops_base.py) | Giao diện chung của hai bộ phép toán lượng tử: `ops_numpy.py` (CPU) và `ops_torch.py` (GPU). Cả hai tính bằng FP64. |
| 2 | [quant/ops_numpy.py](src/quant/ops_numpy.py) | Bộ phép toán lượng tử bằng NumPy, dùng cho mọi thí nghiệm CPU. |
| 2 | [quant/ops_torch.py](src/quant/ops_torch.py) | Bộ phép toán lượng tử bằng PyTorch, dùng trên GPU; kết quả khớp bản NumPy (`tests/test_numerics.py`). |
| 2 | [quant/quantize.py](src/quant/quantize.py) | Lượng tử đều (đối xứng và bất đối xứng) và phân rã MSE thành phần cắt và phần làm tròn. |
| 2 | [quant/strategies.py](src/quant/strategies.py) | Danh sách bốn phương án của đồ án, mỗi thành viên một tệp. |
| 2 | [quant/strategy.py](src/quant/strategy.py) | Giao diện chung mà bốn phương án phải theo. |
| 2 | [quant/tv1_minmax.py](src/quant/tv1_minmax.py) | Phương án của ThanhVien1 (Phi Hùng): MinMax, một ngưỡng cho cả ma trận. |
| 2 | [quant/tv2_group128_asym.py](src/quant/tv2_group128_asym.py) | Phương án của ThanhVien2 (Quang Nhật): Group128Asym, mỗi nhóm 128 trọng số một scale và một zero-point. |
| 2 | [quant/tv3_sinq.py](src/quant/tv3_sinq.py) | Phương án của ThanhVien3 (Phước Hùng): SINQ128, cân bằng hàng và cột rồi mới lượng tử. |
| 2 | [quant/tv4_group128.py](src/quant/tv4_group128.py) | Phương án của ThanhVien4 (Phúc Tài): Group128, mỗi nhóm 128 trọng số một scale đối xứng. |
| 3 | [experiments/balance_cost.py](src/experiments/balance_cost.py) | Bước cân bằng của SINQ128 có tốn thời gian tỉ lệ với số vòng K không? |
| 3 | [experiments/block_data.py](src/experiments/block_data.py) | Đọc các bộ trọng số thật cắt từ Qwen, và hàm đã dùng để cắt chúng. |
| 3 | [experiments/blocks.py](src/experiments/blocks.py) | Ngưỡng tối ưu của ba phương án không cần đủ cột nằm ở đâu trên 21 khối 32 hàng? |
| 3 | [experiments/budget.py](src/experiments/budget.py) | Nếu chỉ còn một phần mười ngân sách GPU thì giữ phép đo nào, bỏ phép đo nào? |
| 3 | [experiments/cache_timing.py](src/experiments/cache_timing.py) | Cache nguội làm lượng tử chậm đi bao nhiêu (E11), và số token làm phần giải lượng tử giảm thế nào (E12)? |
| 3 | [experiments/complexity.py](src/experiments/complexity.py) | Thời gian và bộ nhớ của bốn phương án tăng theo số trọng số N với bậc nào? |
| 3 | [experiments/complexity_plots.py](src/experiments/complexity_plots.py) | Hai hình của phép đo độ phức tạp, vẽ lại từ các CSV trong `results/tv3`. |
| 3 | [experiments/copy_control.py](src/experiments/copy_control.py) | Đối chứng: chỉ chép bộ nhớ, không tính toán, thì thời gian có tăng nhanh hơn N không? |
| 3 | [experiments/coverage.py](src/experiments/coverage.py) | CI 95% bootstrap theo tài liệu phủ giá trị đúng bao nhiêu phần trăm? |
| 3 | [experiments/curve_bands.py](src/experiments/curve_bands.py) | Dải P10–P90 của đường cong MSE theo ngưỡng trên nhiều ma trận, và hàm vẽ dải đó (hình chính của báo cáo). |
| 3 | [experiments/decode_cost.py](src/experiments/decode_cost.py) | Giải lượng tử về FP32 và nhân `W @ X` tốn bao nhiêu với từng định dạng lưu? |
| 3 | [experiments/fixture.py](src/experiments/fixture.py) | Trên mẫu `k_proj` thật, ngưỡng nào cho MSE thấp nhất, và phần cắt hay phần làm tròn lớn hơn? |
| 3 | [experiments/group_size.py](src/experiments/group_size.py) | Đổi cỡ nhóm G thì MSE và số bit lưu trữ đổi thế nào, và lưới bất đối xứng có luôn hơn lưới đối xứng không? |
| 3 | [experiments/holdout.py](src/experiments/holdout.py) | Các dự đoán E4–E14 viết trước có đúng trên khối giữ lại (tầng 3, 15, 24, hàng ở giữa) không? |
| 3 | [experiments/k_rule.py](src/experiments/k_rule.py) | Nếu phạt sai số cắt nặng hơn đúng bằng mức đo trên mô hình thì ngưỡng nào thắng? |
| 3 | [experiments/outliers.py](src/experiments/outliers.py) | Ngoại lai dày đến đâu thì chia nhóm hết lợi, zero-point giúp gì khi lưới lệch, và lưu FP32 mất bao nhiêu? |
| 3 | [experiments/rounding_bounds.py](src/experiments/rounding_bounds.py) | Sai số dấu phẩy động có đủ nhỏ để tin đồng nhất thức MSE và bước khôi phục FP32 không? |
| 3 | [experiments/signal.py](src/experiments/signal.py) | Sai số cắt có làm đầu ra `W·x` co về 0 một cách có hệ thống không, và hai nguồn sai số có cộng dồn không? |
| 3 | [experiments/sinq_balance.py](src/experiments/sinq_balance.py) | Cân bằng hàng và cột làm MSE trọng số giảm ở mảnh nào, và đặc tính nào của mảnh báo trước điều đó? |
| 3 | [experiments/sinq_reversal.py](src/experiments/sinq_reversal.py) | Thí nghiệm nghịch của TV3: khi nào SINQ128 thua Group128Asym? |
| 3 | [experiments/switch_point.py](src/experiments/switch_point.py) | Nhóm lệch tâm bao nhiêu thì zero-point của Group128Asym đáng 8 bit thêm vào? |
| 3 | [experiments/threshold_choice.py](src/experiments/threshold_choice.py) | Cần chấm bao nhiêu tài liệu thì chọn đúng ngưỡng cắt cho mô hình? |
| 3 | [experiments/tiles.py](src/experiments/tiles.py) | Kết quả chính: MSE cắt, làm tròn và tổng của bốn phương án theo ngưỡng cắt, trên 21 mảnh đủ hàng của Qwen. |
| 3 | [experiments/timing_replay.py](src/experiments/timing_replay.py) | Phát lại các lượt đo thời gian đã lưu (có kiểm SHA-256) mà báo cáo trích số. |
| 3 | [gpu/checkpoint.py](src/gpu/checkpoint.py) | Tải mô hình và dữ liệu, đọc safetensors, và lưu hoặc khôi phục trọng số đã lượng tử. |
| 3 | [gpu/decompose.py](src/gpu/decompose.py) | Riêng cắt, hoặc riêng làm tròn, làm hại mô hình bao nhiêu? |
| 3 | [gpu/evaluator.py](src/gpu/evaluator.py) | Chấm PPL của mô hình FP32 trên các cửa sổ trượt; NLL cộng dồn bằng FP64 theo từng tài liệu. |
| 3 | [gpu/generalize.py](src/gpu/generalize.py) | Thứ hạng và ngưỡng tìm được trên Qwen3 và WikiText-2 có giữ nguyên ở mô hình khác, văn bản khác không? |
| 3 | [gpu/gpu_holdout.py](src/gpu/gpu_holdout.py) | Phần GPU của `report/du_doan_E4_E17.md`: E5 và E13, đo trong một lượt. |
| 3 | [gpu/grids.py](src/gpu/grids.py) | Thứ hạng của ba phương án có đổi khi lưới lượng tử đổi một chút không? |
| 3 | [gpu/int4_kernel.py](src/gpu/int4_kernel.py) | INT4 chạy thật trên GPU nhanh và gọn đến đâu, và có cho cùng PPL với cách khôi phục về FP32 không? |
| 3 | [gpu/matrix.py](src/gpu/matrix.py) | Lượt GPU chính trên Modal: quét trọng số, chấm mô hình và đóng gói bản lưu có SHA-256. |
| 3 | [gpu/multi_gpu.py](src/gpu/multi_gpu.py) | Lượt ma trận PPL của `matrix.py` chia cho nhiều GPU, dùng trên Kaggle T4 x2. Cách tính mọi con số giữ nguyên. |
| 3 | [gpu/output_split.py](src/gpu/output_split.py) | Vì sao SINQ128 có sai số đầu ra thấp hơn Group128Asym dù MSE trọng số ở nhiều ma trận cao hơn? |
| 3 | [gpu/scorer.py](src/gpu/scorer.py) | Khung chung của mọi thí nghiệm GPU: nạp mô hình, thay trọng số ngay trong bộ nhớ rồi chấm lại NLL. |
| 3 | [gpu/sensitivity.py](src/gpu/sensitivity.py) | Vì sao sai số đầu ra nhỏ hơn mà mô hình vẫn tệ hơn? Đo sai số theo hướng mà NLL nhạy. |
| 3 | [gpu/studies.py](src/gpu/studies.py) | Danh sách các thí nghiệm GPU mà `scripts/run_modal.py::study` chạy được. |
| 3 | [gpu/texts.py](src/gpu/texts.py) | Các tập văn bản dùng để chấm mô hình, và nơi đặt mô hình trên ổ dữ liệu của Modal. |
| 3 | [gpu/threshold_mechanism.py](src/gpu/threshold_mechanism.py) | Vì sao Group128 INT4 ở P99,9 hại mô hình hơn P100, dù MSE trọng số thấp hơn? |
| 3 | [gpu/thresholds.py](src/gpu/thresholds.py) | Chọn ngưỡng cắt trên văn bản khác thì có còn ra P100 không? |
| 3 | [gpu/variants.py](src/gpu/variants.py) | Trọng số khôi phục của ba phương án theo nhóm, với ngưỡng, lưới hoặc scale cột do thí nghiệm GPU chỉ định. |
| 4 | [predictions/deployment.py](src/predictions/deployment.py) | INT4 chạy thật có giữ đúng PPL không, và vì sao sai số đầu ra nhỏ hơn mà mô hình vẫn tệ hơn? Phát lại hai lượt GPU, chấm K1–K4, R1–R6. |
| 4 | [predictions/deployment_verdicts.py](src/predictions/deployment_verdicts.py) | Phán quyết K1–K4 và R1–R6 theo đúng các ngưỡng bác bỏ ghi trong `report/du_doan_kernel_do_nhay.md` trước khi chạy. |
| 4 | [predictions/early.py](src/predictions/early.py) | Chấm các dự đoán E1–E3 (`report/du_doan_bo_sung.md`) bằng số đo đã có trong `results/`. |
| 4 | [predictions/limits.py](src/predictions/limits.py) | Những hạn chế của kết quả chính nặng đến đâu? Phát lại bốn thí nghiệm GPU và chấm H1–H12. |
| 4 | [predictions/limits_verdicts.py](src/predictions/limits_verdicts.py) | Phán quyết H1–H12 theo đúng các ngưỡng bác bỏ ghi trong `report/du_doan_han_che.md` trước khi chạy. |
| 4 | [predictions/mechanism.py](src/predictions/mechanism.py) | Vì sao P99,9 hại mô hình hơn P100? Phát lại lượt GPU, chấm P1–P7 và thử luật zero-point trên 196 ma trận. |
| 4 | [predictions/score_all.py](src/predictions/score_all.py) | Chấm mọi tệp dự đoán của nhóm bằng số đo đã có trong `results/`. |
| 4 | [predictions/sinq.py](src/predictions/sinq.py) | SINQ128 trên mô hình: sai số đầu ra của 196 ma trận với đầu vào thật, và phán quyết S1–S6. |
| 4 | [predictions/week8.py](src/predictions/week8.py) | Chấm bảy dự đoán nộp ở tuần 8 (`report/du_doan.md`, commit e2e68de, 07/12/2026), commit trước khi đo. |
| 5 | [reporting/labels.py](src/reporting/labels.py) | Tên phương án và khuôn một dòng của `ket_qua.csv`. |
| 5 | [reporting/latex.py](src/reporting/latex.py) | Thân bảng và dữ liệu hình của `report/bao_cao.tex`, sinh từ `results/` bởi `scripts/render_report.py`. |
| 5 | [reporting/paired.py](src/reporting/paired.py) | CI ghép cặp theo tài liệu giữa các cấu hình của những lượt GPU đã lưu. |
| 5 | [reporting/report_tables.py](src/reporting/report_tables.py) | Ghép mọi bảng số của báo cáo thành một tệp Markdown, mỗi bảng có liên kết tới CSV nguồn. |
| 5 | [reporting/result_rows.py](src/reporting/result_rows.py) | Các dòng của `results/ket_qua.csv`: mỗi hàm đổi kết quả của một thí nghiệm thành dòng 7 cột. |
| 5 | [reporting/snapshots.py](src/reporting/snapshots.py) | PPL của mọi cấu hình là bao nhiêu? Phát lại các lượt GPU đã lưu, sau khi kiểm SHA-256. |
| 5 | [reporting/table_format.py](src/reporting/table_format.py) | Hàm định dạng dùng chung cho các bảng Markdown của báo cáo. |
| 5 | [reporting/tables_cost.py](src/reporting/tables_cost.py) | Các bảng chi phí: thời gian, bộ nhớ, giải lượng tử, nhân ma trận và độ phủ CI. |
| 5 | [reporting/tables_decision.py](src/reporting/tables_decision.py) | Bảng quyết định của báo cáo: đo đặc tính của trọng số, rồi chọn phương án và ngưỡng. |
| 5 | [reporting/tables_deployment.py](src/reporting/tables_deployment.py) | Các bảng của kernel INT4 thật, độ nhạy theo hướng và phép đo thời gian trên máy chủ. |
| 5 | [reporting/tables_limits.py](src/reporting/tables_limits.py) | Các bảng của bốn thí nghiệm về hạn chế (H1–H12), nghiên cứu chọn ngưỡng và ngân sách. |
| 5 | [reporting/tables_model.py](src/reporting/tables_model.py) | Các bảng đo trên mô hình: sai số đầu ra, ngưỡng, cơ chế P99,9 và từng nguồn sai số. |
| 5 | [reporting/tables_predictions.py](src/reporting/tables_predictions.py) | Các bảng phán quyết: dự đoán, số đo được, đúng hay sai. |
| 5 | [reporting/tables_weight.py](src/reporting/tables_weight.py) | Các bảng đo trên trọng số: ngưỡng tối ưu, SINQ, điểm đổi của zero-point, cỡ nhóm và cận làm tròn. |
| 5 | [reporting/traceability.py](src/reporting/traceability.py) | Dò nguồn của mọi con số gõ trong báo cáo về đúng ô trong `results/`. |
| 6 | [pipeline/registry.py](src/pipeline/registry.py) | Danh sách mọi thí nghiệm của `run_all.py`, theo đúng thứ tự chạy. |
| 6 | [pipeline/runner.py](src/pipeline/runner.py) | Chạy tất cả hoặc vài thí nghiệm, rồi ghép `results/ket_qua.csv`. |

</details>

<details>
<summary>Tệp cũ nay ở đâu (đổi ngày 25/12/2026)</summary>

| Trước | Nay |
| --- | --- |
| `src/ops.py` | `src/quant/ops_base.py`, `ops_numpy.py`, `ops_torch.py`, `ops.py` |
| `src/complexity.py` | `src/experiments/complexity.py`, `complexity_plots.py`, `copy_control.py`, `cache_timing.py`, `decode_cost.py`, `timing_replay.py` |
| `src/block_studies.py` | `src/experiments/blocks.py`, `group_size.py`, `k_rule.py`, `rounding_bounds.py`, `signal.py`, `switch_point.py`, `curve_bands.py` |
| `src/sinq_studies.py` | `src/experiments/tiles.py`, `sinq_balance.py`, `sinq_reversal.py` |
| `src/sweep.py`, `controlled_studies.py`, `blocks.py` | `src/experiments/fixture.py`, `outliers.py`, `block_data.py` |
| `src/report_tables.py` | `src/reporting/report_tables.py` và các tệp `tables_*.py` |
| `src/reporting.py`, `report_latex.py`, `model_comparisons.py` | `src/reporting/snapshots.py`, `latex.py`, `paired.py` |
| `src/*_predictions.py`, `mechanism_analysis.py`, `sinq_model.py` | `src/predictions/week8.py`, `early.py`, `mechanism.py`, `sinq.py`, `score_all.py` |
| `src/tv1_minmax.py` … `tv4_group128.py`, `quantize.py`, `strategies.py`, `strategy.py` | cùng tên, trong `src/quant/` |
| `src/config.py`, `io.py`, `scoring.py`, `uncertainty.py`, `synthetic.py`, `history.py` | cùng tên, trong `src/core/` |
| `src/matrix.py`, `decompose.py`, `evaluator.py`, `checkpoint.py`, `gpu_holdout.py`, `threshold_mechanism.py` | cùng tên, trong `src/gpu/` |

</details>

## 2. Cách cài

Chỉ cần Python 3.12 hoặc 3.13 và các gói trong `requirements.txt`. Từ thư mục gốc:

```
pip install -r requirements.txt
```

Trên Windows, nên dùng môi trường ảo:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. Cách chạy

```
python scripts/run_all.py --config config.yaml
pytest -q
```

Chạy từng thí nghiệm nhỏ:

```
python scripts/run_all.py --config config.yaml --list
python scripts/run_all.py --config config.yaml --only threshold_choice
python scripts/run_all.py --config config.yaml --only blocks,k_rule
```

- `--list` in tên, người phụ trách, thời gian và câu hỏi của từng thí nghiệm. Docstring đầu mỗi tệp ghi đầu vào, đầu ra và lệnh chạy riêng.
- `--only` tự chạy những thí nghiệm đứng trước mà còn thiếu kết quả, rồi ghép lại `ket_qua.csv`. Phần của từng thí nghiệm nằm ở `results/ket_qua/`, trạng thái ở [thi_nghiem.json](results/thi_nghiem.json).
- Đổi `config.yaml` thì các phần cũ bị coi là hết hạn, nên không bao giờ trộn số của hai cấu hình.
- Không có `--only` thì luôn làm lại từ đầu; đây là lệnh dùng khi chấm bài.

Lệnh thứ nhất sinh lại toàn bộ `results/` từ đầu: quét ngưỡng trên fixture, thí nghiệm nghịch, chấm các tệp dự đoán (mục 6.1), benchmark độ phức tạp và giải lượng tử, phát lại các snapshot GPU đã kiểm SHA-256, [bảng bảy cột](results/ket_qua.csv) và [bảng số cho báo cáo](results/bang_bao_cao.md). Không truy cập mạng; mọi đường dẫn tính từ thư mục gốc. Mọi tham số và hạt giống nằm trong [config.yaml](config.yaml). Đổi một dòng `seed` ở đầu tệp là đổi mọi nguồn ngẫu nhiên của phần CPU (các khóa `*_seed` khác được dời theo khi nạp, xem `apply_master_seed` trong [src/core/config.py](src/core/config.py)); chỉ bốn hoán vị `shuffle_seeds` cố định vì thuộc về lượt GPU đã lưu. Đã chạy thử với `seed` 20261224 và 7: mọi phán quyết trên các tệp dự đoán (trừ hai phép bấm giờ E11, E12) và mọi bên thắng trong bảng quyết định giữ nguyên. Các kiểm thử đối chiếu số trong báo cáo tự bỏ qua khi `seed` khác `report_seed`, vì báo cáo ghi số của bản nộp.

Sổ tay [Nhom01_DoAn.ipynb](Nhom01_DoAn.ipynb) chạy cùng quy trình rồi trình bày kết quả; hàm tính toán vẫn nằm trong `src/`. Cài `pip install -r requirements-notebook.txt`, rồi mở bằng `jupyter lab` và chọn *Run All*, hoặc chạy `python -m nbconvert --to notebook --execute Nhom01_DoAn.ipynb`. Đã đo trên môi trường cài sạch (Python 3.12): 3,3 phút ngày 24/12/2026; 9,4 phút ngày 25/12/2026 khi máy chỉ còn khoảng 3 GB RAM trống. Bản báo cáo nộp: [report/Nhom01_BaoCao.pdf](report/Nhom01_BaoCao.pdf).

### Chạy trên Kaggle

[Nhom01_DoAn_Kaggle.ipynb](Nhom01_DoAn_Kaggle.ipynb) chạy từ đầu đến cuối trên Kaggle: tự tải mã từ nhánh `main` của kho này, tải checkpoint và WikiText-2, đo ma trận perplexity trên hai GPU T4 ([scripts/run_multi_gpu.py](scripts/run_multi_gpu.py)), chạy đủ 25 thí nghiệm CPU và trình bày kết quả. Hai GPU chia nhau cửa sổ văn bản, vẫn chấm đủ 62 tài liệu ở FP32; trên một mô hình nhỏ, NLL mỗi token khớp cách chạy một GPU tới 10⁻⁷. Đây là bản đo lại trên GPU nên lâu hơn 15 phút; sổ tay nộp, chạy trong 15 phút, là `Nhom01_DoAn.ipynb`. Tải tệp lên bằng *Create → Notebook → File → Import Notebook*, chọn *Accelerator: GPU T4 x2* và *Internet: On*, rồi *Save & Run All*. Biến `GPU_STAGE` ở ô đầu chọn `full`, `pilot` (thử nhanh) hoặc `off` (chỉ phát lại lượt đã lưu). Các lượt GPU phụ (E2, quy tắc k, E5, E13) vẫn được phát lại từ `data/saved_runs/`.

## 4. Thời gian chạy đã đo

| Lệnh | Thời gian | Máy |
| --- | --- | --- |
| `run_all.py` (25 thí nghiệm, bản nộp, 25/12/2026) | 287 s (khoảng 5 phút), chạy bằng pin, còn khoảng 1,1 GB RAM trống | Windows 11, Intel Core Ultra 7 155H, Python 3.12 |
| `run_all.py` (có SINQ128 và mảnh đủ hàng, 24/12/2026) | 239–250 s (khoảng 4 phút) khi cắm sạc; 519 s khi chạy bằng pin | Windows 11, Intel Core Ultra 7 155H, Python 3.12 |
| `run_all.py` (trước khi có SINQ128, 24/12/2026) | 216 s (khoảng 3,6 phút) | Windows 11, Intel Core Ultra 7 155H, còn khoảng 2,9 GB RAM trống, Python 3.12 |
| `run_all.py` (có E4–E17 và phát lại GPU E5/E13) | 382 s (khoảng 6,4 phút), gồm E11/E12 lặp 3 vòng | Windows 11, Intel Core Ultra 5 125H, 16 GB, Python 3.12.10, trong khi các phiên khác cùng chạy trên máy |
| `run_all.py` (trước khi thêm E4–E17) | khoảng 3 phút (182 s) | Windows 11, Intel Core Ultra 5 125H, 16 GB, còn ≥ 3 GB RAM trống, Python 3.12.10 |
| `run_all.py` | 491 s (khoảng 8 phút), benchmark độ phức tạp 367 s | cùng máy, còn 2,5 GB RAM trống |
| `run_all.py` | 1.284 s (khoảng 21 phút) | cùng máy khi chỉ còn khoảng 0,7 GB RAM trống (bị swap) |
| `run_all.py` | khoảng 70 s | Linux, Python 3.13, máy rảnh (lượt chấm thử trước khi sửa) |
| `Nhom01_DoAn.ipynb` | 5,9 phút, gồm cả một lượt `run_all.py` | Windows 11, Intel Core Ultra 7 155H, Python 3.12 |
| `pytest -q` | 42 s (253 qua, 14 bỏ qua vì môi trường này không có `torch` và `modal`) | cùng máy |

`run_all.py` in thời gian tích lũy sau mỗi pha. Trần 15 phút chỉ giữ được khi máy còn RAM trống: đóng ứng dụng khác trước khi chạy. Benchmark chiếm phần lớn thời gian: mỗi cỡ chạy trong một tiến trình riêng, cỡ lớn nhất dùng khoảng 1 GiB RAM. Nếu cần rút ngắn, giảm `analysis.complexity_repeats` hoặc bỏ cỡ lớn trong `analysis.complexity_sizes`, và ghi lại thay đổi khi so sánh kết quả.

Khi so hai lần chạy, bỏ qua cột `thoi_gian_s` và `bo_nho_byte` của `ket_qua.csv`. Các tệp benchmark (`results/tv3/complexity_*.csv`, `beyond_l3_slopes.csv`, `dequant_*.csv`), `matmul_cost.csv`, hai phần `complexity.csv`, `decode.csv` trong `results/ket_qua/` và các hình vẽ từ chúng đo thời gian/bộ nhớ nên thay đổi giữa các lần chạy; mọi tệp còn lại là tất định.

Vì vậy mọi số bấm giờ trong báo cáo lấy từ một lượt đo cố định, [data/saved_runs/timing/timing-20261224-sinq/](data/saved_runs/timing/timing-20261224-sinq/manifest.json) (`analysis.timing_snapshot`). `run_all.py` kiểm SHA-256 rồi phát lại lượt này vào [results/tv3/report_run/](results/tv3/report_run/matmul_cost.csv) và `results/tv3/large/`; số đo của chính lần chạy hiện tại nằm ngay trong `results/tv3/`. Nếu hệ điều hành không báo cỡ L2/L3, `cache_levels.csv` để trống hai cột `cache_bytes` và `crossing_n`, các phép đo khác vẫn chạy.

### Phần chạy riêng, không nằm trong `run_all.py`

| Tập lệnh | Làm gì | Kết quả đã lưu, nộp kèm | Thời gian |
| --- | --- | --- | --- |
| `python scripts/bench_large.py --config config.yaml` | Benchmark độ phức tạp như trong `run_all.py`, thêm hai cỡ 8.388.608 và 16.777.216 trọng số (`analysis.complexity_sizes_large`) | [results/tv3/large/](results/tv3/large/complexity_slopes.csv): `complexity_loglog.csv`, `complexity_slopes.csv`, `complexity_summary.csv`, `cache_levels.csv`, `memory_constant.csv` | Lượt đã lưu không ghi thời gian tổng. 440 lần đo trong `complexity_loglog.csv` (4 phương án × 2 pha × 11 cỡ × 5 lần) cộng lại 89,8 s; thời gian thực dài hơn vì còn khởi động tiến trình cho mỗi cỡ, sinh dữ liệu, lượt làm nóng và bootstrap độ dốc |
| `python scripts/save_timing_run.py --config config.yaml` | E11, E12 và mọi số thời gian mà báo cáo trích; `--controls` đo đối chứng chép bộ nhớ, số vòng K của SINQ128 và chi phí khôi phục INT4 | `data/saved_runs/timing/`, phát lại vào [results/tv3/report_run/](results/tv3/report_run/matmul_cost.csv) và [results/tv3/server/](results/tv3/server/doubling.csv) | E11, E12 khoảng 2 phút; `--controls` khoảng 2 phút trên máy chủ |
| `modal run scripts/run_modal.py::...` (mục 8) | Ma trận perplexity và các lượt E2, quy tắc k, E5/E13 trên GPU | `data/saved_runs/` (kiểm SHA-256, `run_all.py` phát lại) | Giây GPU của từng snapshot: [results/gpu_runs.csv](results/gpu_runs.csv) |

`run_all.py` không gọi `bench_large.py` để giữ dưới 15 phút, chỉ phát lại lượt đã lưu vào `results/tv3/large/` (ghi đè lượt đo mới nếu có); ở cỡ 8M và 16M, RSS đỉnh mỗi tiến trình lên tới 1,06 GiB (`peak_rss_bytes` trong `complexity_summary.csv`). Đo thời gian khi chạy lại (PowerShell, ghi đè `results/tv3/large/`):

```powershell
Measure-Command { .\.venv\Scripts\python.exe scripts/bench_large.py --config config.yaml } | Select-Object TotalSeconds
```

## 5. Thư viện và phiên bản cho phần thuật toán

| Phần | Thư viện |
| --- | --- |
| Làm tròn half-even, cắt, phân vị, tổng float64 trên CPU | NumPy 2.5.4 (`rint`, `clip`, `quantile`) |
| Cùng các phép trên GPU | PyTorch 2.15.0 (`round`, `clamp`, `quantile`), CUDA 13.2 |
| Mô hình, tokenizer | transformers 4.57.6 |
| Đọc/ghi checkpoint lượng tử | safetensors 0.8.0 |
| Hình trong `results/` | matplotlib 3.9.2 |
| Báo cáo và hình trong báo cáo | XeLaTeX, pgfplots |

Phiên bản GPU được ghi trong snapshot và ghim trong [requirements-gpu.txt](requirements-gpu.txt). Phần nhóm tự viết: phân rã sai số, cân bằng hàng–cột của SINQ, codec INT4, bootstrap ghép cặp, benchmark và hồi quy log–log.

## 6. Kết quả chính

![Tám ô: hàng trên INT4, hàng dưới INT8, mỗi cột một phương án; đường clipping giảm và đường rounding tăng khi nới threshold](report/latex/hinh/nguong.png)

**Hình kết quả chính.** MSE chia cho phương sai σ² của mảnh, theo threshold. Đường là trung vị, dải mờ là P10–P90 của 21 mảnh lấy từ checkpoint, mỗi mảnh gồm mọi hàng của 128 cột liền nhau. Đi sang phải là cắt ít dần; vạch đứng là ngưỡng tối ưu trung vị, ghi trong ngoặc. Số: [tiles_curve_bands.csv](results/a3/tiles_curve_bands.csv).

- **Ngưỡng tối ưu:** trung vị INT4 là P98,95 (per-tensor), P99,45 (Group128) và P99,5 (Group128Asym, SINQ128). Tại đó làm tròn chiếm 65% MSE của per-tensor và 90–94% MSE của ba phương án theo nhóm. Ở INT8 cắt gần như không giúp phương án theo nhóm: MSE giảm chưa tới 0,1% so với P100.
- **SINQ128 không phải lúc nào cũng tốt hơn Asym về MSE trọng số:** MSE thấp hơn ở 15/21 mảnh giữ lại, tỉ số 0,92–1,02. Lý do: cột có σ lớn chưa chắc giữ cực trị của hàng, mà cực trị mới quyết định bước lượng tử. Công thức theo bước (ρ) đoán đúng phía ở 41/42 mảnh ([tiles_methods.csv](results/a3/tiles_methods.csv)); trên dữ liệu tổng hợp MSE đổi từ −55% đến +131% ([sinq_reversal.csv](results/a3/sinq_reversal.csv)).
- **Cắt hại hơn làm tròn:** với Group128 INT4, mỗi đơn vị MSE cắt làm tăng NLL/token gấp 5,1 lần một đơn vị MSE tròn. Cơ chế: sai số cắt tương quan dương với đầu ra của lớp, sai số tròn ≈ 0.
- **MSE trọng số chọn sai ngưỡng:** từ P100 xuống P99,5, MSE giảm nhưng ΔNLL tăng; P100 tốt nhất trong 6 ngưỡng của Group128 đo trên mô hình ([mechanism_variants.csv](results/a3/mechanism_variants.csv)). Quy tắc k (chọn P99,9) vì vậy sai: ΔNLL +0,0554 [0,0506; 0,0599], PPL 15,32 so với 14,50.
- **Hướng của sai số giải thích được chỗ đó:** khai triển ΔNLL ≈ ⟨∇L, δ⟩ + ½⟨δ, Fδ⟩ (F là ma trận Fisher) xếp đúng thứ tự cả sáu biến thể INT4 đã thử, kể cả cặp P99,9 và P100 mà MSE và sai số đầu ra đều xếp ngược. Con số dự báo cao hơn thực tế 1,10–1,37 lần ([sensitivity_variants.csv](results/a3/sensitivity_variants.csv)).
- **Giữ weight ở INT4 trên GPU:** ΔNLL lệch không quá 0,0019 so với cách khôi phục về FP32, bộ nhớ ít hơn BF16 2,5 lần. Tốc độ gần như không lợi: sinh token nhanh hơn 3–10%, đọc 256 token thì chậm hơn 11–21% ([kernel_quality.csv](results/a3/kernel_quality.csv), [kernel_speed.csv](results/a3/kernel_speed.csv)).
- **Bảng quyết định có điểm đổi đo được:** ở INT8, zero-point của Asym đáng thêm bit khi độ lệch tâm của nhóm d ≥ 0,04. Công thức bước dự báo 0,040; ép d trên nhóm thật thì lựa chọn đổi giữa 0,04 và 0,05 ([switch_summary.csv](results/a3/switch_summary.csv)). Trên 196 tensor đầy đủ Asym có MSE thấp nhất ở mọi tensor ([tensor_decision.csv](results/a3/tensor_decision.csv)).
- **Cấp mô hình:** SINQ128 cho PPL thấp nhất ở INT4: 12,82, so với 14,15 của Group128Asym, 14,50 của Group128 và 11,58 của FP32. ΔNLL/token SINQ128 − Asym = −0,0990 [−0,1057; −0,0921], 62 tài liệu ghép cặp. Ở INT8 hai phương án chỉ chênh −0,0008 ([paired_ci.csv](results/matrix/a3-sinq-20261224/full/paired_ci.csv)).
- **Thứ hạng INT4 giữ nguyên khi đổi điều kiện:** SINQ128 < Group128Asym < Group128 về ΔNLL ở 64/64 cặp của 8 lưới, trên SmolLM2-1.7B và trên văn bản web C4 ([limits_grid_pairs.csv](results/a3/limits_grid_pairs.csv), [limits_context_pairs.csv](results/a3/limits_context_pairs.csv)). Trung bình 8 lưới: SINQ128 − Asym = −0,1134 [−0,1227; −0,1043], bốc lại cả lưới lẫn tài liệu.
- **P100 là ngưỡng an toàn, không phải ngưỡng tốt nhất duy nhất:** P99,99 lệch P100 không quá 0,002 ở cả ba phương án theo nhóm; SINQ128 chịu được tới P99,95 ([limits_scores.csv](results/a3/limits_scores.csv)).
- **Vì sao, dù MSE trọng số gần bằng nhau:** sai số đầu ra với đầu vào thật của SINQ128 INT4 thấp hơn Asym ở 192/196 ma trận, trung vị −24%, trong khi MSE trọng số chỉ giảm 1% ([sinq_output_summary.csv](results/a3/sinq_output_summary.csv)). Tách ba phần: chỗ đặt sai số −0,221, độ lớn −0,010, tương quan 0,000 ([limits_split_summary.csv](results/a3/limits_split_summary.csv)). Xáo cột của ma trận sai số, giữ nguyên MSE, thì SINQ128 tệ hơn cả Asym.

**MSE nhỏ nhất không cho mô hình tốt nhất.** Group128 INT4: MSE của trọng số thấp nhất ở P99,5, nhưng ΔNLL thấp nhất ở P100, tức không cắt ([mechanism_variants.csv](results/a3/mechanism_variants.csv)).

![Hai đồ thị theo sáu threshold: MSE thấp nhất ở P99,5, ΔNLL trên mỗi token thấp nhất ở P100](report/latex/hinh/mo_hinh_theo_nguong.png)

**SINQ128 thắng nhờ chỗ đặt sai số.** Mỗi chấm là một trong 196 ma trận, SINQ128 chia cho Group128Asym ở INT4. MSE trọng số gần như bằng nhau, nhưng sai số đầu ra thấp hơn ở 192 ma trận ([sinq_output.csv](results/a3/sinq_output.csv)).

<img src="report/latex/hinh/dau_ra.png" width="460" alt="Đồ thị phân tán: tỉ số MSE của trọng số quanh 1, tỉ số sai số đầu ra phần lớn dưới 1">

**Thí nghiệm nghịch.** Đổi từng đặc tính của dữ liệu cho tới khi bên thắng đổi, rồi so với công thức dự báo ([sinq_reversal.csv](results/a3/sinq_reversal.csv), [switch_summary.csv](results/a3/switch_summary.csv)).

![Ba đồ thị: SINQ128 thắng khi độ lệch chuẩn các cột chênh nhau, thua khi đỉnh nằm ở cột có σ nhỏ; zero-point hết đáng dùng khi độ lệch tâm d nhỏ hơn khoảng 0,04](report/latex/hinh/nghich.png)

**Chi phí.** SINQ128 quantize chậm hơn Group128Asym 4–10 lần; cả bốn phương án có thời gian tăng gần tuyến tính theo số trọng số ([complexity_summary.csv](results/tv3/large/complexity_summary.csv)).

![Hai đồ thị log–log theo số trọng số N: tổng thời gian và thời gian mỗi trọng số của bốn phương án](report/latex/hinh/thoi_gian.png)

Chi tiết trong [báo cáo](report/Nhom01_BaoCao.pdf).

### 6.1 Các tệp dự đoán

Đồ án dùng bốn phương án: MinMax, Group128, Group128Asym và SINQ128. Vài dự đoán viết trước 24/12/2026 (E4, E15, E16, E17, một dự đoán tuần 8, hai hàng E2) cần một phương án nhóm đã bỏ nên không chạy lại được; phán quyết của chúng, gồm cả các dự đoán sai, đọc từ [data/lich_su](data/lich_su/README.md).

| Tệp | Nội dung | Có commit trước lượt đo? | Chấm ở |
| --- | --- | --- | --- |
| [du_doan.md](report/du_doan.md) | 7 dự đoán nộp tuần 8. Nội dung trùng bản commit `e2e68de` (07/12/2026); ngày 21/12 phần E1–E3 từng được nối vào tệp này, ngày 24/12 đã tách ra tệp dưới | Ba dự đoán λ: có, trước số liệu 1.7B (05/12), khi đã biết kết quả trên fixture cũ. Bốn dự đoán TV1–TV4: không chứng thực được, commit cùng đợt với kết quả (07/12, 00:55) | [week8_verdicts.csv](results/a3/week8_verdicts.csv): đúng 6/7 |
| [du_doan_bo_sung.md](report/du_doan_bo_sung.md) | E1–E3, AI viết | Có | [e1_e3_verdicts.csv](results/a3/e1_e3_verdicts.csv): đúng 19/22 |
| [du_doan_E4_E17.md](report/du_doan_E4_E17.md) | E4–E17 trên khối giữ lại | Không | [holdout_verdicts.csv](results/a3/holdout/holdout_verdicts.csv), [timing_verdicts.csv](results/tv3/report_run/timing_verdicts.csv): đúng 6, sai 6, E11 và E12 không kết luận |
| [du_doan_sinq.md](report/du_doan_sinq.md) | S1–S6 về SINQ128, AI viết | Có, commit `8d3d0a4` trước mọi phép đo SINQ128 | [sinq_verdicts.csv](results/a3/sinq_verdicts.csv): S1–S5 đúng, S6 sai |
| [du_doan_han_che.md](report/du_doan_han_che.md) | H1–H12 về hạn chế: vì sao SINQ128 tốt hơn, lưới khác, ngưỡng, mô hình và văn bản khác; AI viết | Có, commit `924e4ed` trước cả lượt chạy thử | [limits_verdicts.csv](results/a3/limits_verdicts.csv): đúng 10/12; H8, H9 sai |
| [du_doan_kernel_do_nhay.md](report/du_doan_kernel_do_nhay.md) | K1–K4 về INT4 chạy thật trên GPU, R1–R6 về hướng nhạy của NLL; AI viết | Có, commit `c23e739` trước cả lượt chạy thử | [deployment_verdicts.csv](results/a3/deployment_verdicts.csv): đúng 6/10; K2, K3, K4, R5 sai |
| [giao_thuc_P999.md](report/giao_thuc_P999.md) | P1–P7 và Q1–Q4 về P99,9, AI viết | Có, trước lượt đầy đủ; lượt chạy thử chạy trước commit vài phút (ghi trong tệp) | [mechanism_verdicts.csv](results/a3/mechanism_verdicts.csv): đúng 7/11 |

E4–E17 đo trên [data/blocks_holdout/](data/blocks_holdout/README.md): 21 khối từ lớp 3, 15, 24, lấy 32 hàng giữa tensor. Mã: [src/experiments/holdout.py](src/experiments/holdout.py) (CPU) và [src/gpu/gpu_holdout.py](src/gpu/gpu_holdout.py) (GPU).

| Dự đoán | Nội dung | Phụ trách | Chạy ở đâu | Kết quả |
| --- | --- | --- | --- | --- |
| E4, E15, E16, E17 | Dự đoán cần phương án đã bỏ | TV1, TV2, TV4 | Đã đóng băng | [phan_quyet_cu.csv](data/lich_su/phan_quyet_cu.csv) |
| E8 | Nguồn sai số tại cực tiểu, Group128 INT4 | TV1 | CPU | [e8_round_share.csv](results/a3/holdout/e8_round_share.csv), [hình](results/a3/holdout/e8_threshold_curves.png) |
| E9 | Lợi thế Asym theo độ lệch nhóm, INT8 | TV3 | CPU | [e9_skew.csv](results/a3/holdout/e9_skew.csv) |
| E14 | Hai phân vị mới sát P100 | TV2 | CPU | [e14_extra_points.csv](results/a3/holdout/e14_extra_points.csv) |
| E6 | Hạng tương tác với đầu vào có hướng ưu tiên | TV2 | CPU | [e6_cross_term.csv](results/a3/holdout/e6_cross_term.csv) |
| E7 | Cận giải lượng tử FP32 trên ca kiểm mới | TV1 | CPU | [e7_dequant_bound.csv](results/a3/holdout/e7_dequant_bound.csv) |
| E10 | Độ phủ bootstrap theo cụm | TV3 | CPU | [e10_cluster_coverage.csv](results/a3/holdout/e10_cluster_coverage.csv) |
| E11 | Bộ đệm ấm và lạnh | TV3, TV1 | CPU, bấm giờ, phát lại | [e11_cache.csv](results/tv3/report_run/e11_cache.csv), [e11_cache_raw.csv](results/tv3/report_run/e11_cache_raw.csv) |
| E12 | Tỷ phần giải lượng tử theo số token | TV4, TV3 | CPU, bấm giờ, phát lại | [e12_decode_share.csv](results/tv3/report_run/e12_decode_share.csv) |
| E5 | k theo ngưỡng, Group128 INT4 | TV4 | GPU (Modal) | snapshot `data/saved_runs/holdout_gpu/holdout-20261214/full/` |
| E13 | L2 logits trên 8 vị trí cuối so với mọi vị trí | TV1, TV3 | GPU (Modal) | snapshot `data/saved_runs/holdout_gpu/holdout-20261214/full/` |

E11 và E12 là phép bấm giờ mất khoảng 2 phút, nên nằm trong `scripts/save_timing_run.py`; `run_all.py` phát lại lượt đã lưu. Mỗi phép lặp 3 vòng và chỉ nhận đúng/sai khi cả 3 vòng cùng kết luận. Luật này được thêm sau khi thấy hai lần chạy bất đồng, không ghi trong tệp dự đoán. Cả hai đổi phán quyết giữa bảy lượt đã lưu nên coi là không kết luận được ([timing_verdicts_all_runs.csv](results/tv3/report_run/timing_verdicts_all_runs.csv)).

## 7. Hạn chế đã biết

- Độ lệch chuẩn giữa các lưới mới đo ở INT4 (0,004–0,009 ΔNLL). Ở INT8 mỗi cấu hình chỉ có một lưới, nên không xếp hạng ba phương án theo nhóm ở INT8.
- Hai mô hình đều cỡ 1.7B, chưa fine-tune; văn bản chỉ tiếng Anh.
- Khai triển bậc hai xếp hạng đúng sáu biến thể nhưng báo cao hơn thực tế 1,10–1,37 lần, vì sai số INT4 quá lớn cho một khai triển quanh weight gốc.
- Mỗi khối giữ hàng chứa max của tensor nên hơi thiên về đuôi.
- Tốc độ INT4 mới đo với một phép nhân có sẵn của PyTorch, trên A100, batch 1. Phép nhân khác hoặc GPU khác có thể cho tỉ lệ khác.

## 8. Báo cáo, dữ liệu và nộp bài

- [Báo cáo PDF](report/Nhom01_BaoCao.pdf), [nguồn LaTeX](report/bao_cao.tex), [dự đoán tuần 8](report/du_doan.md), [nguồn từng số trong báo cáo](report/nguon_so.csv), [phân công](report/phan_cong.md), [phần do công cụ AI viết](report/su_dung_ai.md).
- Tệp trong `data/saved_runs/` giữ nguyên byte để kiểm SHA-256 (`.gitattributes` tắt chuyển dòng). [Nguồn và giấy phép dữ liệu](data/SOURCE_AND_LICENSE.md).
- Đóng gói: `python scripts/package_submission.py` kiểm lại mọi manifest SHA-256, chạy `pytest -q`, rồi tạo `01_A3.zip` cạnh thư mục repo với gốc `doan-A3-01/`. Tệp nén bỏ `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/assets/`, `data/runs/`, mọi `*.log` và tệp nháp ở gốc; nếu thiếu tệp của E4–E17 (`data/blocks_holdout/`, `src/experiments/holdout.py`, `src/gpu/gpu_holdout.py`, kiểm thử) hoặc vượt 100 MB thì dừng.
- Render lại báo cáo (tách khỏi phần tái lập CPU, cần XeLaTeX của TeX Live hoặc MiKTeX): `python scripts/render_report.py` sinh thân bảng và dữ liệu hình từ `results/` vào [report/latex/](report/latex/dinh_dang.tex), vẽ sáu hình (PDF cho báo cáo, PNG cho README này nếu máy có `pdftocairo`), rồi biên dịch `report/Nhom01_BaoCao.pdf`. Thêm `--data-only` để chỉ sinh bảng và dữ liệu, `--keep-figures` để dùng lại hình cũ.

### Chạy lại ma trận GPU trên Modal

```powershell
.\.venv\Scripts\python.exe -m pip install modal
.\.venv\Scripts\python.exe -m modal setup
# Tải mô hình và văn bản đúng phiên bản (chỉ CPU, một lần)
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::prepare'
# Mọi thí nghiệm GPU chạy bằng một lệnh; thử bằng --stage pilot trước, thêm --fetch để chỉ tải lại lượt đã xong
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::study' --name matrix --run-id ten-luot --stage pilot
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::study' --name matrix --run-id ten-luot --stage full
.\.venv\Scripts\python.exe scripts/run_all.py --config config.yaml
```

| `--name` | Câu hỏi |
| --- | --- |
| `matrix` | PPL của FP32, FP16, BF16 và bốn phương án ở INT4, INT8 |
| `decompose` | Riêng cắt, riêng làm tròn làm hại bao nhiêu (danh sách ở `decompose_run` của `config.yaml`) |
| `holdout` | E5 và E13 |
| `mechanism`, `mechanism_local`, `mechanism_layers` | Vì sao P99,9 tệ hơn P100; theo từng lớp `down_proj`; sai số đầu ra của 196 ma trận |
| `output_split` | Vì sao SINQ128 có sai số đầu ra thấp hơn: độ lớn, chỗ đặt hay tương quan |
| `grids` | Thứ hạng có đổi khi lưới lượng tử đổi một chút không |
| `thresholds` | Chọn ngưỡng trên tập validation rồi xác nhận trên tập test |
| `generalize` | Thứ hạng trên SmolLM2-1.7B và trên văn bản C4 |
| `int4_kernel` | INT4 chạy thật trên GPU: có giữ PPL, có nhanh hơn, có gọn hơn không |
| `sensitivity` | Sai số nằm theo hướng nào thì NLL nhạy: gradient và ma trận Fisher |

Các khối liền kề trong `data/blocks/` được trích một lần từ checkpoint đã ghim ([nguồn và cách trích](data/blocks/README.md)). Mô hình và văn bản gốc không nộp kèm: `python scripts/download_assets.py` tải Qwen3-1.7B-Base và WikiText-2 (khoảng 3,4 GB) rồi so số byte và SHA-256 với [data/tai_ve.json](data/tai_ve.json). Thêm `--extra` để tải cả SmolLM2-1.7B và C4 (tổng khoảng 6,9 GB), `--verify-only` để chỉ kiểm tệp đã có. Phần tải cần `huggingface_hub` trong `requirements-gpu.txt`; `run_all.py` không cần các tệp này. Trích lại: `python scripts/extract_blocks.py --checkpoint data/assets/model/model.safetensors`. Tập khối giữ lại cho E4–E17 trích từ cùng checkpoint: `python scripts/extract_blocks.py --set blocks_holdout` ([cách chọn hàng](data/blocks_holdout/README.md)). Mảnh đủ hàng: `--set tiles` và `--set tiles_holdout` ([cách chọn cột](data/tiles/README.md)).

Ma trận dùng cùng checkpoint, tài liệu và cửa sổ cho FP32, FP16, BF16 và bốn phương án ở INT4/INT8; mỗi lượt ghi GPU, phiên bản gói, kích thước tệp và thời gian khôi phục.
