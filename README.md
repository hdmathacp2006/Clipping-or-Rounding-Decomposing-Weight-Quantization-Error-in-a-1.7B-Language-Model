# A3 · Clipping or Rounding? Decomposing Weight Quantization Error in a 1.7B Language Model

**Tên tiếng Việt:** Cắt biên hay làm tròn: nguồn sai số nào lớn hơn

**Mã đề tài:** A3 (⋆⋆⋆) · **Nhóm:** 01 · Phương pháp số cho Khoa học Dữ liệu

Đồ án tách sai số cắt biên và sai số làm tròn khi lượng tử trọng số Qwen3-1.7B-Base, quét ngưỡng cắt để tìm cực tiểu, rồi đo hậu quả trên perplexity WikiText-2. Mô hình và dữ liệu cố định; biến độc lập là lưới lượng tử và luật chọn ngưỡng.

![Trên một trục số có các vạch của lưới: weight w1 nằm giữa hai vạch bị kéo về vạch gần nhất (rounding error), weight w2 nằm ngoài threshold c bị kéo về c (clipping error)](report/latex/hinh/co_che.png)

*Hai nguồn sai số trên lưới INT4. Kết quả đo ở [mục 6](#6-kết-quả-chính), bản đầy đủ trong [báo cáo PDF](report/Nhom01_BaoCao.pdf).*

## 1. Thành viên và phương án phụ trách

| Khóa trong `config.yaml` | Thành viên | Phương án | Mã |
| --- | --- | --- | --- |
| `ThanhVien1` | Phi Hùng | MinMax toàn tensor; lưu trữ FP16/BF16 | [src/tv1_minmax.py](src/tv1_minmax.py) |
| `ThanhVien2` | Quang Nhật | Group128Asym (zero-point nguyên) | [src/tv2_group128_asym.py](src/tv2_group128_asym.py) |
| `ThanhVien3` | Phước Hùng | SINQ128 (cân bằng hàng và cột rồi lượng tử như Asym) | [src/tv3_sinq.py](src/tv3_sinq.py) |
| `ThanhVien4` | Phúc Tài | Group128 đối xứng; codec INT4/INT8 | [src/tv4_group128.py](src/tv4_group128.py) |

Chi tiết phân công và mục báo cáo: [report/phan_cong.md](report/phan_cong.md).

### Sơ đồ mã trong `src/`

`scripts/run_all.py` chỉ gọi các thí nghiệm theo thứ tự. Mã chia bốn tầng: 1 nền, 2 lượng tử, 3 thí nghiệm, 4 chấm và báo cáo. Một tệp chỉ được gọi tệp cùng tầng hoặc tầng dưới; [tests/test_structure.py](tests/test_structure.py) đọc bảng này và báo lỗi khi mã làm trái hoặc bảng thiếu tệp. Thêm phương án mới: viết một tệp ở tầng 2 theo `strategy.py`, đăng ký trong `strategies.py`, khai người phụ trách trong `config.yaml`, rồi bổ sung tên vào các bảng so sánh.

| Tầng | Tệp | Việc |
| --- | --- | --- |
| 1 | [config.py](src/config.py) | Nạp và kiểm `config.yaml`, một hạt giống cho mọi nguồn ngẫu nhiên |
| 1 | [history.py](src/history.py) | Đọc phán quyết đã đóng băng của phương án đã bỏ |
| 1 | [io.py](src/io.py) | Đọc ghi CSV/JSON, kiểm SHA-256 |
| 1 | [ops.py](src/ops.py) | Phép toán mảng, hai bản NumPy và PyTorch |
| 1 | [scoring.py](src/scoring.py) | Luật chung khi chấm: hòa, bên thắng, hạng, đúng/sai |
| 1 | [synthetic.py](src/synthetic.py) | Sinh dữ liệu tổng hợp |
| 1 | [uncertainty.py](src/uncertainty.py) | Bootstrap ghép cặp theo tài liệu, độ phủ của CI |
| 2 | [quantize.py](src/quantize.py) | Lượng tử, tách MSE cắt và MSE tròn |
| 2 | [strategy.py](src/strategy.py) | Giao diện chung của bốn phương án |
| 2 | [tv1_minmax.py](src/tv1_minmax.py) | Phương án TV1: MinMax |
| 2 | [tv2_group128_asym.py](src/tv2_group128_asym.py) | Phương án TV2: Group128Asym |
| 2 | [tv3_sinq.py](src/tv3_sinq.py) | Phương án TV3: SINQ128, thuật toán 1 của bài SINQ |
| 2 | [tv4_group128.py](src/tv4_group128.py) | Phương án TV4: Group128 đối xứng |
| 2 | [strategies.py](src/strategies.py) | Danh sách bốn phương án |
| 3 | [sweep.py](src/sweep.py) | Quét ngưỡng trên mẫu `k_proj` (fixture) |
| 3 | [blocks.py](src/blocks.py) | Quét ngưỡng trên 21 khối của checkpoint |
| 3 | [sinq_studies.py](src/sinq_studies.py) | Kết quả chính: đường cong ngưỡng của bốn phương án trên 21 mảnh đủ hàng; thí nghiệm nghịch và dự đoán S1–S6 của SINQ128 |
| 3 | [block_studies.py](src/block_studies.py) | Cận sai số, độ lệch tâm, điểm đổi, tương quan với tín hiệu trên 21 khối |
| 3 | [controlled_studies.py](src/controlled_studies.py) | Thí nghiệm nghịch: ngoại lai dày, dịch tâm, lưu trữ FP16/BF16 |
| 3 | [complexity.py](src/complexity.py) | Đo thời gian, bộ nhớ, độ dốc log–log |
| 3 | [holdout.py](src/holdout.py) | E4–E17 trên khối giữ lại (phần CPU) |
| 3 | [checkpoint.py](src/checkpoint.py) | GPU: tải và mã hóa trọng số |
| 3 | [evaluator.py](src/evaluator.py) | GPU: perplexity theo cửa sổ trượt |
| 3 | [matrix.py](src/matrix.py) | GPU: ma trận phương án × số bit |
| 3 | [decompose.py](src/decompose.py) | GPU: chỉ cắt hoặc chỉ làm tròn |
| 3 | [gpu_holdout.py](src/gpu_holdout.py) | GPU: E5 và E13 |
| 3 | [threshold_mechanism.py](src/threshold_mechanism.py) | GPU: vì sao P99,9 tệ hơn P100 |
| 4 | [week8_predictions.py](src/week8_predictions.py) | Chấm bảy dự đoán tuần 8 |
| 4 | [early_predictions.py](src/early_predictions.py) | Chấm E1–E3 |
| 4 | [mechanism_analysis.py](src/mechanism_analysis.py) | Chấm P1–P7, Q1–Q4; bảng quyết định trên 196 tensor |
| 4 | [sinq_model.py](src/sinq_model.py) | Chấm S2–S4: SINQ128 trên mô hình và trên 196 ma trận |
| 4 | [model_comparisons.py](src/model_comparisons.py) | CI ghép cặp giữa hai lượt GPU |
| 4 | [reporting.py](src/reporting.py) | Nhãn và khuôn dòng của `ket_qua.csv`, phát lại snapshot, hình chi phí |
| 4 | [result_rows.py](src/result_rows.py) | Dựng các dòng của `ket_qua.csv` |
| 4 | [report_tables.py](src/report_tables.py) | Dựng bảng số [bang_bao_cao.md](results/bang_bao_cao.md) |
| 4 | [report_latex.py](src/report_latex.py) | Dựng thân bảng và dữ liệu hình cho báo cáo LaTeX |
| 4 | [traceability.py](src/traceability.py) | Dò từng số trong báo cáo về `results/` |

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

Lệnh thứ nhất sinh lại toàn bộ `results/` từ đầu: quét ngưỡng trên fixture, thí nghiệm nghịch, chấm các tệp dự đoán (mục 6.1), benchmark độ phức tạp và giải lượng tử, phát lại các snapshot GPU đã kiểm SHA-256, [bảng bảy cột](results/ket_qua.csv) và [bảng số cho báo cáo](results/bang_bao_cao.md). Không truy cập mạng; mọi đường dẫn tính từ thư mục gốc. Mọi tham số và hạt giống nằm trong [config.yaml](config.yaml). Đổi một dòng `seed` ở đầu tệp là đổi mọi nguồn ngẫu nhiên của phần CPU (các khóa `*_seed` khác được dời theo khi nạp, xem `apply_master_seed` trong [src/config.py](src/config.py)); chỉ bốn hoán vị `shuffle_seeds` cố định vì thuộc về lượt GPU đã lưu. Đã chạy thử với `seed` 20261224 và 7: mọi phán quyết trên các tệp dự đoán (trừ hai phép bấm giờ E11, E12) và mọi bên thắng trong bảng quyết định giữ nguyên. Các kiểm thử đối chiếu số trong báo cáo tự bỏ qua khi `seed` khác `report_seed`, vì báo cáo ghi số của bản nộp.

Sổ tay [Nhom01_DoAn.ipynb](Nhom01_DoAn.ipynb) chạy cùng quy trình rồi trình bày kết quả; hàm tính toán vẫn nằm trong `src/`. Cài `pip install -r requirements-notebook.txt`, rồi mở bằng `jupyter lab` và chọn *Run All*, hoặc chạy `python -m nbconvert --to notebook --execute Nhom01_DoAn.ipynb`. Đã đo trên môi trường cài sạch (Python 3.12): 3,3 phút. Bản báo cáo nộp: [report/Nhom01_BaoCao.pdf](report/Nhom01_BaoCao.pdf).

### Chạy trên Kaggle

[Nhom01_DoAn_Kaggle.ipynb](Nhom01_DoAn_Kaggle.ipynb) chạy từ đầu đến cuối trên Kaggle: tự tải mã từ nhánh `main` của kho này, tải checkpoint và WikiText-2, đo ma trận perplexity trên một GPU T4, rồi chạy `run_all.py` và trình bày kết quả. Tải tệp lên bằng *Create → Notebook → File → Import Notebook*, chọn *Accelerator: GPU T4 x2* và *Internet: On*, rồi *Save & Run All*. Biến `GPU_STAGE` ở ô đầu chọn `full`, `pilot` (thử nhanh) hoặc `off` (chỉ phát lại lượt đã lưu). Các lượt GPU phụ (E2, quy tắc k, E5, E13) vẫn được phát lại từ `data/saved_runs/`.

## 4. Thời gian chạy đã đo

| Lệnh | Thời gian | Máy |
| --- | --- | --- |
| `run_all.py` (có SINQ128 và mảnh đủ hàng, 24/12/2026) | 239–250 s (khoảng 4 phút) khi cắm sạc; 519 s khi chạy bằng pin | Windows 11, Intel Core Ultra 7 155H, Python 3.12 |
| `run_all.py` (trước khi có SINQ128, 24/12/2026) | 216 s (khoảng 3,6 phút) | Windows 11, Intel Core Ultra 7 155H, còn khoảng 2,9 GB RAM trống, Python 3.12 |
| `run_all.py` (có E4–E17 và phát lại GPU E5/E13) | 382 s (khoảng 6,4 phút), gồm E11/E12 lặp 3 vòng | Windows 11, Intel Core Ultra 5 125H, 16 GB, Python 3.12.10, trong khi các phiên khác cùng chạy trên máy |
| `run_all.py` (trước khi thêm E4–E17) | khoảng 3 phút (182 s) | Windows 11, Intel Core Ultra 5 125H, 16 GB, còn ≥ 3 GB RAM trống, Python 3.12.10 |
| `run_all.py` | 491 s (khoảng 8 phút), benchmark độ phức tạp 367 s | cùng máy, còn 2,5 GB RAM trống |
| `run_all.py` | 1.284 s (khoảng 21 phút) | cùng máy khi chỉ còn khoảng 0,7 GB RAM trống (bị swap) |
| `run_all.py` | khoảng 70 s | Linux, Python 3.13, máy rảnh (lượt chấm thử trước khi sửa) |
| `pytest -q` | khoảng 1 phút | cùng máy |

`run_all.py` in thời gian tích lũy sau mỗi pha. Trần 15 phút chỉ giữ được khi máy còn RAM trống: đóng ứng dụng khác trước khi chạy. Benchmark chiếm phần lớn thời gian: mỗi cỡ chạy trong một tiến trình riêng, cỡ lớn nhất dùng khoảng 1 GiB RAM. Nếu cần rút ngắn, giảm `analysis.complexity_repeats` hoặc bỏ cỡ lớn trong `analysis.complexity_sizes`, và ghi lại thay đổi khi so sánh kết quả.

Khi so hai lần chạy, bỏ qua cột `thoi_gian_s` và `bo_nho_byte` của `ket_qua.csv`. Các tệp benchmark (`results/tv3/complexity_*.csv`, `beyond_l3_slopes.csv`, `dequant_*.csv`), các tệp bấm giờ của E11/E12 (`results/tv3/e11_cache*.csv`, `e12_decode_share.csv`, `timing_verdicts.csv`), `matmul_cost.csv` và các hình vẽ từ chúng đo thời gian/bộ nhớ nên thay đổi giữa các lần chạy; mọi tệp còn lại là tất định.

Vì vậy mọi số bấm giờ trong báo cáo lấy từ một lượt đo cố định, [data/saved_runs/timing/timing-20261224-sinq/](data/saved_runs/timing/timing-20261224-sinq/manifest.json) (`analysis.timing_snapshot`). `run_all.py` kiểm SHA-256 rồi phát lại lượt này vào [results/tv3/report_run/](results/tv3/report_run/matmul_cost.csv) và `results/tv3/large/`; số đo của chính lần chạy hiện tại nằm ngay trong `results/tv3/`. Nếu hệ điều hành không báo cỡ L2/L3, `cache_levels.csv` để trống hai cột `cache_bytes` và `crossing_n`, các phép đo khác vẫn chạy.

### Phần chạy riêng, không nằm trong `run_all.py`

| Tập lệnh | Làm gì | Kết quả đã lưu, nộp kèm | Thời gian |
| --- | --- | --- | --- |
| `python scripts/bench_large.py --config config.yaml` | Benchmark độ phức tạp như trong `run_all.py`, thêm hai cỡ 8.388.608 và 16.777.216 trọng số (`analysis.complexity_sizes_large`) | [results/tv3/large/](results/tv3/large/complexity_slopes.csv): `complexity_loglog.csv`, `complexity_slopes.csv`, `complexity_summary.csv`, `cache_levels.csv`, `memory_constant.csv` | Lượt đã lưu không ghi thời gian tổng. 440 lần đo trong `complexity_loglog.csv` (4 phương án × 2 pha × 11 cỡ × 5 lần) cộng lại 89,8 s; thời gian thực dài hơn vì còn khởi động tiến trình cho mỗi cỡ, sinh dữ liệu, lượt làm nóng và bootstrap độ dốc |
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
- **MSE trọng số chọn sai ngưỡng:** từ P100 xuống P99,5, MSE giảm nhưng ΔNLL tăng; P100 tốt nhất trong 6 ngưỡng đo trên mô hình ([mechanism_variants.csv](results/a3/mechanism_variants.csv)). Quy tắc k (chọn P99,9) vì vậy sai: ΔNLL +0,0554 [0,0506; 0,0599], PPL 15,32 so với 14,50.
- **Bảng quyết định có điểm đổi đo được:** ở INT8, zero-point của Asym đáng thêm bit khi độ lệch tâm của nhóm d ≥ 0,04. Công thức bước dự báo 0,040; ép d trên nhóm thật thì lựa chọn đổi giữa 0,04 và 0,05 ([switch_summary.csv](results/a3/switch_summary.csv)). Trên 196 tensor đầy đủ Asym có MSE thấp nhất ở mọi tensor ([tensor_decision.csv](results/a3/tensor_decision.csv)).
- **Cấp mô hình:** SINQ128 cho PPL thấp nhất ở INT4: 12,82, so với 14,15 của Group128Asym, 14,50 của Group128 và 11,58 của FP32. ΔNLL/token SINQ128 − Asym = −0,0990 [−0,1057; −0,0921], 62 tài liệu ghép cặp. Ở INT8 hai phương án chỉ chênh −0,0008 ([paired_ci.csv](results/matrix/a3-sinq-20261224/full/paired_ci.csv)).
- **Vì sao, dù MSE trọng số gần bằng nhau:** sai số đầu ra với đầu vào thật của SINQ128 INT4 thấp hơn Asym ở 192/196 ma trận, trung vị −24%, trong khi MSE trọng số chỉ giảm 1% ([sinq_output_summary.csv](results/a3/sinq_output_summary.csv)).

**MSE nhỏ nhất không cho mô hình tốt nhất.** Group128 INT4: MSE của trọng số thấp nhất ở P99,5, nhưng ΔNLL thấp nhất ở P100, tức không cắt ([mechanism_variants.csv](results/a3/mechanism_variants.csv)).

![Hai đồ thị theo sáu threshold: MSE thấp nhất ở P99,5, ΔNLL trên mỗi token thấp nhất ở P100](report/latex/hinh/mo_hinh_theo_nguong.png)

**SINQ128 thắng nhờ chỗ đặt sai số.** Mỗi chấm là một trong 196 ma trận, SINQ128 chia cho Group128Asym ở INT4. MSE trọng số gần như bằng nhau, nhưng sai số đầu ra thấp hơn ở 192 ma trận ([sinq_output.csv](results/a3/sinq_output.csv)).

<img src="report/latex/hinh/dau_ra.png" width="460" alt="Đồ thị phân tán: tỉ số MSE của trọng số quanh 1, tỉ số sai số đầu ra phần lớn dưới 1">

**Thí nghiệm nghịch.** Đổi từng đặc tính của dữ liệu cho tới khi bên thắng đổi, rồi so với công thức dự báo ([sinq_reversal.csv](results/a3/sinq_reversal.csv), [switch_summary.csv](results/a3/switch_summary.csv)).

![Ba đồ thị: SINQ128 thắng khi độ lệch chuẩn các cột chênh nhau, thua khi đỉnh nằm ở cột có σ nhỏ; zero-point hết đáng dùng khi độ lệch tâm d nhỏ hơn khoảng 0,04](report/latex/hinh/nghich.png)

**Chi phí.** SINQ128 quantize chậm hơn Group128Asym 6–10 lần; cả bốn phương án có thời gian tăng gần tuyến tính theo số trọng số ([complexity_summary.csv](results/tv3/large/complexity_summary.csv)).

![Hai đồ thị log–log theo số trọng số N: tổng thời gian và thời gian mỗi trọng số của bốn phương án](report/latex/hinh/thoi_gian.png)

Chi tiết trong [báo cáo](report/Nhom01_BaoCao.pdf).

### 6.1 Các tệp dự đoán

Ngày 24/12/2026 nhóm thay ACIQ-Laplace bằng SINQ128. Những dự đoán cần ACIQ (E4, E15, E16, E17, một dự đoán tuần 8, hai hàng E2) không chạy lại được; phán quyết của chúng, gồm cả các dự đoán sai, đọc từ [data/lich_su](data/lich_su/README.md) và vẫn nằm trong các bảng dưới.

| Tệp | Nội dung | Có commit trước lượt đo? | Chấm ở |
| --- | --- | --- | --- |
| [du_doan.md](report/du_doan.md) | 7 dự đoán nộp tuần 8. Nội dung trùng bản commit `e2e68de` (07/12/2026); ngày 21/12 phần E1–E3 từng được nối vào tệp này, ngày 24/12 đã tách ra tệp dưới | Ba dự đoán λ: có, trước số liệu 1.7B (05/12), khi đã biết kết quả trên fixture cũ. Bốn dự đoán TV1–TV4: không chứng thực được, commit cùng đợt với kết quả (07/12, 00:55) | [week8_verdicts.csv](results/a3/week8_verdicts.csv): đúng 6/7 |
| [du_doan_bo_sung.md](report/du_doan_bo_sung.md) | E1–E3, AI viết | Có | [e1_e3_verdicts.csv](results/a3/e1_e3_verdicts.csv): đúng 19/22 |
| [du_doan_E4_E17.md](report/du_doan_E4_E17.md) | E4–E17 trên khối giữ lại | Không | [holdout_verdicts.csv](results/a3/holdout/holdout_verdicts.csv), [timing_verdicts.csv](results/tv3/report_run/timing_verdicts.csv): đúng 6, sai 6, E11 và E12 không kết luận |
| [du_doan_sinq.md](report/du_doan_sinq.md) | S1–S6 về SINQ128, AI viết | Có, commit `8d3d0a4` trước mọi phép đo SINQ128 | [sinq_verdicts.csv](results/a3/sinq_verdicts.csv): S1–S5 đúng, S6 sai |
| [giao_thuc_P999.md](report/giao_thuc_P999.md) | P1–P7 và Q1–Q4 về P99,9, AI viết | Có, trước lượt đầy đủ; lượt chạy thử chạy trước commit vài phút (ghi trong tệp) | [mechanism_verdicts.csv](results/a3/mechanism_verdicts.csv): đúng 7/11 |

E4–E17 đo trên [data/blocks_holdout/](data/blocks_holdout/README.md): 21 khối từ lớp 3, 15, 24, lấy 32 hàng giữa tensor. Mã: [src/holdout.py](src/holdout.py) (CPU) và [src/gpu_holdout.py](src/gpu_holdout.py) (GPU).

| Dự đoán | Nội dung | Phụ trách | Chạy ở đâu | Kết quả |
| --- | --- | --- | --- | --- |
| E4 | Bảng quyết định trên khối chưa dùng | TV4, TV2 | Đã đóng băng | [phan_quyet_cu.csv](data/lich_su/phan_quyet_cu.csv) |
| E8 | Nguồn sai số tại cực tiểu, Group128 INT4 | TV1 | CPU | [e8_round_share.csv](results/a3/holdout/e8_round_share.csv), [hình](results/a3/holdout/e8_threshold_curves.png) |
| E9 | Lợi thế Asym theo độ lệch nhóm, INT8 | TV3 | CPU | [e9_skew.csv](results/a3/holdout/e9_skew.csv) |
| E14 | Hai phân vị mới sát P100 | TV2 | CPU | [e14_extra_points.csv](results/a3/holdout/e14_extra_points.csv) |
| E15, E16 | MinMax so với ACIQ theo số bit và theo độ nặng đuôi | TV1; TV2 | Đã đóng băng | [phan_quyet_cu.csv](data/lich_su/phan_quyet_cu.csv) |
| E17 | Thí nghiệm nghịch: ACIQ thua MinMax khi ngoại lai dày | TV2, TV1 | Đã đóng băng | [phan_quyet_cu.csv](data/lich_su/phan_quyet_cu.csv) |
| E6 | Hạng tương tác với đầu vào có hướng ưu tiên | TV2 | CPU | [e6_cross_term.csv](results/a3/holdout/e6_cross_term.csv) |
| E7 | Cận giải lượng tử FP32 trên ca kiểm mới | TV1 | CPU | [e7_dequant_bound.csv](results/a3/holdout/e7_dequant_bound.csv) |
| E10 | Độ phủ bootstrap theo cụm | TV3 | CPU | [e10_cluster_coverage.csv](results/a3/holdout/e10_cluster_coverage.csv) |
| E11 | Bộ đệm ấm và lạnh | TV3, TV1 | CPU, bấm giờ | [e11_cache.csv](results/tv3/e11_cache.csv), [e11_cache_raw.csv](results/tv3/e11_cache_raw.csv) |
| E12 | Tỷ phần giải lượng tử theo số token | TV4, TV3 | CPU, bấm giờ | [e12_decode_share.csv](results/tv3/e12_decode_share.csv) |
| E5 | k theo ngưỡng, Group128 INT4 | TV4 | GPU (Modal) | snapshot `data/saved_runs/holdout_gpu/holdout-20261214/full/` |
| E13 | L2 logits trên 8 vị trí cuối so với mọi vị trí | TV1, TV3 | GPU (Modal) | snapshot `data/saved_runs/holdout_gpu/holdout-20261214/full/` |

E11 và E12 là phép bấm giờ, lặp 3 vòng và chỉ nhận đúng/sai khi cả 3 vòng cùng kết luận. Luật này được thêm sau khi thấy hai lần chạy bất đồng, không ghi trong tệp dự đoán. Cả hai đổi phán quyết giữa bảy lượt đã lưu nên coi là không kết luận được ([timing_verdicts_all_runs.csv](results/tv3/report_run/timing_verdicts_all_runs.csv)).

## 7. Hạn chế đã biết

- Mỗi cấu hình chỉ đo trên một lưới. Đổi bước ±2% đã làm ΔNLL lệch 0,003–0,020, CI bootstrap tài liệu không gồm phần dao động này.
- Một checkpoint, một miền văn bản.
- Mỗi khối giữ hàng chứa max của tensor nên hơi thiên về đuôi.
- Forward chạy FP32 sau khi khôi phục nên không đo tốc độ kernel INT4; chi phí suy luận theo định dạng đo bằng phép nhân ma trận trên CPU.

## 8. Báo cáo, dữ liệu và nộp bài

- [Báo cáo PDF](report/Nhom01_BaoCao.pdf), [nguồn LaTeX](report/bao_cao.tex), [dự đoán tuần 8](report/du_doan.md), [nguồn từng số trong báo cáo](report/nguon_so.csv), [phân công](report/phan_cong.md).
- Tệp trong `data/saved_runs/` giữ nguyên byte để kiểm SHA-256 (`.gitattributes` tắt chuyển dòng). [Nguồn và giấy phép dữ liệu](data/SOURCE_AND_LICENSE.md).
- Đóng gói: `python scripts/package_submission.py` kiểm lại mọi manifest SHA-256, chạy `pytest -q`, rồi tạo `01_A3.zip` cạnh thư mục repo với gốc `doan-A3-01/`. Tệp nén bỏ `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/assets/`, `data/runs/`, mọi `*.log` và tệp nháp ở gốc; nếu thiếu tệp của E4–E17 (`data/blocks_holdout/`, `src/holdout.py`, `src/gpu_holdout.py`, kiểm thử) hoặc vượt 100 MB thì dừng.
- Render lại báo cáo (tách khỏi phần tái lập CPU, cần XeLaTeX của TeX Live hoặc MiKTeX): `python scripts/render_report.py` sinh thân bảng và dữ liệu hình từ `results/` vào [report/latex/](report/latex/dinh_dang.tex), vẽ sáu hình (PDF cho báo cáo, PNG cho README này nếu máy có `pdftocairo`), rồi biên dịch `report/Nhom01_BaoCao.pdf`. Thêm `--data-only` để chỉ sinh bảng và dữ liệu, `--keep-figures` để dùng lại hình cũ.

### Chạy lại ma trận GPU trên Modal

```powershell
.\.venv\Scripts\python.exe -m pip install modal
.\.venv\Scripts\python.exe -m modal setup
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::main' --run-id a3-assets --stage prepare
$RunId = 'a3-sinq-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::matrix' --run-id $RunId --stage pilot
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::matrix' --run-id $RunId --stage full
# Biến thể chỉ cắt / chỉ làm tròn: danh sách ở mục decompose_run của config.yaml; thêm --fetch để chỉ tải lại lượt đã xong
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::decompose' --run-id e2-sinq --stage full
# E5 và E13 trên tập khối giữ lại; snapshot ghi vào data/saved_runs/holdout_gpu/<run-id>/<stage>/; thêm --fetch để chỉ tải lại lượt đã xong
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::holdout' --run-id holdout-20261214 --stage pilot
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::holdout' --run-id holdout-20261214 --stage full
# Sai số đầu ra của cả 196 ma trận, có SINQ128 (S2), khoảng 5 phút
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::mechanism' --run-id layers-sinq --stage full --study layers
# Vì sao P99,9 tệ hơn P100: lượt chính (5 máy, khoảng 21 phút) và lượt từng lớp down_proj (4 máy)
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::mechanism' --run-id p999-20261224 --stage full
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::mechanism' --run-id p999-local-20261224 --stage full --study local
.\.venv\Scripts\python.exe scripts/run_all.py --config config.yaml
```

Các khối liền kề trong `data/blocks/` được trích một lần từ checkpoint đã ghim ([nguồn và cách trích](data/blocks/README.md)). Tải và kiểm SHA-256 tài sản (khoảng 3,4 GB): `python scripts/download_assets.py`; chỉ kiểm tệp đã có: `python scripts/download_assets.py --verify-only`. Trích lại: `python scripts/extract_blocks.py --checkpoint data/assets/model/model.safetensors`. Tập khối giữ lại cho E4–E17 trích từ cùng checkpoint: `python scripts/extract_blocks.py --set blocks_holdout` ([cách chọn hàng](data/blocks_holdout/README.md)). Mảnh đủ hàng: `--set tiles` và `--set tiles_holdout` ([cách chọn cột](data/tiles/README.md)).

Ma trận dùng cùng checkpoint, tài liệu và cửa sổ cho FP32, FP16, BF16 và bốn phương án ở INT4/INT8; mỗi lượt ghi GPU, phiên bản gói, kích thước tệp và thời gian khôi phục.
