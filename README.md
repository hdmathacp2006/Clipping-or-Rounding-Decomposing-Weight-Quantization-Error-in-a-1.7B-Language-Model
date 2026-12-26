# A3 · Clipping or Rounding? Decomposing Weight Quantization Error in a 1.7B Language Model

**Tên tiếng Việt:** Cắt biên hay làm tròn: nguồn sai số nào lớn hơn

**Mã đề tài:** A3 (⋆⋆⋆) · **Nhóm:** 01 · Phương pháp số cho Khoa học Dữ liệu

Đồ án tách sai số cắt biên và sai số làm tròn khi lượng tử trọng số Qwen3-1.7B-Base, quét ngưỡng cắt để tìm cực tiểu, rồi đo hậu quả trên perplexity WikiText-2. Mô hình và dữ liệu cố định; biến độc lập là lưới lượng tử và luật chọn ngưỡng.

![Cùng một group weight trên hai lưới INT4. Hình (a): threshold ở weight lớn nhất, lưới thưa, không weight nào bị clip. Hình (b): threshold thấp đi một nửa, lưới dày gấp đôi nhưng weight w2 bị kéo về c (clipping error)](report/latex/hinh/co_che.png)

*Hai nguồn sai số trên lưới INT4.*

**Xem nhanh:** [Báo cáo PDF](report/Nhom01_BaoCao.pdf) · [Kết quả chính](#6-kết-quả-chính) · [Bảng `ket_qua.csv`](results/ket_qua.csv) · [Sổ tay chạy lại](Nhom01_DoAn.ipynb) · [Phân công](report/phan_cong.md)

**Chạy lại trong khoảng 3–7 phút, không cần GPU, không cần mạng:**

```
pip install -r requirements.txt
python scripts/run_all.py --config config.yaml
```

**Mục lục:** [1. Thành viên](#1-thành-viên-và-phương-án-phụ-trách) · [2. Cài](#2-cách-cài) · [3. Chạy](#3-cách-chạy) · [4. Thời gian chạy](#4-thời-gian-chạy-đã-đo) · [5. Thư viện](#5-thư-viện-và-phiên-bản-cho-phần-thuật-toán) · [Sơ đồ mã](#sơ-đồ-mã-trong-src) · [6. Kết quả](#6-kết-quả-chính) · [7. Hạn chế](#7-hạn-chế-đã-biết) · [8. Báo cáo, dữ liệu, GPU](#8-báo-cáo-dữ-liệu-và-nộp-bài)

## 1. Thành viên và phương án phụ trách

| Khóa trong `config.yaml` | Thành viên | Phương án | Mã |
| --- | --- | --- | --- |
| `ThanhVien1` | Nguyễn Phi Hùng | MinMax toàn tensor; lưu trữ FP16/BF16 | [src/quant/tv1_minmax.py](src/quant/tv1_minmax.py) |
| `ThanhVien2` | Tô Quang Nhật | Group128Asym (zero-point nguyên) | [src/quant/tv2_group128_asym.py](src/quant/tv2_group128_asym.py) |
| `ThanhVien3` | Đặng Phước Hùng | SINQ128 (cân bằng hàng và cột rồi lượng tử như Asym) | [src/quant/tv3_sinq.py](src/quant/tv3_sinq.py) |
| `ThanhVien4` | Trần Phúc Tài | Group128 đối xứng; codec INT4/INT8 | [src/quant/tv4_group128.py](src/quant/tv4_group128.py) |

Chi tiết phân công và mục báo cáo: [report/phan_cong.md](report/phan_cong.md).

![Bốn ma trận: MinMax dùng một step size cho cả ma trận, Group128 một step size cho mỗi đoạn 128 weight trên hàng, Group128Asym thêm zero-point, SINQ128 thêm scale cho cột](report/latex/hinh/bon_phuong_an.png)

*Phạm vi dùng chung step size của bốn phương án. Hình vẽ group 4 weight thay cho 128.*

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

Sổ tay [Nhom01_DoAn.ipynb](Nhom01_DoAn.ipynb) chạy cùng quy trình rồi trình bày kết quả; hàm tính toán vẫn nằm trong `src/`. Cài `pip install -r requirements-notebook.txt`, rồi mở bằng `jupyter lab` và chọn *Run All*, hoặc chạy `python -m nbconvert --to notebook --execute Nhom01_DoAn.ipynb`. Đã đo trên môi trường cài sạch (Python 3.12): 3,3 phút ngày 24/12/2026; 5,3–9,4 phút ngày 25/12/2026, tùy RAM còn trống. Bản báo cáo nộp: [report/Nhom01_BaoCao.pdf](report/Nhom01_BaoCao.pdf).

### Chạy với seed hoặc dữ liệu khác

Chỉ sửa `config.yaml`, không sửa mã và không chép đè tệp dữ liệu. Ví dụ dưới đây đổi seed và thay cả 21 mảnh lẫn 21 khối weight (layer 0, 13, 27) bằng bộ giữ lại có sẵn trong kho (layer 3, 15, 24):

```yaml
seed: 7
paths:
  blocks: data/blocks_holdout
  tiles: data/tiles_holdout
blocks:
  layers: [3, 15, 24]
tiles:
  layers: [3, 15, 24]
```

Đây là các dòng cần sửa tại chỗ; những khóa khác trong cùng mục giữ nguyên. Sau đó chạy `run_all.py` và `pytest -q` như trên. Đã thử đúng cách này với dữ liệu mới: 27/27 thí nghiệm xong trong 193 s, `pytest` 279 qua, 37 bỏ qua. Kết luận chính không đổi: ở INT4, làm tròn chiếm 68% MSE của MinMax và 89–94% của ba phương án chia nhóm.

- **Layer bất kỳ:** tải checkpoint bằng `python scripts/download_assets.py`, đổi `blocks.layers` và `tiles.layers`, rồi chạy `python scripts/extract_blocks.py --set blocks` và `--set tiles`. Hai lệnh sau ghi lại `data/blocks`, `data/tiles` cùng mã SHA-256 mới.
- **Sửa thẳng tệp `.npy`** mà không trích lại thì chương trình dừng với lỗi `Block fixture provenance mismatch`: đó là phép kiểm toàn vẹn, không phải lỗi chạy.
- **Phần không đổi theo:** các lượt GPU (perplexity, NLL) là kết quả đã lưu trên toàn mô hình, nên `run_all.py` chỉ phát lại.
- **Báo cáo PDF** ứng với cấu hình gốc. Các kiểm thử so báo cáo với `results/` tự bỏ qua khi cấu hình khác.

### Chạy trên Kaggle

[Nhom01_DoAn_Kaggle.ipynb](Nhom01_DoAn_Kaggle.ipynb) chạy từ đầu đến cuối trên Kaggle: tự tải mã từ nhánh `main` của kho này, tải checkpoint và WikiText-2, đo ma trận perplexity trên hai GPU T4 ([scripts/run_multi_gpu.py](scripts/run_multi_gpu.py)), chạy đủ 27 thí nghiệm CPU và trình bày kết quả. Hai GPU chia nhau cửa sổ văn bản, vẫn chấm đủ 62 tài liệu ở FP32; trên một mô hình nhỏ, NLL mỗi token khớp cách chạy một GPU tới 10⁻⁷. Đây là bản đo lại trên GPU nên lâu hơn 15 phút; sổ tay nộp, chạy trong 15 phút, là `Nhom01_DoAn.ipynb`. Tải tệp lên bằng *Create → Notebook → File → Import Notebook*, chọn *Accelerator: GPU T4 x2* và *Internet: On*, rồi *Save & Run All*. Biến `GPU_STAGE` ở ô đầu chọn `full`, `pilot` (thử nhanh) hoặc `off` (chỉ phát lại lượt đã lưu). Các lượt GPU phụ (E2, quy tắc k, E5, E13) vẫn được phát lại từ `data/saved_runs/`.

## 4. Thời gian chạy đã đo

| Lệnh | Thời gian | Máy |
| --- | --- | --- |
| `run_all.py` (27 thí nghiệm, bản nộp, 25/12/2026) | 177–401 s qua bốn lượt, tùy máy bận hay rảnh | Windows 11, Intel Core Ultra 7 155H, Python 3.12 |
| `Nhom01_DoAn.ipynb`, gồm cả một lượt `run_all.py` | 339–486 s | cùng máy |
| `pytest -q` | 17–48 s; 283 kiểm thử qua, 33 bỏ qua vì cần PyTorch | cùng máy |

Máy còn dưới 1 GB RAM trống thì chậm hơn nhiều: lượt chậm nhất từng gặp là 1.284 s.

`run_all.py` in thời gian tích lũy sau mỗi pha. Trần 15 phút chỉ giữ được khi máy còn RAM trống: đóng ứng dụng khác trước khi chạy. Benchmark chiếm phần lớn thời gian: mỗi cỡ chạy trong một tiến trình riêng, cỡ lớn nhất dùng khoảng 1 GiB RAM. Nếu cần rút ngắn, giảm `analysis.complexity_repeats` hoặc bỏ cỡ lớn trong `analysis.complexity_sizes`, và ghi lại thay đổi khi so sánh kết quả.

Khi so hai lần chạy, bỏ qua cột `thoi_gian_s` và `bo_nho_byte` của `ket_qua.csv`. Các tệp benchmark (`results/tv3/complexity_*.csv`, `beyond_l3_slopes.csv`, `dequant_*.csv`), `matmul_cost.csv`, hai phần `complexity.csv`, `decode.csv` trong `results/ket_qua/` và các hình vẽ từ chúng đo thời gian/bộ nhớ nên thay đổi giữa các lần chạy; mọi tệp còn lại là tất định.

Vì vậy mọi số bấm giờ trong báo cáo lấy từ một lượt đo cố định, [data/saved_runs/timing/timing-20261224-sinq/](data/saved_runs/timing/timing-20261224-sinq/manifest.json) (`analysis.timing_snapshot`). `run_all.py` kiểm SHA-256 rồi phát lại lượt này vào [results/tv3/report_run/](results/tv3/report_run/matmul_cost.csv) và `results/tv3/large/`; số đo của chính lần chạy hiện tại nằm ngay trong `results/tv3/`. Nếu hệ điều hành không báo cỡ L2/L3, `cache_levels.csv` để trống hai cột `cache_bytes` và `crossing_n`, các phép đo khác vẫn chạy.

`pytest -q` với đúng các gói trong `requirements.txt` bỏ qua 33 kiểm thử của mã GPU, vì chúng cần PyTorch. Muốn chạy đủ thì cài thêm `pip install -r requirements-gpu.txt`; các kiểm thử đó vẫn chạy trên CPU.

### Phần chạy riêng, không nằm trong `run_all.py`

| Tập lệnh | Làm gì | Kết quả đã lưu, nộp kèm | Thời gian |
| --- | --- | --- | --- |
| `python scripts/bench_large.py --config config.yaml` | Benchmark độ phức tạp như trong `run_all.py`, thêm hai cỡ 8.388.608 và 16.777.216 trọng số (`analysis.complexity_sizes_large`) | [results/tv3/large/](results/tv3/large/complexity_slopes.csv): `complexity_loglog.csv`, `complexity_slopes.csv`, `complexity_summary.csv`, `cache_levels.csv`, `memory_constant.csv` | Lượt đã lưu không ghi thời gian tổng. 440 lần đo trong `complexity_loglog.csv` (4 phương án × 2 pha × 11 cỡ × 5 lần) cộng lại 89,8 s; thời gian thực dài hơn vì còn khởi động tiến trình cho mỗi cỡ, sinh dữ liệu, lượt làm nóng và bootstrap độ dốc |
| `python scripts/save_timing_run.py --config config.yaml` | E11, E12 và mọi số thời gian mà báo cáo trích; `--controls` đo đối chứng chép bộ nhớ, số vòng K của SINQ128 và chi phí khôi phục INT4; `--repeats 3` đo lại phase quantization ở N lớn | `data/saved_runs/timing/`, phát lại vào [results/tv3/report_run/](results/tv3/report_run/matmul_cost.csv) [results/tv3/server/](results/tv3/server/doubling.csv) và [results/tv3/repeats/](results/tv3/repeats/repeat_summary.csv) | E11, E12 khoảng 2 phút; `--controls` khoảng 2 phút trên máy chủ; `--repeats 3` 413 s |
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
<summary>Danh sách mọi tệp (90 tệp)</summary>

| Tầng | Tệp | Việc |
| --- | --- | --- |
| 1 | [core/config.py](src/core/config.py) | Đọc `config.yaml`, kiểm tra các mục bắt buộc và tính mã băm SHA-256 của cấu hình. |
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
| 3 | [experiments/holdout.py](src/experiments/holdout.py) | Các dự đoán E5–E14 viết trước có đúng trên khối giữ lại (tầng 3, 15, 24, hàng ở giữa) không? |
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
| 3 | [experiments/worked_example.py](src/experiments/worked_example.py) | Cùng một ma trận 4×4, bốn phương án cho ra số nào? |
| 3 | [gpu/checkpoint.py](src/gpu/checkpoint.py) | Tải mô hình và dữ liệu, đọc safetensors, và lưu hoặc khôi phục trọng số đã lượng tử. |
| 3 | [gpu/decompose.py](src/gpu/decompose.py) | Riêng cắt, hoặc riêng làm tròn, làm hại mô hình bao nhiêu? |
| 3 | [gpu/evaluator.py](src/gpu/evaluator.py) | Chấm PPL của mô hình FP32 trên các cửa sổ trượt; NLL cộng dồn bằng FP64 theo từng tài liệu. |
| 3 | [gpu/formats.py](src/gpu/formats.py) | Mỗi định dạng lưu chạy thật trên GPU thì nhanh và gọn đến đâu? |
| 3 | [gpu/four_methods.py](src/gpu/four_methods.py) | Cả bốn phương án được đo ở cùng bộ ngưỡng, cùng phép tách nguồn và cùng số lưới, ở INT4 và INT8. |
| 3 | [gpu/gpu_holdout.py](src/gpu/gpu_holdout.py) | Phần GPU của `report/du_doan_E5_E14.md`: E5 và E13, đo trong một lượt. |
| 3 | [gpu/grids.py](src/gpu/grids.py) | Thứ hạng của ba phương án có đổi khi lưới lượng tử đổi một chút không? |
| 3 | [gpu/int4_kernel.py](src/gpu/int4_kernel.py) | INT4 chạy thật trên GPU nhanh và gọn đến đâu, và có cho cùng PPL với cách khôi phục về FP32 không? |
| 3 | [gpu/matrix.py](src/gpu/matrix.py) | Lượt GPU chính trên Modal: quét trọng số, chấm mô hình và đóng gói bản lưu có SHA-256. |
| 3 | [gpu/multi_gpu.py](src/gpu/multi_gpu.py) | Lượt ma trận PPL của `matrix.py` chia cho nhiều GPU, dùng trên Kaggle T4 x2. Cách tính mọi con số giữ nguyên. |
| 3 | [gpu/output_split.py](src/gpu/output_split.py) | Vì sao SINQ128 có sai số đầu ra thấp hơn Group128Asym dù MSE trọng số ở nhiều ma trận cao hơn? |
| 3 | [gpu/scorer.py](src/gpu/scorer.py) | Khung chung của mọi thí nghiệm GPU: nạp mô hình, thay trọng số ngay trong bộ nhớ rồi chấm lại NLL. |
| 3 | [gpu/sensitivity.py](src/gpu/sensitivity.py) | Vì sao sai số đầu ra nhỏ hơn mà mô hình vẫn tệ hơn? Đo sai số theo hướng mà NLL nhạy. |
| 3 | [gpu/studies.py](src/gpu/studies.py) | Danh sách các thí nghiệm GPU mà `scripts/run_modal.py::study` chạy được. |
| 3 | [gpu/texts.py](src/gpu/texts.py) | Các tập văn bản dùng để chấm mô hình, và nơi đặt chúng trên ổ dữ liệu của Modal. |
| 3 | [gpu/threshold_mechanism.py](src/gpu/threshold_mechanism.py) | Vì sao Group128 INT4 ở P99,9 hại mô hình hơn P100, dù MSE trọng số thấp hơn? |
| 3 | [gpu/thresholds.py](src/gpu/thresholds.py) | Chọn ngưỡng cắt trên văn bản khác thì có còn ra P100 không? |
| 3 | [gpu/variants.py](src/gpu/variants.py) | Trọng số khôi phục của bốn phương án, với ngưỡng, lưới hoặc scale cột do thí nghiệm GPU chỉ định. |
| 4 | [predictions/deployment.py](src/predictions/deployment.py) | INT4 chạy thật có giữ đúng PPL không, và vì sao sai số đầu ra nhỏ hơn mà mô hình vẫn tệ hơn? Phát lại hai lượt GPU, chấm K1–K4, R1–R6. |
| 4 | [predictions/deployment_verdicts.py](src/predictions/deployment_verdicts.py) | Phán quyết K1–K4 và R1–R6 theo đúng các ngưỡng bác bỏ ghi trong `report/du_doan_kernel_do_nhay.md` trước khi chạy. |
| 4 | [predictions/early.py](src/predictions/early.py) | Chấm các dự đoán E1–E3 (`report/du_doan_bo_sung.md`) bằng số đo đã có trong `results/`. |
| 4 | [predictions/four_methods.py](src/predictions/four_methods.py) | Bốn phương án ở cùng bộ ngưỡng, cùng phép tách nguồn, cùng số lưới; và mỗi định dạng chạy thật nhanh đến đâu? Chấm M1–M12. |
| 4 | [predictions/four_methods_verdicts.py](src/predictions/four_methods_verdicts.py) | Phán quyết M1–M12 theo đúng các ngưỡng bác bỏ ghi trong `report/du_doan_bon_phuong_an.md` trước khi chạy. |
| 4 | [predictions/format_timing.py](src/predictions/format_timing.py) | Năm định dạng chạy thật trên GPU: chất lượng, bộ nhớ, và thời gian qua mọi lượt đo đã lưu. |
| 4 | [predictions/limits.py](src/predictions/limits.py) | Những hạn chế của kết quả chính nặng đến đâu? Phát lại ba thí nghiệm GPU và chấm H1–H9. |
| 4 | [predictions/limits_verdicts.py](src/predictions/limits_verdicts.py) | Phán quyết H1–H9 theo đúng các ngưỡng bác bỏ ghi trong `report/du_doan_han_che.md` trước khi chạy. |
| 4 | [predictions/mechanism.py](src/predictions/mechanism.py) | Vì sao P99,9 hại mô hình hơn P100? Phát lại lượt GPU, chấm P1–P7 và thử luật zero-point trên 196 ma trận. |
| 4 | [predictions/score_all.py](src/predictions/score_all.py) | Chấm mọi tệp dự đoán của nhóm bằng số đo đã có trong `results/`. |
| 4 | [predictions/sinq.py](src/predictions/sinq.py) | SINQ128 trên mô hình: sai số đầu ra của 196 ma trận với đầu vào thật, và phán quyết S1–S6. |
| 4 | [predictions/week8.py](src/predictions/week8.py) | Chấm các dự đoán tuần 8 về MinMax, Group128Asym và Group128 (`report/du_doan.md`, commit e2e68de, 07/12/2026). |
| 5 | [reporting/labels.py](src/reporting/labels.py) | Tên phương án và khuôn một dòng của `ket_qua.csv`. |
| 5 | [reporting/latex.py](src/reporting/latex.py) | Thân bảng và dữ liệu hình của `report/bao_cao.tex`, sinh từ `results/` bởi `scripts/render_report.py`. |
| 5 | [reporting/latex_charts.py](src/reporting/latex_charts.py) | Dữ liệu của các biểu đồ thay cho bảng số trong `report/bao_cao.tex`: mỗi hàm trả về `{tên tệp .dat: nội dung}`. |
| 5 | [reporting/latex_format.py](src/reporting/latex_format.py) | Cách viết số, khoảng và dòng bảng dùng chung cho mọi bảng LaTeX của báo cáo. |
| 5 | [reporting/latex_four_methods.py](src/reporting/latex_four_methods.py) | Bảng và dữ liệu hình LaTeX của lượt đo bù: bốn phương án ở cùng ngưỡng, cùng phép tách nguồn, cùng tám lưới; năm định dạng chạy thật. |
| 5 | [reporting/paired.py](src/reporting/paired.py) | CI ghép cặp theo tài liệu giữa các cấu hình của những lượt GPU đã lưu. |
| 5 | [reporting/report_tables.py](src/reporting/report_tables.py) | Ghép mọi bảng số của báo cáo thành một tệp Markdown, mỗi bảng có liên kết tới CSV nguồn. |
| 5 | [reporting/result_rows.py](src/reporting/result_rows.py) | Các dòng của `results/ket_qua.csv`: mỗi hàm đổi kết quả của một thí nghiệm thành dòng 7 cột. |
| 5 | [reporting/snapshots.py](src/reporting/snapshots.py) | PPL của mọi cấu hình là bao nhiêu? Phát lại các lượt GPU đã lưu, sau khi kiểm SHA-256. |
| 5 | [reporting/table_format.py](src/reporting/table_format.py) | Hàm định dạng dùng chung cho các bảng Markdown của báo cáo. |
| 5 | [reporting/tables_cost.py](src/reporting/tables_cost.py) | Các bảng chi phí: thời gian, bộ nhớ, giải lượng tử, nhân ma trận và độ phủ CI. |
| 5 | [reporting/tables_decision.py](src/reporting/tables_decision.py) | Bảng quyết định của báo cáo: đo đặc tính của trọng số, rồi chọn phương án và ngưỡng. |
| 5 | [reporting/tables_deployment.py](src/reporting/tables_deployment.py) | Các bảng của kernel INT4 thật, độ nhạy theo hướng và phép đo thời gian trên máy chủ. |
| 5 | [reporting/tables_four_methods.py](src/reporting/tables_four_methods.py) | Các bảng của lượt đo bù: ngưỡng, nguồn sai số, tám lưới của cả bốn phương án và các định dạng chạy thật. |
| 5 | [reporting/tables_limits.py](src/reporting/tables_limits.py) | Các bảng của ba thí nghiệm về hạn chế (H1–H9), nghiên cứu chọn ngưỡng và ngân sách. |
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
| `src/config.py`, `io.py`, `scoring.py`, `uncertainty.py`, `synthetic.py` | cùng tên, trong `src/core/` |
| `src/matrix.py`, `decompose.py`, `evaluator.py`, `checkpoint.py`, `gpu_holdout.py`, `threshold_mechanism.py` | cùng tên, trong `src/gpu/` |

</details>

## 6. Kết quả chính

**Trả lời ngắn cho câu hỏi của đề tài (Qwen3-1.7B-Base, WikiText-2):**

1. Ở INT4, tại ngưỡng có MSE nhỏ nhất, **làm tròn là nguồn lớn hơn** ở cả bốn phương án: 65% MSE của MinMax, 90–94% của ba phương án theo nhóm.
2. Nhưng cũng ở INT4, **mỗi đơn vị MSE của cắt hại mô hình gấp 2,6 đến 22,8 lần** làm tròn. Vì vậy ngưỡng tốt nhất cho mô hình luôn cao hơn ngưỡng tốt nhất cho MSE.
3. **SINQ128 tốt nhất ở INT4**: PPL 12,82, so với 14,15 của phương án đứng thứ hai, vì nó dời sai số sang cột ít ảnh hưởng tới đầu ra chứ không vì MSE nhỏ hơn.

![Đường đi của phép đo: từ weight, qua sai số đầu ra của từng ma trận, tới NLL của mô hình](report/latex/hinh/duong_di.png)

*Ba cấp đo của đồ án: weight, đầu ra của từng ma trận, và mô hình.*

### Mười một cấu hình trong cùng điều kiện

Cùng checkpoint, 62 tài liệu WikiText-2 test (298.876 token), cùng GPU A100, không đặt threshold ([format_comparison.csv](results/matrix/a3-sinq-20261224/full/format_comparison.csv), [paired_ci.csv](results/matrix/a3-sinq-20261224/full/paired_ci.csv)).

| Cấu hình | PPL | ΔNLL/token so với FP32 [CI 95%] | Sai số logits | Suy luận (s) | Tệp weight (GB) |
| --- | ---: | --- | ---: | ---: | ---: |
| FP32 (đối chứng) | 11,579 | 0 | 0 | 0,513 | 6,88 |
| FP16 | 11,579 | 0 | 1,3·10⁻⁶ | 0,516 | 4,06 |
| BF16 | 11,579 | 0 | 0 | 0,517 | 4,06 |
| INT8 SINQ128 | 11,580 | 0,0000 [−0,0002; 0,0002] | 0,0069 | 0,516 | 2,71 |
| INT8 Group128Asym | 11,589 | 0,0008 [0,0004; 0,0013] | 0,0106 | 0,517 | 2,71 |
| INT8 Group128 | 11,629 | 0,0043 [0,0039; 0,0047] | 0,0126 | 0,519 | 2,70 |
| INT8 MinMax | 12,352 | 0,0646 [0,0616; 0,0678] | 0,0629 | 0,516 | 2,65 |
| **INT4 SINQ128** | **12,817** | 0,1015 [0,0973; 0,1057] | 0,0876 | 0,517 | 2,01 |
| INT4 Group128Asym | 14,151 | 0,2006 [0,1933; 0,2076] | 0,1262 | 0,516 | 2,00 |
| INT4 Group128 | 14,497 | 0,2247 [0,2160; 0,2334] | 0,1444 | 0,519 | 1,99 |
| INT4 MinMax | 1,6·10⁷ | 14,2 [14,1; 14,2] | 1,1777 | 0,517 | 1,95 |

Thời gian suy luận bằng nhau vì weight đã được khôi phục về FP32 trước khi nhân. Thời gian khi mỗi định dạng chạy thật ở mục *Chi phí* bên dưới.

### Nguồn nào lớn hơn về MSE?

![Tám ô: hàng trên INT4, hàng dưới INT8, mỗi cột một phương án; đường clipping giảm và đường rounding tăng khi nới threshold](report/latex/hinh/nguong.png)

**Hình kết quả chính.** MSE chia cho phương sai σ² của mảnh, theo threshold. Đường là trung vị, dải mờ là P10–P90 của 21 mảnh lấy từ checkpoint, mỗi mảnh gồm mọi hàng của 128 cột liền nhau. Đi sang phải là cắt ít dần; vạch đứng là ngưỡng tối ưu trung vị, ghi trong ngoặc. Số: [tiles_curve_bands.csv](results/a3/tiles_curve_bands.csv).

- **Ngưỡng tối ưu:** trung vị INT4 là P98,95 (MinMax), P99,45 (Group128) và P99,5 (Group128Asym, SINQ128). Tại đó làm tròn chiếm 65% MSE của MinMax và 90–94% MSE của ba phương án theo nhóm. Ở INT8 cắt gần như không giúp phương án theo nhóm: MSE giảm chưa tới 0,1% so với P100.

### Nguồn nào hại mô hình hơn?

<img src="report/latex/hinh/tach_nguon.png" width="460" alt="Tỉ số ảnh hưởng của clipping so với rounding trên mỗi đơn vị MSE: ở INT4 cả bốn phương án đều nằm bên phải vạch 1, từ 2,6 tới 22,8 lần">

*Mức tăng NLL trên mỗi đơn vị MSE, clipping chia cho rounding, kèm CI 95%. Bên phải vạch 1: clipping hại hơn.*

- **Ở INT4, cắt hại hơn làm tròn trên mỗi đơn vị MSE, ở cả bốn phương án:** 22,8 lần (MinMax), 19,3 (SINQ128), 5,1 (Group128), 2,6 (Group128Asym) ([four_sources.csv](results/a3/four_sources.csv)). Một lý do: sai số cắt tương quan dương với đầu ra của lớp, sai số tròn thì gần 0. Ở INT8 không có quy luật chung: Group128Asym chỉ 0,8 lần.
- **Nguồn lớn hơn về MSE chưa chắc làm hỏng mô hình nhiều hơn:** MinMax INT4 ở P99,75 có 89,5% MSE là làm tròn, nhưng riêng cắt làm NLL tăng 1,12, riêng làm tròn chỉ 0,42.

### MSE nhỏ nhất có cho mô hình tốt nhất không?

Không. Hàng trên là MSE của trọng số, hàng dưới là ΔNLL của mô hình, INT4. Ở cả bốn phương án, điểm thấp nhất của hàng dưới nằm bên phải điểm thấp nhất của hàng trên.

![Tám đồ thị theo threshold, mỗi cột một phương án INT4: MSE thấp nhất ở P99 hoặc P99,5, ΔNLL trên mỗi token thấp nhất ở P99,9 trở lên](report/latex/hinh/mo_hinh_theo_nguong.png)

- **MSE trọng số chọn sai ngưỡng ở cả bốn phương án INT4:** MSE nhỏ nhất ở P99–P99,5, ΔNLL nhỏ nhất ở P99,9 trở lên ([four_thresholds.csv](results/a3/four_thresholds.csv)). Quy tắc nhân MSE cắt với hệ số k rồi tối ưu lại (chọn P99,9 cho Group128) cũng sai: ΔNLL +0,0554 [0,0506; 0,0599], PPL 15,32 so với 14,50.
- **P100 là ngưỡng an toàn cho ba phương án theo nhóm, không phải ngưỡng tốt nhất duy nhất:** mức tốt nhất chỉ hơn P100 nhiều nhất 0,0032 (SINQ128 ở P99,9), nhỏ hơn dao động do đổi lưới. MinMax INT4 thì bắt buộc phải cắt.
- **Hướng của sai số giải thích được chỗ đó:** khai triển ΔNLL ≈ ⟨∇L, δ⟩ + ½⟨δ, Fδ⟩ (F là ma trận Fisher) xếp đúng thứ tự cả sáu biến thể INT4 đã thử, kể cả cặp P99,9 và P100 mà MSE và sai số đầu ra đều xếp ngược. Con số dự báo cao hơn thực tế 1,10–1,37 lần ([sensitivity_variants.csv](results/a3/sensitivity_variants.csv)).

### Vì sao SINQ128 tốt nhất ở INT4?

SINQ128 thắng nhờ *chỗ đặt* sai số, không nhờ giảm MSE.

<p>
<img src="report/latex/hinh/dau_ra.png" width="47%" alt="Đồ thị phân tán: tỉ số MSE của trọng số quanh 1, tỉ số sai số đầu ra phần lớn dưới 1">
<img src="report/latex/hinh/phep_chieu.png" width="43%" alt="Phần vị trí giảm sai số đầu ra ở cả bảy projection; phần độ lớn và tương quan gần 0">
</p>

*Trái: SINQ128 chia cho Group128Asym, mỗi chấm là một trong 196 ma trận ([sinq_output.csv](results/a3/sinq_output.csv)). Phải: tách hiệu sai số đầu ra của hai phương án thành ba phần; số âm là SINQ128 thấp hơn.*

- **Cấp mô hình:** SINQ128 cho PPL thấp nhất ở INT4: 12,82, so với 14,15 của Group128Asym, 14,50 của Group128 và 11,58 của FP32. ΔNLL/token SINQ128 − Asym = −0,0990 [−0,1057; −0,0921], 62 tài liệu ghép cặp. Ở INT8 hai phương án chỉ chênh −0,0008 trên lưới gốc ([paired_ci.csv](results/matrix/a3-sinq-20261224/full/paired_ci.csv)).
- **Vì sao, dù MSE trọng số gần bằng nhau:** sai số đầu ra với đầu vào thật của SINQ128 INT4 thấp hơn Asym ở 192/196 ma trận, trung vị −24%, trong khi MSE trọng số chỉ giảm 1% ([sinq_output_summary.csv](results/a3/sinq_output_summary.csv)). Tách ba phần: chỗ đặt sai số −0,221, độ lớn −0,010, tương quan 0,000 ([limits_split_summary.csv](results/a3/limits_split_summary.csv)). Xáo cột của ma trận sai số, giữ nguyên MSE, thì SINQ128 tệ hơn cả Asym.
- **SINQ128 không phải lúc nào cũng tốt hơn Asym về MSE trọng số:** MSE thấp hơn ở 15/21 mảnh giữ lại, tỉ số 0,92–1,02. Lý do: cột có σ lớn chưa chắc giữ cực trị của hàng, mà cực trị mới quyết định bước lượng tử. Công thức theo bước (ρ) đoán đúng phía ở 41/42 mảnh ([tiles_methods.csv](results/a3/tiles_methods.csv)); trên dữ liệu tổng hợp MSE đổi từ −55% đến +131% ([sinq_reversal.csv](results/a3/sinq_reversal.csv)).

### Thứ hạng còn đúng khi đổi lưới không?

![Hai đồ thị ΔNLL của ba phương án theo nhóm trên 8 lưới: ở INT4 ba cụm điểm tách nhau, ở INT8 SINQ128 và Group128Asym chồng lên nhau](report/latex/hinh/nhieu_luoi.png)

- **Thứ hạng INT4 giữ nguyên khi lặp trên nhiều lưới:** SINQ128 < Group128Asym < Group128 < MinMax về ΔNLL ở 64/64 cặp của 8 lưới ([four_grid_pairs.csv](results/a3/four_grid_pairs.csv)). Trung bình 8 lưới: SINQ128 − Asym = −0,1134 [−0,1227; −0,1043], bốc lại cả lưới lẫn tài liệu.
- **Ở INT8, SINQ128 không còn hơn Group128Asym:** trên 8 lưới, hiệu là −0,0002 [−0,0011; 0,0006]. Cả hai vẫn tốt hơn Group128 khoảng 0,002, và cả ba thấp hơn MinMax ở 64/64 cặp ([four_grid_noise.csv](results/a3/four_grid_noise.csv), [four_grid_pairs.csv](results/a3/four_grid_pairs.csv)).

### Chi phí

![Ba đồ thị: tổng thời gian và thời gian mỗi trọng số theo N, thang log, và slope đo được của bốn phương án so với việc chỉ chép mảng](report/latex/hinh/thoi_gian.png)

- **Thời gian quantize:** SINQ128 quantize chậm hơn Group128Asym 4–10 lần, ba lượt đo lại cho 5,3–6,4 lần ([repeat_summary.csv](results/tv3/repeats/repeat_summary.csv)); cả bốn phương án có thời gian tăng gần tuyến tính theo số trọng số ([complexity_summary.csv](results/tv3/large/complexity_summary.csv)).

![Hai đồ thị: MSE theo số bit mỗi trọng số khi đổi cỡ nhóm, và thời gian của cả mô hình trên GPU so với BF16](report/latex/hinh/nhom_toc_do.png)

- **Định dạng lưu chạy thật trên GPU:** ΔNLL lệch không quá 0,0019 so với cách khôi phục về FP32. INT4 ít bộ nhớ hơn BF16 2,5 lần và sinh token nhanh hơn 2–11%; INT8 ít hơn 1,7 lần nhưng sinh token chậm hơn 19–25% vì phải khôi phục trước mỗi phép nhân. Thời gian đọc đổi theo máy chủ nên chưa kết luận được ([format_quality.csv](results/a3/format_quality.csv), [format_repeats.csv](results/a3/format_repeats.csv)).

### Chọn phương án nào?

| Khi nào | Chọn | Bằng chứng |
| --- | --- | --- |
| INT4, tới 39% nhóm có trọng số 8σ | Group128 thay cho MinMax | MSE giảm 46%, vượt mức hòa vốn 29% của 0,25 bit thêm (dữ liệu tổng hợp) |
| INT4, từ 87% nhóm có trọng số 8σ | MinMax | Group128 chỉ còn giảm 10% MSE, không đủ bù (dữ liệu tổng hợp) |
| INT4, đo được sai số đầu ra và SINQ128 thấp hơn | SINQ128, P100 | PPL 12,82 so với 14,15; sai số đầu ra thấp hơn ở 192/196 ma trận |
| INT4, chỉ có trọng số, tỉ số dự báo ρ > 1 | Group128Asym, P100 | Đỉnh 8σ ở cột σ nhỏ làm MSE của SINQ128 cao hơn 131% (dữ liệu tổng hợp) |
| INT4, buộc dùng một bước cho cả ma trận | MinMax, P99,9 | PPL 76,4 so với 1,6·10⁷ ở P100; vẫn hỏng nặng |
| INT8, độ lệch tâm của nhóm d ≥ 0,04 | Group128Asym, P100 | MSE thấp hơn Group128 ở 196/196 ma trận |
| INT8, d < 0,04 | Group128, P100 | Không đáng thêm 0,0625 bit/trọng số cho zero-point |

Bảng đầy đủ kèm giá phải trả ở mục 6.1 của [báo cáo](report/Nhom01_BaoCao.pdf).

**Thí nghiệm nghịch.** Đổi từng đặc tính của dữ liệu cho tới khi bên thắng đổi, rồi so với công thức dự báo ([sinq_reversal.csv](results/a3/sinq_reversal.csv), [switch_summary.csv](results/a3/switch_summary.csv), [outlier_reversal_summary.csv](results/a3/outlier_reversal_summary.csv)).

![Bốn đồ thị: SINQ128 thắng khi độ lệch chuẩn các cột chênh nhau, thua khi đỉnh nằm ở cột có σ nhỏ; zero-point hết đáng dùng khi độ lệch tâm d nhỏ hơn khoảng 0,04; Group128 hết đáng dùng khi khoảng 63% nhóm trở lên có ngoại lai](report/latex/hinh/nghich.png)

- **Zero-point có điểm đổi đo được:** ở INT8, zero-point của Asym đáng thêm bit khi độ lệch tâm của nhóm d ≥ 0,04. Công thức bước dự báo 0,040; ép d trên nhóm thật thì lựa chọn đổi giữa 0,04 và 0,05 ([switch_summary.csv](results/a3/switch_summary.csv)). Trên 196 tensor đầy đủ Asym có MSE thấp nhất ở mọi tensor ([tensor_decision.csv](results/a3/tensor_decision.csv)).

### Dò một con số về nguồn

1. Mỗi bảng và hình trong báo cáo có dòng *Nguồn* trỏ tới tệp CSV trong `results/`.
2. Mỗi con số trong lời văn có một dòng ở [report/nguon_so.csv](report/nguon_so.csv): mục, số in ra, tệp, cột, điều kiện lọc và phép đổi đơn vị. [tests/test_traceability.py](tests/test_traceability.py) tính lại từng dòng và báo lỗi nếu lệch.
3. Mỗi dòng của [ket_qua.csv](results/ket_qua.csv) ghi người phụ trách và thước đo ở cột `ghi_chu`.
4. Số đo trên GPU đọc từ bản lưu trong `data/saved_runs/`; `run_all.py` kiểm SHA-256 trước khi dùng.

### 6.1 Các tệp dự đoán

Tám bộ dưới đây có 81 dự đoán về bốn phương án MinMax, Group128, Group128Asym và SINQ128: 57 đúng, 22 sai, 2 không kết luận được.

**Dự đoán đã rút.** Mười ba dự đoán không còn trong các bộ này:

- Mười dự đoán nói về hai phương án nhóm đã thay ngày 24/12/2026 (ACIQ-Laplace và ngưỡng histogram có trọng số λ). Trước khi rút, bảy dự đoán đã chấm đúng (E16, E17, hai hàng E2, ba dự đoán λ) và **ba đã chấm sai** (E4, E15, dự đoán TV2 của tuần 8). Mã, số đo và phán quyết của chúng nằm ở commit [`a4a9573`](https://github.com/hdmathacp2006/Clipping-or-Rounding-Decomposing-Weight-Quantization-Error-in-a-1.7B-Language-Model/tree/a4a9573).
- Ba dự đoán H10–H12 cần mô hình và văn bản khác; cả ba đã chấm đúng, ở commit [`5128568`](https://github.com/hdmathacp2006/Clipping-or-Rounding-Decomposing-Weight-Quantization-Error-in-a-1.7B-Language-Model/tree/5128568).

| Tệp | Nội dung | Có commit trước lượt đo? | Chấm ở |
| --- | --- | --- | --- |
| [du_doan.md](report/du_doan.md) | Dự đoán nộp tuần 8, giữ nguyên bản đã nộp (commit `e2e68de`, 07/12/2026) vì đề không cho sửa. Chỉ chấm ba dự đoán về phương án đang dùng: TV1, TV3, TV4 | Không chứng thực được: commit cùng đợt với kết quả (07/12, 00:55) | [week8_verdicts.csv](results/a3/week8_verdicts.csv): đúng 3/3 |
| [du_doan_bo_sung.md](report/du_doan_bo_sung.md) | E1–E3 | Có | [e1_e3_verdicts.csv](results/a3/e1_e3_verdicts.csv): đúng 17/20 |
| [du_doan_E5_E14.md](report/du_doan_E5_E14.md) | E5–E14 trên khối giữ lại | Không | [holdout_verdicts.csv](results/a3/holdout/holdout_verdicts.csv), [timing_verdicts.csv](results/tv3/report_run/timing_verdicts.csv): đúng 4, sai 4, E11 và E12 không kết luận |
| [du_doan_sinq.md](report/du_doan_sinq.md) | S1–S6 về SINQ128 | Có, commit `8d3d0a4` trước mọi phép đo SINQ128 | [sinq_verdicts.csv](results/a3/sinq_verdicts.csv): S1–S5 đúng, S6 sai |
| [du_doan_han_che.md](report/du_doan_han_che.md) | H1–H9 về hạn chế: vì sao SINQ128 tốt hơn, lưới khác, ngưỡng | Có, commit `924e4ed` trước cả lượt chạy thử | [limits_verdicts.csv](results/a3/limits_verdicts.csv): đúng 7/9; H8, H9 sai |
| [du_doan_kernel_do_nhay.md](report/du_doan_kernel_do_nhay.md) | K1–K4 về INT4 chạy thật trên GPU, R1–R6 về hướng nhạy của NLL | Có, commit `c23e739` trước cả lượt chạy thử | [deployment_verdicts.csv](results/a3/deployment_verdicts.csv): đúng 6/10; K2, K3, K4, R5 sai |
| [du_doan_bon_phuong_an.md](report/du_doan_bon_phuong_an.md) | M1–M12: cả bốn phương án ở cùng ngưỡng, cùng phép tách nguồn, cùng lưới; năm định dạng chạy thật | Có, commit `9097267` trước cả lượt chạy thử | [four_methods_verdicts.csv](results/a3/four_methods_verdicts.csv): đúng 8, sai M4, M6, M8, M9 |
| [giao_thuc_P999.md](report/giao_thuc_P999.md) | P1–P7 và Q1–Q4 về P99,9 | Có, trước lượt đầy đủ; lượt chạy thử chạy trước commit vài phút (ghi trong tệp) | [mechanism_verdicts.csv](results/a3/mechanism_verdicts.csv): đúng 7/11 |

E5–E14 đo trên [data/blocks_holdout/](data/blocks_holdout/README.md): 21 khối từ lớp 3, 15, 24, lấy 32 hàng giữa tensor. Mã: [src/experiments/holdout.py](src/experiments/holdout.py) (CPU) và [src/gpu/gpu_holdout.py](src/gpu/gpu_holdout.py) (GPU).

| Dự đoán | Nội dung | Phụ trách | Chạy ở đâu | Kết quả |
| --- | --- | --- | --- | --- |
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

- Ở INT8 chưa phân được SINQ128 với Group128Asym: hiệu ΔNLL trên 8 lưới là −0,0002 [−0,0011; 0,0006], CI chứa 0.
- Một mô hình (Qwen3-1.7B-Base) và một tập văn bản (WikiText-2), giữ cố định theo nguyên tắc của đề. Con số ΔNLL không suy ra được cho mô hình hay văn bản khác.
- Khai triển bậc hai xếp hạng đúng sáu biến thể nhưng báo cao hơn thực tế 1,10–1,37 lần, vì sai số INT4 quá lớn cho một khai triển quanh weight gốc.
- CI 95% theo tài liệu hơi hẹp: mô phỏng từ dữ liệu thật cho độ phủ 93,4% [91,7; 94,8] với 62 tài liệu, và giả định các tài liệu độc lập ([coverage.csv](results/tv3/coverage.csv)).
- Mỗi khối giữ hàng chứa max của tensor nên hơi thiên về đuôi.
- Tốc độ INT4 mới đo với một phép nhân có sẵn của PyTorch, trên A100, batch 1. Phép nhân khác hoặc GPU khác có thể cho tỉ lệ khác.

## 8. Báo cáo, dữ liệu và nộp bài

- [Báo cáo PDF](report/Nhom01_BaoCao.pdf), [nguồn LaTeX](report/bao_cao.tex), [dự đoán tuần 8](report/du_doan.md), [nguồn từng số trong báo cáo](report/nguon_so.csv), [phân công](report/phan_cong.md).
- Tệp trong `data/saved_runs/` giữ nguyên byte để kiểm SHA-256 (`.gitattributes` tắt chuyển dòng). [Nguồn và giấy phép dữ liệu](data/SOURCE_AND_LICENSE.md).
- Đóng gói: `python scripts/package_submission.py` kiểm lại mọi manifest SHA-256, chạy `pytest -q`, rồi tạo `01_A3.zip` cạnh thư mục repo với gốc `doan-A3-01/`. Tệp nén bỏ `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/assets/`, `data/runs/`, mọi `*.log` và tệp nháp ở gốc; nếu thiếu tệp của E5–E14 (`data/blocks_holdout/`, `src/experiments/holdout.py`, `src/gpu/gpu_holdout.py`, kiểm thử) hoặc vượt 100 MB thì dừng.
- Render lại báo cáo (tách khỏi phần tái lập CPU, cần XeLaTeX của TeX Live hoặc MiKTeX): `python scripts/render_report.py` sinh thân bảng và dữ liệu hình từ `results/` vào [report/latex/](report/latex/dinh_dang.tex), vẽ các hình (PDF cho báo cáo, PNG cho README này nếu máy có `pdftocairo`), rồi biên dịch `report/Nhom01_BaoCao.pdf`. Thêm `--data-only` để chỉ sinh bảng và dữ liệu, `--keep-figures` để dùng lại hình cũ.

### Chạy lại ma trận GPU trên Modal

```powershell
.\.venv\Scripts\python.exe -m pip install modal
.\.venv\Scripts\python.exe -m modal setup
# Tải mô hình và văn bản đúng phiên bản (chỉ CPU, một lần)
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::prepare'
# Mọi thí nghiệm GPU chạy bằng một lệnh; thử bằng --stage pilot trước, thêm --fetch để chỉ tải lại lượt đã lưu (lượt bị ngắt thì tải các phần đã xong)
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
| `four_methods` | Cả bốn phương án ở cùng bộ ngưỡng, cùng phép tách nguồn, cùng tám lưới, ở INT4 và INT8 |
| `formats` | FP32, FP16, BF16, INT8 và INT4 chạy thật: PPL, bộ nhớ và thời gian |
| `int4_kernel` | INT4 chạy thật trên GPU: có giữ PPL, có nhanh hơn, có gọn hơn không |
| `sensitivity` | Sai số nằm theo hướng nào thì NLL nhạy: gradient và ma trận Fisher |

Các khối liền kề trong `data/blocks/` được trích một lần từ checkpoint đã ghim ([nguồn và cách trích](data/blocks/README.md)). Mô hình và văn bản gốc không nộp kèm: `python scripts/download_assets.py` tải Qwen3-1.7B-Base và WikiText-2 (khoảng 3,4 GB) rồi so số byte và SHA-256 với [data/tai_ve.json](data/tai_ve.json). Thêm `--extra` để tải WikiText-2 validation (chỉ dùng để chọn ngưỡng), `--verify-only` để chỉ kiểm tệp đã có. Phần tải cần `huggingface_hub` trong `requirements-gpu.txt`; `run_all.py` không cần các tệp này. Trích lại: `python scripts/extract_blocks.py --checkpoint data/assets/model/model.safetensors`. Tập khối giữ lại cho E5–E14 trích từ cùng checkpoint: `python scripts/extract_blocks.py --set blocks_holdout` ([cách chọn hàng](data/blocks_holdout/README.md)). Mảnh đủ hàng: `--set tiles` và `--set tiles_holdout` ([cách chọn cột](data/tiles/README.md)).

Ma trận dùng cùng checkpoint, tài liệu và cửa sổ cho FP32, FP16, BF16 và bốn phương án ở INT4/INT8; mỗi lượt ghi GPU, phiên bản gói, kích thước tệp và thời gian khôi phục. Lô chấm là 64 cửa sổ, riêng ba phần lưới INT8 của Group128, Group128Asym và SINQ128 là 256; mỗi phần tự dừng nếu NLL FP32 của một tài liệu lệch lượt đã lưu quá 10⁻⁶ (đo được: 1,1·10⁻⁸). Thử lại phần thiếu của một lượt bị ngắt bằng `--only <phần>,<phần>`.
