# A3 · Clipping or Rounding? Decomposing Weight Quantization Error in a 1.7B Language Model

**Tên tiếng Việt:** Cắt biên hay làm tròn: nguồn sai số nào lớn hơn

**Mã đề tài:** A3 (⋆⋆⋆) · **Nhóm:** 01 · Phương pháp số cho Khoa học Dữ liệu

Đồ án tách clipping error (cắt biên) và rounding error (làm tròn) khi quantize weight của Qwen3-1.7B-Base, quét threshold để tìm mức có MSE nhỏ nhất, rồi đo ảnh hưởng lên perplexity trên WikiText-2. Mô hình và dữ liệu được giữ cố định; thứ thay đổi là lưới và cách chọn threshold.

![Cùng một group weight trên hai lưới INT4. Hình (a): threshold ở weight lớn nhất, lưới thưa, không weight nào bị clip. Hình (b): threshold thấp đi một nửa, lưới dày gấp đôi nhưng weight w2 bị kéo về c (clipping error)](report/latex/hinh/co_che.png)

*Hai nguồn sai số trên lưới INT4.*

**Xem nhanh:** [Báo cáo PDF](report/Nhom01_BaoCao.pdf) · [Kết quả chính](#6-kết-quả-chính) · [Bảng `ket_qua.csv`](results/ket_qua.csv) · [Sổ tay chạy lại](Nhom01_DoAn.ipynb) · [Phân công](report/phan_cong.md)

**Chạy lại trong khoảng 3–8 phút, không cần GPU, không cần mạng:**

```bash
pip install -r requirements.txt
```

```bash
python scripts/run_all.py --config config.yaml
```

**Mục lục:** [1. Thành viên](#1-thành-viên-và-phương-án-phụ-trách) · [2. Cài](#2-cách-cài) · [3. Chạy](#3-cách-chạy) · [4. Thời gian chạy](#4-thời-gian-chạy-đã-đo) · [5. Thư viện](#5-thư-viện-và-phiên-bản-cho-phần-thuật-toán) · [Sơ đồ mã](#sơ-đồ-mã-trong-src) · [6. Kết quả](#6-kết-quả-chính) · [7. Hạn chế](#7-hạn-chế-đã-biết) · [8. Báo cáo, dữ liệu, GPU](#8-báo-cáo-dữ-liệu-và-nộp-bài)

**Hướng dẫn riêng:** [Từng thí nghiệm](#chạy-từng-thí-nghiệm) · [Sổ tay Jupyter](#chạy-sổ-tay-jupyter) · [Seed hoặc dữ liệu khác](#chạy-với-seed-hoặc-dữ-liệu-khác) · [Kaggle](#chạy-trên-kaggle) · [Modal](#chạy-lại-ma-trận-gpu-trên-modal)

## 1. Thành viên và phương án phụ trách

| Khóa trong `config.yaml` | Thành viên | Phương án | Mã |
| --- | --- | --- | --- |
| `ThanhVien1` | Nguyễn Phi Hùng | Per-tensor Min–Max Quantization (MinMax): một step size cho cả ma trận; lưu trữ FP16/BF16 | [src/quant/tv1_minmax.py](src/quant/tv1_minmax.py) |
| `ThanhVien2` | Tô Quang Nhật | Per-group Asymmetric Quantization (Group128Asym): thêm zero-point nguyên cho mỗi group | [src/quant/tv2_group128_asym.py](src/quant/tv2_group128_asym.py) |
| `ThanhVien3` | Đặng Phước Hùng | Sinkhorn-Normalized Quantization (SINQ128): cân bằng hàng và cột rồi quantize như Group128Asym | [src/quant/tv3_sinq.py](src/quant/tv3_sinq.py) |
| `ThanhVien4` | Trần Phúc Tài | Per-group Symmetric Quantization (Group128): một step size cho mỗi group 128 weight; codec INT4/INT8 | [src/quant/tv4_group128.py](src/quant/tv4_group128.py) |

Chi tiết phân công và mục báo cáo: [report/phan_cong.md](report/phan_cong.md).

![Bốn ma trận: MinMax dùng một step size cho cả ma trận, Group128 một step size cho mỗi đoạn 128 weight trên hàng, Group128Asym thêm zero-point, SINQ128 thêm scale cho cột](report/latex/hinh/bon_phuong_an.png)

*Phạm vi dùng chung step size của bốn phương án. Hình vẽ group 4 weight thay cho 128.*

## 2. Cách cài

Chỉ cần Python 3.12 hoặc 3.13 và các gói trong `requirements.txt`. Mọi lệnh trong README chạy từ thư mục gốc của repo.

```bash
pip install -r requirements.txt
```

Trên Windows nên dùng môi trường ảo. Tạo môi trường:

```powershell
py -3.12 -m venv .venv
```

Cài gói vào môi trường đó:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Khi dùng môi trường ảo, thay `python` ở đầu các lệnh bên dưới bằng `.\.venv\Scripts\python.exe`, và `pytest -q` bằng `.\.venv\Scripts\python.exe -m pytest -q`.

| Tệp | Dùng khi |
| --- | --- |
| [requirements.txt](requirements.txt) | Chạy `run_all.py` và `pytest`; đủ để chấm bài |
| [requirements-notebook.txt](requirements-notebook.txt) | Mở và chạy sổ tay |
| [requirements-gpu.txt](requirements-gpu.txt) | Tải mô hình, chạy GPU, và chạy cả 33 kiểm thử cần PyTorch |

## 3. Cách chạy

### Chạy toàn bộ

Sinh lại mọi kết quả; đây là lệnh dùng khi chấm bài:

```bash
python scripts/run_all.py --config config.yaml
```

Chạy kiểm thử:

```bash
pytest -q
```

Lệnh thứ nhất làm lại toàn bộ `results/` từ đầu: quét threshold trên fixture, thí nghiệm nghịch, chấm các tệp dự đoán (mục 6.1), benchmark độ phức tạp và khôi phục weight, phát lại các snapshot GPU đã kiểm SHA-256, [bảng bảy cột](results/ket_qua.csv) và [bảng số cho báo cáo](results/bang_bao_cao.md). Không truy cập mạng; mọi đường dẫn tính từ thư mục gốc. Mọi tham số và hạt giống nằm trong [config.yaml](config.yaml), kể cả mức đúng/sai của từng dự đoán.

### Chạy từng thí nghiệm

Xem danh sách:

```bash
python scripts/run_all.py --config config.yaml --list
```

Chạy một thí nghiệm:

```bash
python scripts/run_all.py --config config.yaml --only threshold_choice
```

Chạy vài thí nghiệm, cách nhau bằng dấu phẩy:

```bash
python scripts/run_all.py --config config.yaml --only blocks,k_rule
```

- `--list` in tên, người phụ trách, thời gian và câu hỏi của từng thí nghiệm. Docstring đầu mỗi tệp ghi đầu vào, đầu ra và lệnh chạy riêng.
- `--only` tự chạy những thí nghiệm đứng trước mà còn thiếu kết quả, rồi ghép lại `ket_qua.csv`. Phần của từng thí nghiệm nằm ở `results/ket_qua/`, trạng thái ở [thi_nghiem.json](results/thi_nghiem.json).
- Nhật ký của lượt chạy ở [nhat_ky_chay.txt](results/nhat_ky_chay.txt): giờ bắt đầu và kết thúc, phiên bản Python và thư viện, seed, SHA-256 của cấu hình, rồi mỗi thí nghiệm một dòng với người phụ trách và số giây. Dòng được ghi ngay khi thí nghiệm xong. Cấu hình đã dùng được chép vào [cau_hinh.yaml](results/cau_hinh.yaml).
- Đổi `config.yaml` thì các phần cũ bị coi là hết hạn, nên không bao giờ trộn số của hai cấu hình.
- Không có `--only` thì luôn làm lại từ đầu.

### Chạy sổ tay Jupyter

Sổ tay [Nhom01_DoAn.ipynb](Nhom01_DoAn.ipynb) tính lại các kết quả chính bằng cách gọi thẳng hàm trong `src/`; mọi bảng dựng từ giá trị hàm vừa trả về, rồi được so với CSV trong `results/`. Trên máy không có GPU, riêng phần mô hình tính PPL và CI từ NLL từng tài liệu của lượt A100 đã lưu.

Cài gói:

```bash
pip install -r requirements-notebook.txt
```

Mở sổ tay rồi chọn *Run All*:

```bash
jupyter lab Nhom01_DoAn.ipynb
```

Hoặc chạy thẳng, kết quả ghi vào `Nhom01_DoAn.nbconvert.ipynb`:

```bash
python -m nbconvert --to notebook --execute Nhom01_DoAn.ipynb
```

### Chạy với seed hoặc dữ liệu khác

Chỉ sửa `config.yaml`, không sửa mã và không chép đè tệp dữ liệu. Ví dụ dưới đây đổi seed và thay cả 21 tile lẫn 21 block weight (layer 0, 13, 27) bằng bộ giữ lại có sẵn trong kho (layer 3, 15, 24):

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

Đổi một dòng `seed` ở đầu tệp là đổi mọi nguồn ngẫu nhiên của phần CPU (các khóa `*_seed` khác được dời theo khi nạp, xem `apply_master_seed` trong [src/core/config.py](src/core/config.py)); chỉ bốn hoán vị `shuffle_seeds` cố định vì thuộc về lượt GPU đã lưu. Đã chạy thử với `seed` 2, 7 và 20261224: mọi phán quyết trên các tệp dự đoán (trừ hai phép bấm giờ E11, E12) và mọi bên thắng trong bảng quyết định giữ nguyên. Các kiểm thử đối chiếu số và câu kết luận trong báo cáo tự bỏ qua khi `seed` khác `report_seed`, vì báo cáo ghi số của bản nộp ([tests/conftest.py](tests/conftest.py)).

Các dòng trong khối trên cần sửa tại chỗ; những khóa khác trong cùng mục giữ nguyên. Sau đó chạy `run_all.py` và `pytest -q` như trên. Đã thử đúng cách này ngày 27/12/2026, từ thư mục không có `results/`: 29/29 thí nghiệm xong trong 663 s (máy đang chạy việc khác cùng lúc), `pytest` 330 qua, 43 bỏ qua, không lỗi. Kết luận chính không đổi: ở INT4, rounding chiếm 68% MSE của MinMax và 89–94% của ba phương án theo group; cả 81 phán quyết của các tệp dự đoán giữ nguyên.

- Để dùng layer bất kỳ, tải checkpoint bằng `python scripts/download_assets.py`, đổi `blocks.layers` và `tiles.layers`, rồi chạy `python scripts/extract_blocks.py --set blocks` và `--set tiles`. Hai lệnh sau ghi lại `data/blocks`, `data/tiles` cùng mã SHA-256 mới.
- Nếu sửa thẳng tệp `.npy` mà không trích lại, phép kiểm toàn vẹn sẽ dừng chương trình với lỗi `Block fixture provenance mismatch`.
- Các lượt GPU (perplexity, NLL) không đổi theo, vì đó là kết quả đã lưu trên toàn mô hình, nên `run_all.py` chỉ phát lại.
- Báo cáo PDF ứng với cấu hình gốc. Các kiểm thử so báo cáo với `results/` tự bỏ qua khi cấu hình khác.

### Chạy trên Kaggle

Cùng sổ tay [Nhom01_DoAn.ipynb](Nhom01_DoAn.ipynb) chạy được trên Kaggle và ở đó đo cả phần mô hình từ checkpoint gốc: tải Qwen3-1.7B-Base và WikiText-2, quantize 196 ma trận bằng bốn phương án INT4, thêm hai biến thể chỉ clipping và chỉ rounding của Group128, rồi đo NLL ở FP32 trên hai GPU T4 ([src/gpu/live.py](src/gpu/live.py)). Các bước:

1. Vào *Create → Notebook → File → Import Notebook* và chọn `Nhom01_DoAn.ipynb`.
2. Chọn *Accelerator: GPU T4 x2* và *Internet: On*.
3. Bấm *Run All*. Sổ tay tự lấy mã từ nhánh `main` của kho này.

Để chạy dưới 15 phút, sổ tay đo 8 tài liệu đầu của tập test (4 nếu chỉ có một GPU) và đặt PPL cạnh lượt A100 tính trên đúng các tài liệu đó. Đầu ra lưu sẵn trong sổ tay là của một lượt như vậy trên hai GPU T4 của Modal, từ thư mục trống: 5,7 phút, và PPL của cả năm cấu hình trùng với lượt A100.

Muốn đo lại đủ 62 tài liệu trên các GPU của máy, cần các gói trong `requirements-gpu.txt`; việc này lâu hơn 15 phút. Tải mô hình và văn bản:

```bash
python scripts/download_assets.py
```

Rồi đo:

```bash
python scripts/run_multi_gpu.py --run-id kaggle-1 --stage full
```

## 4. Thời gian chạy đã đo

| Lệnh | Thời gian | Máy |
| --- | --- | --- |
| `run_all.py` (29 thí nghiệm) | 379–414 s ở bốn lượt 27/12/2026; 177–435 s qua các lượt trước, khi có 27–28 thí nghiệm. Tùy máy bận hay rảnh | Windows 11, Intel Core Ultra 7 155H, Python 3.12 |
| `Nhom01_DoAn.ipynb`, không GPU | 1,4–2,1 phút qua bốn lượt (26/12/2026) | cùng máy |
| `Nhom01_DoAn.ipynb`, hai GPU T4 | 5,7 phút, gồm tải checkpoint và đo mô hình (27/12/2026) | máy chủ Modal, 2 nhân CPU |
| `pytest -q` | 17–65 s; 340 kiểm thử qua, 33 bỏ qua vì cần PyTorch | cùng máy |

Máy còn dưới 1 GB RAM trống thì chậm hơn nhiều: lượt chậm nhất từng gặp là 1.284 s.

`run_all.py` in thời gian tích lũy sau mỗi pha. Trần 15 phút chỉ giữ được khi máy còn RAM trống: đóng ứng dụng khác trước khi chạy. Benchmark chiếm phần lớn thời gian: mỗi cỡ chạy trong một tiến trình riêng, cỡ lớn nhất dùng khoảng 1 GiB RAM. Nếu cần rút ngắn, giảm `analysis.complexity_repeats` hoặc bỏ cỡ lớn trong `analysis.complexity_sizes`, và ghi lại thay đổi khi so sánh kết quả.

<details>
<summary>Cột và tệp nào thay đổi giữa hai lần chạy, và báo cáo lấy số thời gian từ đâu</summary>

Khi so hai lần chạy, bỏ qua cột `thoi_gian_s` và `bo_nho_byte` của `ket_qua.csv`. Các tệp benchmark (`results/tv3/complexity_*.csv`, `beyond_l3_slopes.csv`, `dequant_*.csv`), `matmul_cost.csv`, hai phần `complexity.csv`, `decode.csv` trong `results/ket_qua/` và các hình vẽ từ chúng đo thời gian/bộ nhớ nên thay đổi giữa các lần chạy. Nhật ký `nhat_ky_chay.txt` ghi giờ và số giây nên cũng khác. Mọi tệp còn lại là tất định.

Vì vậy mọi số bấm giờ trong báo cáo lấy từ một lượt đo cố định, [data/saved_runs/timing/timing-20261224-sinq/](data/saved_runs/timing/timing-20261224-sinq/manifest.json) (`analysis.timing_snapshot`). `run_all.py` kiểm SHA-256 rồi phát lại lượt này vào [results/tv3/report_run/](results/tv3/report_run/matmul_cost.csv) và `results/tv3/large/`; số đo của chính lần chạy hiện tại nằm ngay trong `results/tv3/`. Nếu hệ điều hành không báo cỡ L2/L3, `cache_levels.csv` để trống hai cột `cache_bytes` và `crossing_n`, các phép đo khác vẫn chạy.

</details>

`pytest -q` với đúng các gói trong `requirements.txt` bỏ qua 33 kiểm thử của mã GPU, vì chúng cần PyTorch. Muốn chạy đủ thì cài thêm `pip install -r requirements-gpu.txt`; các kiểm thử đó vẫn chạy trên CPU.

### Phần chạy riêng, không nằm trong `run_all.py`

| Tập lệnh | Làm gì | Kết quả đã lưu, nộp kèm | Thời gian |
| --- | --- | --- | --- |
| `python scripts/bench_large.py --config config.yaml` | Benchmark độ phức tạp như trong `run_all.py`, thêm hai cỡ 8.388.608 và 16.777.216 weight (`analysis.complexity_sizes_large`) | [results/tv3/large/](results/tv3/large/complexity_slopes.csv): `complexity_loglog.csv`, `complexity_slopes.csv`, `complexity_summary.csv`, `cache_levels.csv`, `memory_constant.csv` | Lượt đã lưu không ghi thời gian tổng. 440 lần đo trong `complexity_loglog.csv` (4 phương án × 2 pha × 11 cỡ × 5 lần) cộng lại 89,8 s; thời gian thực dài hơn vì còn khởi động tiến trình cho mỗi cỡ, sinh dữ liệu, lượt làm nóng và bootstrap độ dốc |
| `python scripts/save_timing_run.py --config config.yaml` | E11, E12 và mọi số thời gian mà báo cáo trích; `--controls` đo đối chứng chép bộ nhớ, số vòng K của SINQ128 và chi phí khôi phục INT4; `--repeats 3` đo lại phase quantization ở N lớn; `--selection 3` đo phase chọn tham số ở P100 và P99,9 | `data/saved_runs/timing/`, phát lại vào [results/tv3/report_run/](results/tv3/report_run/matmul_cost.csv) [results/tv3/server/](results/tv3/server/doubling.csv) và [results/tv3/repeats/](results/tv3/repeats/repeat_summary.csv) | E11, E12 khoảng 2 phút; `--controls` khoảng 2 phút trên máy chủ; `--repeats 3` 413 s |
| `modal run scripts/run_modal.py::...` (mục 8) | Ma trận perplexity và các lượt E2, quy tắc k, E5/E13 trên GPU | `data/saved_runs/` (kiểm SHA-256, `run_all.py` phát lại) | Giây GPU của từng snapshot: [results/gpu_runs.csv](results/gpu_runs.csv) |

`run_all.py` không gọi `bench_large.py` để giữ dưới 15 phút, chỉ phát lại lượt đã lưu vào `results/tv3/large/` (ghi đè lượt đo mới nếu có); ở cỡ 8M và 16M, RSS đỉnh mỗi tiến trình lên tới 1,06 GiB (`peak_rss_bytes` trong `complexity_summary.csv`). Đo thời gian khi chạy lại (PowerShell, ghi đè `results/tv3/large/`):

```powershell
Measure-Command { .\.venv\Scripts\python.exe scripts/bench_large.py --config config.yaml } | Select-Object TotalSeconds
```

## 5. Thư viện và phiên bản cho phần thuật toán

| Phần | Thư viện |
| --- | --- |
| Round half-even, clip, percentile, tổng float64 trên CPU | NumPy 2.5.4 (`rint`, `clip`, `quantile`) |
| Cùng các phép trên GPU | PyTorch 2.15.0 (`round`, `clamp`, `quantile`), CUDA 13.2 |
| Mô hình, tokenizer | transformers 4.57.6 |
| Đọc/ghi checkpoint đã quantize | safetensors 0.8.0 |
| Hình trong `results/` | matplotlib 3.9.2 |
| Báo cáo và hình trong báo cáo | XeLaTeX, pgfplots |

Phiên bản GPU được ghi trong snapshot và ghim trong [requirements-gpu.txt](requirements-gpu.txt). Phần không lấy từ thư viện, cài trong `src/`: phân rã sai số, cân bằng hàng–cột của SINQ, codec INT4, bootstrap ghép cặp, benchmark và hồi quy log–log.

### Sơ đồ mã trong `src/`

`scripts/run_all.py` đọc tham số rồi gọi `src/pipeline/runner.py`; danh sách thí nghiệm nằm ở `src/pipeline/registry.py`. Mã chia bảy thư mục, xếp thành sáu tầng. Một tệp chỉ được gọi tệp cùng tầng hoặc tầng dưới.

| Tầng | Thư mục | Việc |
| --- | --- | --- |
| 1 | `src/core/` | Nền: cấu hình, đọc ghi tệp, bootstrap, luật chấm |
| 2 | `src/quant/` | Quantization: bốn phương án và phép tách sai số |
| 3 | `src/experiments/` | Thí nghiệm CPU, mỗi tệp một câu hỏi |
| 3 | `src/gpu/` | Thí nghiệm GPU, chạy trên Modal |
| 4 | `src/predictions/` | Chấm dự đoán viết trước khi đo |
| 5 | `src/reporting/` | Dựng `ket_qua.csv`, bảng, dữ liệu hình và dò số của báo cáo |
| 6 | `src/pipeline/` | Danh sách thí nghiệm và cách chạy |

- Để thêm phương án, viết một tệp ở `src/quant/` theo giao diện `strategy.py`, đăng ký trong `strategies.py`, khai người phụ trách trong `config.yaml`.
- Để thêm thí nghiệm, viết một tệp ở `src/experiments/` có hàm `run(config)`, rồi thêm một mục vào `registry.py`.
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
| 2 | [quant/ops.py](src/quant/ops.py) | Chọn bộ phép toán NumPy hay PyTorch theo kiểu của mảng, để mã quantization chỉ viết một lần. |
| 2 | [quant/ops_base.py](src/quant/ops_base.py) | Giao diện chung của hai bộ phép toán quantization: `ops_numpy.py` (CPU) và `ops_torch.py` (GPU). Cả hai tính bằng FP64. |
| 2 | [quant/ops_numpy.py](src/quant/ops_numpy.py) | Bộ phép toán quantization bằng NumPy, dùng cho mọi thí nghiệm CPU. |
| 2 | [quant/ops_torch.py](src/quant/ops_torch.py) | Bộ phép toán quantization bằng PyTorch, dùng trên GPU; kết quả khớp bản NumPy (`tests/test_numerics.py`). |
| 2 | [quant/quantize.py](src/quant/quantize.py) | Uniform quantization (đối xứng và bất đối xứng) và phép tách MSE thành clipping và rounding. |
| 2 | [quant/strategies.py](src/quant/strategies.py) | Danh sách bốn phương án của đồ án, mỗi thành viên một tệp. |
| 2 | [quant/strategy.py](src/quant/strategy.py) | Giao diện chung mà bốn phương án phải theo. |
| 2 | [quant/tv1_minmax.py](src/quant/tv1_minmax.py) | Phương án của ThanhVien1 (Phi Hùng): MinMax, một threshold cho cả ma trận. |
| 2 | [quant/tv2_group128_asym.py](src/quant/tv2_group128_asym.py) | Phương án của ThanhVien2 (Quang Nhật): Group128Asym, mỗi group 128 weight một scale và một zero-point. |
| 2 | [quant/tv3_sinq.py](src/quant/tv3_sinq.py) | Phương án của ThanhVien3 (Phước Hùng): SINQ128, cân bằng hàng và cột rồi mới quantize. |
| 2 | [quant/tv4_group128.py](src/quant/tv4_group128.py) | Phương án của ThanhVien4 (Phúc Tài): Group128, mỗi group 128 weight một scale đối xứng. |
| 3 | [experiments/balance_cost.py](src/experiments/balance_cost.py) | Bước cân bằng của SINQ128 có tốn thời gian tỉ lệ với số vòng K không? |
| 3 | [experiments/block_data.py](src/experiments/block_data.py) | Đọc các bộ weight thật trích từ Qwen, và hàm đã dùng để trích chúng. |
| 3 | [experiments/blocks.py](src/experiments/blocks.py) | Threshold tối ưu của ba phương án không cần đủ cột nằm ở đâu trên 21 block 32 hàng? |
| 3 | [experiments/budget.py](src/experiments/budget.py) | Nếu chỉ còn một phần mười ngân sách GPU thì giữ phép đo nào, bỏ phép đo nào? |
| 3 | [experiments/cache_timing.py](src/experiments/cache_timing.py) | Cache nguội làm quantize chậm đi bao nhiêu (E11), và số token làm phần khôi phục weight giảm thế nào (E12)? |
| 3 | [experiments/complexity.py](src/experiments/complexity.py) | Thời gian và bộ nhớ của bốn phương án tăng theo số weight N với bậc nào? |
| 3 | [experiments/complexity_plots.py](src/experiments/complexity_plots.py) | Hai hình của phép đo độ phức tạp, vẽ lại từ các CSV trong `results/tv3`. |
| 3 | [experiments/copy_control.py](src/experiments/copy_control.py) | Đối chứng: chỉ chép bộ nhớ, không tính toán, thì thời gian có tăng nhanh hơn N không? |
| 3 | [experiments/coverage.py](src/experiments/coverage.py) | CI 95% bootstrap theo tài liệu phủ giá trị đúng bao nhiêu phần trăm? |
| 3 | [experiments/curve_bands.py](src/experiments/curve_bands.py) | Dải P10–P90 của đường cong MSE theo threshold trên nhiều ma trận, và hàm vẽ dải đó (hình chính của báo cáo). |
| 3 | [experiments/decode_cost.py](src/experiments/decode_cost.py) | Khôi phục weight về FP32 và nhân `W @ X` tốn bao nhiêu với từng định dạng lưu? |
| 3 | [experiments/fixture.py](src/experiments/fixture.py) | Trên mẫu `k_proj` thật, threshold nào cho MSE thấp nhất, và clipping hay rounding lớn hơn? |
| 3 | [experiments/group_size.py](src/experiments/group_size.py) | Đổi group size G thì MSE và số bit lưu trữ đổi thế nào, và lưới bất đối xứng có luôn hơn lưới đối xứng không? |
| 3 | [experiments/holdout.py](src/experiments/holdout.py) | Các dự đoán E5–E14 viết trước có đúng trên block giữ lại (layer 3, 15, 24, hàng ở giữa) không? |
| 3 | [experiments/k_rule.py](src/experiments/k_rule.py) | Nếu phạt clipping error nặng hơn đúng bằng mức đo trên mô hình thì threshold nào thắng? |
| 3 | [experiments/outliers.py](src/experiments/outliers.py) | Outlier dày đến đâu thì chia group hết lợi, zero-point giúp gì khi lưới lệch, và lưu FP32 mất bao nhiêu? |
| 3 | [experiments/reversal_controls.py](src/experiments/reversal_controls.py) | Đối chứng của thí nghiệm nghịch: đặc tính nào làm SINQ128 thua, và điểm chuyển nằm ở đâu? |
| 3 | [experiments/rounding_bounds.py](src/experiments/rounding_bounds.py) | Sai số dấu phẩy động có đủ nhỏ để tin đồng nhất thức MSE và bước khôi phục FP32 không? |
| 3 | [experiments/signal.py](src/experiments/signal.py) | Clipping error có làm đầu ra `W·x` co về 0 một cách có hệ thống không, và hai nguồn sai số có cộng dồn không? |
| 3 | [experiments/sinq_balance.py](src/experiments/sinq_balance.py) | Cân bằng hàng và cột làm MSE của weight giảm ở tile nào, và đặc tính nào của tile báo trước điều đó? |
| 3 | [experiments/sinq_reversal.py](src/experiments/sinq_reversal.py) | Thí nghiệm nghịch của TV3: khi nào SINQ128 thua Group128Asym? |
| 3 | [experiments/switch_point.py](src/experiments/switch_point.py) | Group lệch tâm bao nhiêu thì zero-point của Group128Asym đáng 8 bit thêm vào? |
| 3 | [experiments/threshold_choice.py](src/experiments/threshold_choice.py) | Cần chấm bao nhiêu tài liệu thì chọn đúng threshold cho mô hình? |
| 3 | [experiments/tiles.py](src/experiments/tiles.py) | Kết quả chính: MSE của clipping, của rounding và tổng của bốn phương án theo threshold, trên 21 tile đủ hàng của Qwen. |
| 3 | [experiments/timing_models.py](src/experiments/timing_models.py) | Vì sao độ dốc thời gian lệch khỏi 1, và chọn percentile có đúng O(N) không? |
| 3 | [experiments/timing_replay.py](src/experiments/timing_replay.py) | Phát lại các lượt đo thời gian đã lưu (có kiểm SHA-256) mà báo cáo trích số. |
| 3 | [experiments/worked_example.py](src/experiments/worked_example.py) | Cùng một ma trận 4×4, bốn phương án cho ra số nào? |
| 3 | [gpu/checkpoint.py](src/gpu/checkpoint.py) | Tải mô hình và dữ liệu, đọc safetensors, và lưu hoặc khôi phục weight đã quantize. |
| 3 | [gpu/decompose.py](src/gpu/decompose.py) | Riêng clipping, hoặc riêng rounding, làm hại mô hình bao nhiêu? |
| 3 | [gpu/evaluator.py](src/gpu/evaluator.py) | Chấm PPL của mô hình FP32 trên các window trượt; NLL cộng dồn bằng FP64 theo từng tài liệu. |
| 3 | [gpu/formats.py](src/gpu/formats.py) | Mỗi định dạng lưu chạy thật trên GPU thì nhanh và gọn đến đâu? |
| 3 | [gpu/four_methods.py](src/gpu/four_methods.py) | Cả bốn phương án được đo ở cùng bộ threshold, cùng phép tách nguồn và cùng số lưới, ở INT4 và INT8. |
| 3 | [gpu/gpu_holdout.py](src/gpu/gpu_holdout.py) | Phần GPU của `report/du_doan_E5_E14.md`: E5 và E13, đo trong một lượt. |
| 3 | [gpu/grids.py](src/gpu/grids.py) | Thứ hạng của ba phương án có đổi khi lưới đổi một chút không? |
| 3 | [gpu/int4_kernel.py](src/gpu/int4_kernel.py) | INT4 chạy thật trên GPU nhanh và gọn đến đâu, và có cho cùng PPL với cách khôi phục về FP32 không? |
| 3 | [gpu/matrix.py](src/gpu/matrix.py) | Lượt GPU chính trên Modal: quét weight, chấm mô hình và đóng gói bản lưu có SHA-256. |
| 3 | [gpu/live.py](src/gpu/live.py) | Đo bốn phương án trên checkpoint Qwen3-1.7B-Base ngay trong sổ tay `Nhom01_DoAn.ipynb`. |
| 3 | [gpu/multi_gpu.py](src/gpu/multi_gpu.py) | Lượt ma trận PPL của `matrix.py` chia cho nhiều GPU, dùng trên Kaggle T4 x2. Cách tính mọi con số giữ nguyên. |
| 3 | [gpu/output_split.py](src/gpu/output_split.py) | Vì sao SINQ128 có sai số đầu ra thấp hơn Group128Asym dù MSE của weight ở nhiều ma trận cao hơn? |
| 3 | [gpu/scorer.py](src/gpu/scorer.py) | Khung chung của mọi thí nghiệm GPU: nạp mô hình, thay weight ngay trong bộ nhớ rồi chấm lại NLL. |
| 3 | [gpu/sensitivity.py](src/gpu/sensitivity.py) | Vì sao sai số đầu ra nhỏ hơn mà mô hình vẫn tệ hơn? Đo sai số theo hướng mà NLL nhạy. |
| 3 | [gpu/studies.py](src/gpu/studies.py) | Danh sách các thí nghiệm GPU mà `scripts/run_modal.py::study` chạy được. |
| 3 | [gpu/texts.py](src/gpu/texts.py) | Các tập văn bản dùng để chấm mô hình, và nơi đặt chúng trên ổ dữ liệu của Modal. |
| 3 | [gpu/threshold_mechanism.py](src/gpu/threshold_mechanism.py) | Vì sao Group128 INT4 ở P99,9 hại mô hình hơn P100, dù MSE của weight thấp hơn? |
| 3 | [gpu/thresholds.py](src/gpu/thresholds.py) | Chọn threshold trên văn bản khác thì có còn ra P100 không? |
| 3 | [gpu/variants.py](src/gpu/variants.py) | Weight khôi phục của bốn phương án, với threshold, lưới hoặc scale cột do thí nghiệm GPU chỉ định. |
| 4 | [predictions/deployment.py](src/predictions/deployment.py) | INT4 chạy thật có giữ đúng PPL không, và vì sao sai số đầu ra nhỏ hơn mà mô hình vẫn tệ hơn? Phát lại hai lượt GPU, chấm K1–K4, R1–R6. |
| 4 | [predictions/deployment_verdicts.py](src/predictions/deployment_verdicts.py) | Phán quyết K1–K4 và R1–R6 theo đúng các mức bác bỏ ghi trong `report/du_doan_kernel_do_nhay.md` trước khi chạy. |
| 4 | [predictions/early.py](src/predictions/early.py) | Chấm các dự đoán E1–E3 (`report/du_doan_bo_sung.md`) bằng số đo đã có trong `results/`. |
| 4 | [predictions/four_methods.py](src/predictions/four_methods.py) | Bốn phương án ở cùng bộ threshold, cùng phép tách nguồn, cùng số lưới; và mỗi định dạng chạy thật nhanh đến đâu? Chấm M1–M12. |
| 4 | [predictions/four_methods_verdicts.py](src/predictions/four_methods_verdicts.py) | Phán quyết M1–M12 theo đúng các mức bác bỏ ghi trong `report/du_doan_bon_phuong_an.md` trước khi chạy. |
| 4 | [predictions/format_timing.py](src/predictions/format_timing.py) | Năm định dạng chạy thật trên GPU: chất lượng, bộ nhớ, và thời gian qua mọi lượt đo đã lưu. |
| 4 | [predictions/interval_checks.py](src/predictions/interval_checks.py) | CI của từng phép so có phủ đủ 95% không, và có thiếu nguồn dao động nào không? |
| 4 | [predictions/limits.py](src/predictions/limits.py) | Những hạn chế của kết quả chính nặng đến đâu? Phát lại ba thí nghiệm GPU và chấm H1–H9. |
| 4 | [predictions/limits_verdicts.py](src/predictions/limits_verdicts.py) | Phán quyết H1–H9 theo đúng các mức bác bỏ ghi trong `report/du_doan_han_che.md` trước khi chạy. |
| 4 | [predictions/mechanism.py](src/predictions/mechanism.py) | Vì sao P99,9 hại mô hình hơn P100? Phát lại lượt GPU, chấm P1–P7 và thử luật zero-point trên 196 ma trận. |
| 4 | [predictions/score_all.py](src/predictions/score_all.py) | Chấm mọi tệp dự đoán của nhóm bằng số đo đã có trong `results/`. |
| 4 | [predictions/sinq.py](src/predictions/sinq.py) | SINQ128 trên mô hình: sai số đầu ra của 196 ma trận với input thật, và phán quyết S1–S6. |
| 4 | [predictions/week8.py](src/predictions/week8.py) | Chấm các dự đoán tuần 8 về MinMax, Group128Asym và Group128 (`report/du_doan.md`, commit e2e68de, 07/12/2026). |
| 5 | [reporting/labels.py](src/reporting/labels.py) | Tên phương án và khuôn một dòng của `ket_qua.csv`. |
| 5 | [reporting/latex.py](src/reporting/latex.py) | Thân bảng và dữ liệu hình của `report/bao_cao.tex`, sinh từ `results/` bởi `scripts/render_report.py`. |
| 5 | [reporting/latex_charts.py](src/reporting/latex_charts.py) | Dữ liệu của các biểu đồ thay cho bảng số trong `report/bao_cao.tex`: mỗi hàm trả về `{tên tệp .dat: nội dung}`. |
| 5 | [reporting/latex_format.py](src/reporting/latex_format.py) | Cách viết số, khoảng và dòng bảng dùng chung cho mọi bảng LaTeX của báo cáo. |
| 5 | [reporting/latex_four_methods.py](src/reporting/latex_four_methods.py) | Bảng và dữ liệu hình LaTeX của lượt đo bù: bốn phương án ở cùng threshold, cùng phép tách nguồn, cùng tám lưới; năm định dạng chạy thật. |
| 5 | [reporting/paired.py](src/reporting/paired.py) | CI ghép cặp theo tài liệu giữa các cấu hình của những lượt GPU đã lưu. |
| 5 | [reporting/report_tables.py](src/reporting/report_tables.py) | Ghép mọi bảng số của báo cáo thành một tệp Markdown, mỗi bảng có liên kết tới CSV nguồn. |
| 5 | [reporting/result_rows.py](src/reporting/result_rows.py) | Các dòng của `results/ket_qua.csv`: mỗi hàm đổi kết quả của một thí nghiệm thành dòng 7 cột. |
| 5 | [reporting/snapshots.py](src/reporting/snapshots.py) | PPL của mọi cấu hình là bao nhiêu? Phát lại các lượt GPU đã lưu, sau khi kiểm SHA-256. |
| 5 | [reporting/table_format.py](src/reporting/table_format.py) | Hàm định dạng dùng chung cho các bảng Markdown của báo cáo. |
| 5 | [reporting/tables_cost.py](src/reporting/tables_cost.py) | Các bảng chi phí: thời gian, bộ nhớ, khôi phục weight, nhân ma trận và coverage CI. |
| 5 | [reporting/tables_decision.py](src/reporting/tables_decision.py) | Bảng quyết định của báo cáo: đo đặc tính của weight, rồi chọn phương án và threshold. |
| 5 | [reporting/tables_deployment.py](src/reporting/tables_deployment.py) | Các bảng của kernel INT4 thật, độ nhạy theo hướng và phép đo thời gian trên máy chủ. |
| 5 | [reporting/tables_four_methods.py](src/reporting/tables_four_methods.py) | Các bảng của lượt đo bù: threshold, nguồn sai số, tám lưới của cả bốn phương án và các định dạng chạy thật. |
| 5 | [reporting/tables_limits.py](src/reporting/tables_limits.py) | Các bảng của ba thí nghiệm về hạn chế (H1–H9), nghiên cứu chọn threshold và ngân sách. |
| 5 | [reporting/tables_model.py](src/reporting/tables_model.py) | Các bảng đo trên mô hình: sai số đầu ra, threshold, cơ chế P99,9 và từng nguồn sai số. |
| 5 | [reporting/tables_predictions.py](src/reporting/tables_predictions.py) | Các bảng phán quyết: dự đoán, số đo được, đúng hay sai. |
| 5 | [reporting/tables_weight.py](src/reporting/tables_weight.py) | Các bảng đo trên weight: threshold tối ưu, SINQ, điểm đổi của zero-point, group size và cận sai số làm tròn. |
| 5 | [reporting/traceability.py](src/reporting/traceability.py) | Dò nguồn của mọi con số gõ trong báo cáo về đúng ô trong `results/`. |
| 6 | [pipeline/registry.py](src/pipeline/registry.py) | Danh sách mọi thí nghiệm của `run_all.py`, theo đúng thứ tự chạy. |
| 6 | [pipeline/runner.py](src/pipeline/runner.py) | Chạy tất cả hoặc vài thí nghiệm, rồi ghép `results/ket_qua.csv`. |

</details>

## 6. Kết quả chính

Các kết luận dưới đây đo trên Qwen3-1.7B-Base và WikiText-2.

1. Ở INT4, tại threshold có MSE nhỏ nhất, **rounding là nguồn lớn hơn** ở cả bốn phương án, chiếm 65% MSE của MinMax và 90–94% của ba phương án theo group.
2. Cũng ở INT4, **mỗi đơn vị MSE của clipping làm NLL tăng gấp 2,6 đến 22,8 lần** so với rounding. Vì vậy threshold tốt nhất cho mô hình luôn cao hơn threshold tốt nhất cho MSE.
3. **SINQ128 cho mô hình INT4 tốt nhất**, với PPL 12,82 so với 14,15 của phương án đứng thứ hai. MSE của hai phương án gần bằng nhau, nhưng SINQ128 chuyển sai số sang các cột có input nhỏ.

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

Tệp nào cũng gồm cả embedding, phần không quantize. Tệp FP16 và BF16 chứa embedding hai lần, vì phép đổi kiểu tách nó khỏi lớp đầu ra vốn dùng chung; lưu một lần thì còn 3,44 GB. Thời gian suy luận bằng nhau vì weight đã được khôi phục về FP32 trước khi nhân; thời gian khi mỗi định dạng chạy thật ở mục *Chi phí* bên dưới.

### Rounding chiếm phần lớn MSE ở INT4

![Tám ô: hàng trên INT4, hàng dưới INT8, mỗi cột một phương án; đường clipping giảm và đường rounding tăng khi nới threshold](report/latex/hinh/nguong.png)

*Hình kết quả chính: MSE chia cho phương sai σ² của tile, theo threshold. Đường là median, dải mờ là P10–P90 của 21 tile lấy từ checkpoint. Đi sang phải là clip ít dần; vạch đứng là median của threshold tối ưu ([tiles_curve_bands.csv](results/a3/tiles_curve_bands.csv)).*

Median của threshold tối ưu ở INT4 là P98,95 với MinMax, P99,45 với Group128, và P99,5 với Group128Asym và SINQ128. Tại đó rounding chiếm 65% MSE của MinMax và 90–94% của ba phương án theo group. Ở INT8, clipping gần như không giúp ba phương án theo group, vì MSE giảm chưa tới 0,1% so với P100.

### Trên mỗi đơn vị MSE, clipping hại mô hình hơn rounding ở INT4

<img src="report/latex/hinh/tach_nguon.png" width="460" alt="Tỉ số ảnh hưởng của clipping so với rounding trên mỗi đơn vị MSE: ở INT4 cả bốn phương án đều nằm bên phải vạch 1, từ 2,6 tới 22,8 lần">

*Mức tăng NLL trên mỗi đơn vị MSE, clipping chia cho rounding, kèm CI 95% theo tài liệu. Bên phải vạch 1 là clipping hại hơn.*

Ở INT4, tỉ số này là 22,8 với MinMax, 19,3 với SINQ128, 5,1 với Group128 và 2,6 với Group128Asym; khi tính cả dao động do lưới, cả bốn CI vẫn nằm trên 1. Ở INT8 chưa kết luận được, vì dao động do lưới lớn ngang ảnh hưởng của rounding ([four_sources.csv](results/a3/four_sources.csv), [source_ratio_grids.csv](results/a3/source_ratio_grids.csv)). Nguồn có MSE lớn hơn vì vậy chưa chắc làm NLL tăng nhiều hơn. Với MinMax INT4 ở P99,75, rounding chiếm 89,5% MSE, nhưng riêng clipping làm NLL tăng 1,12 còn riêng rounding chỉ 0,42.

### Threshold có MSE nhỏ nhất không tốt nhất cho mô hình

![Tám đồ thị theo threshold, mỗi cột một phương án INT4: MSE thấp nhất ở P99 hoặc P99,5, ΔNLL trên mỗi token thấp nhất ở P99,9 trở lên](report/latex/hinh/mo_hinh_theo_nguong.png)

*Hàng trên là MSE của weight, hàng dưới là ΔNLL của mô hình, INT4.*

Ở cả bốn phương án INT4, MSE nhỏ nhất ở P99–P99,5, còn ΔNLL nhỏ nhất ở P99,9 trở lên ([four_thresholds.csv](results/a3/four_thresholds.csv)). MinMax bắt buộc phải clip; với ba phương án theo group, P100 là lựa chọn an toàn, vì mức tốt nhất chỉ hơn P100 nhiều nhất 0,0032, nhỏ hơn dao động do đổi lưới. Khai triển ΔNLL ≈ ⟨∇L, δ⟩ + ½⟨δ, Fδ⟩, với F là ma trận Fisher, xếp đúng thứ tự cả sáu biến thể INT4 đã thử, kể cả cặp P99,9 và P100 mà MSE xếp ngược, nhưng báo cao hơn thực tế 1,10–1,37 lần ([sensitivity_variants.csv](results/a3/sensitivity_variants.csv)).

### SINQ128 cho mô hình INT4 tốt nhất

<p>
<img src="report/latex/hinh/dau_ra.png" width="47%" alt="Đồ thị phân tán: tỉ số MSE của weight quanh 1, tỉ số sai số đầu ra phần lớn dưới 1">
<img src="report/latex/hinh/phep_chieu.png" width="43%" alt="Phần vị trí giảm sai số đầu ra ở cả bảy projection; phần độ lớn và tương quan gần 0">
</p>

*Trái: SINQ128 chia cho Group128Asym, mỗi chấm là một trong 196 ma trận ([sinq_output.csv](results/a3/sinq_output.csv)). Phải: tách hiệu sai số đầu ra của hai phương án thành ba phần; số âm là SINQ128 thấp hơn ([limits_split_summary.csv](results/a3/limits_split_summary.csv)).*

Ở INT4, ΔNLL/token của SINQ128 trừ Group128Asym là −0,0990 [−0,1057; −0,0921] trên 62 tài liệu ghép cặp ([paired_ci.csv](results/matrix/a3-sinq-20261224/full/paired_ci.csv)). MSE của weight chỉ thấp hơn 1%, nhưng sai số đầu ra với input thật thấp hơn ở 192/196 ma trận, median 24% ([sinq_output_summary.csv](results/a3/sinq_output_summary.csv)). Trên dữ liệu tổng hợp, MSE của SINQ128 so với Group128Asym đổi từ −55% đến +131%, tùy weight lớn nằm ở cột nào ([sinq_reversal.csv](results/a3/sinq_reversal.csv)).

### Thứ hạng khi đổi lưới

![Hai đồ thị ΔNLL của ba phương án theo group trên 8 lưới: ở INT4 ba cụm điểm tách nhau, ở INT8 SINQ128 và Group128Asym chồng lên nhau](report/latex/hinh/nhieu_luoi.png)

Trên 8 lưới ở INT4, SINQ128 có ΔNLL thấp nhất, rồi tới Group128Asym, Group128 và MinMax, đúng ở 64/64 cặp ([four_grid_pairs.csv](results/a3/four_grid_pairs.csv)). Hiệu trung bình SINQ128 − Group128Asym là −0,1134 [−0,1227; −0,1043] khi bốc lại cả lưới lẫn tài liệu. Ở INT8, hiệu này chỉ còn −0,0002 [−0,0011; 0,0006], CI chứa 0, và cả hai vẫn thấp hơn Group128 khoảng 0,002 ([four_grid_noise.csv](results/a3/four_grid_noise.csv)).

### Chi phí

![Ba đồ thị: tổng thời gian và thời gian mỗi weight theo N, thang log, và slope đo được của bốn phương án so với việc chỉ chép mảng](report/latex/hinh/thoi_gian.png)

SINQ128 quantize chậm hơn Group128Asym 4–10 lần, còn thời gian của cả bốn phương án đều tăng gần tuyến tính theo số weight ([complexity_summary.csv](results/tv3/large/complexity_summary.csv), [repeat_summary.csv](results/tv3/repeats/repeat_summary.csv)). Slope log–log lệch khỏi 1 phần lớn do cấp phát mảng và chờ RAM: khớp trên bốn kích thước nhỏ, thời gian chép mảng dự đoán đúng hơn giả thiết “thời gian mỗi weight không đổi” ở 7/8 trường hợp, trừ SINQ128 trên máy chủ ([copy_model.csv](results/tv3/copy_model.csv)).

![Hai đồ thị: MSE theo số bit mỗi weight khi đổi group size, và thời gian của cả mô hình trên GPU so với BF16](report/latex/hinh/nhom_toc_do.png)

Khi mỗi định dạng chạy thật trên GPU, ΔNLL lệch không quá 0,0019 so với cách khôi phục về FP32 ([format_quality.csv](results/a3/format_quality.csv)). INT4 ít bộ nhớ hơn BF16 2,5 lần và sinh token nhanh hơn 2–11%; INT8 ít bộ nhớ hơn 1,7 lần nhưng sinh token chậm hơn 19–25%, vì phải khôi phục weight trước mỗi phép nhân ([format_repeats.csv](results/a3/format_repeats.csv)). Thời gian đọc prompt đổi theo máy chủ nên chưa kết luận được.

### Chọn phương án theo đặc tính của weight

Đọc lần lượt: chia group, zero-point, cân bằng, rồi threshold.

| Khi nào | Chọn | Bằng chứng |
| --- | --- | --- |
| Dưới 62% group có outlier 8σ (68–69% nếu outlier cao 16–24σ) | Chia group | Qwen: nhiều nhất 0,8% group của 21 tile; MSE của MinMax cao hơn Group128 ít nhất 3,9 lần ở 196/196 ma trận |
| Nhiều outlier hơn mức đó | MinMax | Ở 87% group, Group128 chỉ giảm 10% MSE, không bù được 0,25 bit thêm (dữ liệu tổng hợp) |
| Đã chia group, độ lệch tâm d ≥ 0,04 ở INT8 hoặc d ≥ 0,01 ở INT4 | Group128Asym | MSE thấp hơn Group128 ở 196/196 ma trận, cả hai mức bit |
| Đã chia group, d nhỏ hơn mức đó | Group128 | Ép d = 0: zero-point chỉ bù được chi phí ở 0/21 block INT8 và 13/21 block INT4 |
| INT4, đo được sai số đầu ra và SINQ128 thấp hơn (ρ_v < 1) | SINQ128 | PPL 12,82 so với 14,15; sai số đầu ra thấp hơn ở 192/196 ma trận |
| INT4, cột có weight lớn nhận input lớn (ρ_v > 1) | Group128Asym | SINQ128 kém hơn ở 17/21 tile khi đặt input như vậy |
| INT8, đã có zero-point | Group128Asym, không cần cân bằng | Hiệu ΔNLL với SINQ128 qua tám lưới có CI chứa 0 |
| Có chia group, chọn threshold | P100 | P99,95 đã làm ΔNLL của Group128 INT4 cao hơn 0,029 |
| INT4, buộc dùng một step size cho cả ma trận | MinMax, P99,9 | PPL 76,4 so với 1,6·10⁷ ở P100; vẫn rất cao |

Bảng đầy đủ kèm chi phí và rủi ro ở mục 6.1 của [báo cáo](report/Nhom01_BaoCao.pdf).

![Bốn đồ thị: SINQ128 thắng khi độ lệch chuẩn các cột chênh nhau, thua khi đỉnh nằm ở cột có σ nhỏ nhưng vẫn thắng khi đỉnh nằm ở cột có σ lớn; zero-point hết đáng dùng khi độ lệch tâm d nhỏ hơn khoảng 0,04; Group128 hết đáng dùng khi khoảng 62% group trở lên có outlier 8σ](report/latex/hinh/nghich.png)

Hình trên là thí nghiệm nghịch, trong đó từng đặc tính của dữ liệu được đổi cho tới khi phương án thắng thay đổi, rồi so với công thức dự báo ([sinq_reversal.csv](results/a3/sinq_reversal.csv), [reversal_controls.csv](results/a3/reversal_controls.csv), [switch_summary.csv](results/a3/switch_summary.csv), [outlier_reversal_summary.csv](results/a3/outlier_reversal_summary.csv)). Với zero-point ở INT8, công thức dự báo điểm chuyển d = 0,040, còn số đo đổi giữa 0,04 và 0,05. Cả 196 ma trận của mô hình đều nằm trên điểm này ([tensor_decision.csv](results/a3/tensor_decision.csv)).

### Dò một con số về nguồn

1. Mỗi bảng và hình trong báo cáo có dòng *Nguồn* trỏ tới tệp CSV trong `results/`.
2. Mỗi con số trong lời văn có một dòng ở [report/nguon_so.csv](report/nguon_so.csv): mục, số in ra, tệp, cột, điều kiện lọc và phép đổi đơn vị. [tests/test_traceability.py](tests/test_traceability.py) tính lại từng dòng và báo lỗi nếu lệch.
   Số nguyên có danh sách riêng ở [report/nguon_so_nguyen.csv](report/nguon_so_nguyen.csv): mọi số từ ba chữ số trở lên, và các số đo ngắn hơn. Tham số như group size hay số lượt bootstrap đọc từ [results/cau_hinh.yaml](results/cau_hinh.yaml).
3. Mỗi dòng của [ket_qua.csv](results/ket_qua.csv) ghi người phụ trách và thước đo ở cột `ghi_chu`.
4. Số đo trên GPU đọc từ bản lưu trong `data/saved_runs/`; `run_all.py` kiểm SHA-256 trước khi dùng.

### 6.1 Các tệp dự đoán

Tám bộ dưới đây có 81 dự đoán về bốn phương án MinMax, Group128, Group128Asym và SINQ128: 57 đúng, 22 sai, 2 không kết luận được.

Mười ba dự đoán đã được rút khỏi các bộ này:

- Mười dự đoán nói về hai phương án nhóm đã thay ngày 24/12/2026 (ACIQ-Laplace và threshold histogram có hệ số λ). Trước khi rút, bảy dự đoán đã chấm đúng (E16, E17, hai hàng E2, ba dự đoán λ) và **ba đã chấm sai** (E4, E15, dự đoán TV2 của tuần 8). Mã, số đo và phán quyết của chúng nằm ở commit [`a4a9573`](https://github.com/hdmathacp2006/Clipping-or-Rounding-Decomposing-Weight-Quantization-Error-in-a-1.7B-Language-Model/tree/a4a9573).
- Ba dự đoán H10–H12 cần mô hình và văn bản khác; cả ba đã chấm đúng, ở commit [`5128568`](https://github.com/hdmathacp2006/Clipping-or-Rounding-Decomposing-Weight-Quantization-Error-in-a-1.7B-Language-Model/tree/5128568).

| Tệp | Nội dung | Có commit trước lượt đo? | Chấm ở |
| --- | --- | --- | --- |
| [du_doan.md](report/du_doan.md) | Dự đoán nộp tuần 8, giữ nguyên bản đã nộp (commit `e2e68de`, 07/12/2026) vì đề không cho sửa. Chỉ chấm ba dự đoán về phương án đang dùng: TV1, TV3, TV4 | Không chứng thực được: commit cùng đợt với kết quả (07/12, 00:55) | [week8_verdicts.csv](results/a3/week8_verdicts.csv): đúng 3/3 |
| [du_doan_bo_sung.md](report/du_doan_bo_sung.md) | E1–E3 | Có | [e1_e3_verdicts.csv](results/a3/e1_e3_verdicts.csv): đúng 17/20 |
| [du_doan_E5_E14.md](report/du_doan_E5_E14.md) | E5–E14 trên block giữ lại | Không | [holdout_verdicts.csv](results/a3/holdout/holdout_verdicts.csv), [timing_verdicts.csv](results/tv3/report_run/timing_verdicts.csv): đúng 4, sai 4, E11 và E12 không kết luận |
| [du_doan_sinq.md](report/du_doan_sinq.md) | S1–S6 về SINQ128 | Có, commit `8d3d0a4` trước mọi phép đo SINQ128 | [sinq_verdicts.csv](results/a3/sinq_verdicts.csv): S1–S5 đúng, S6 sai |
| [du_doan_han_che.md](report/du_doan_han_che.md) | H1–H9 về hạn chế: vì sao SINQ128 tốt hơn, lưới khác, threshold | Có, commit `924e4ed` trước cả lượt chạy thử | [limits_verdicts.csv](results/a3/limits_verdicts.csv): đúng 7/9; H8, H9 sai |
| [du_doan_kernel_do_nhay.md](report/du_doan_kernel_do_nhay.md) | K1–K4 về INT4 chạy thật trên GPU, R1–R6 về hướng nhạy của NLL | Có, commit `c23e739` trước cả lượt chạy thử | [deployment_verdicts.csv](results/a3/deployment_verdicts.csv): đúng 6/10; K2, K3, K4, R5 sai |
| [du_doan_bon_phuong_an.md](report/du_doan_bon_phuong_an.md) | M1–M12: cả bốn phương án ở cùng threshold, cùng phép tách nguồn, cùng lưới; năm định dạng chạy thật | Có, commit `9097267` trước cả lượt chạy thử | [four_methods_verdicts.csv](results/a3/four_methods_verdicts.csv): đúng 8, sai M4, M6, M8, M9 |
| [giao_thuc_P999.md](report/giao_thuc_P999.md) | P1–P7 và Q1–Q4 về P99,9 | Có, trước lượt đầy đủ; lượt chạy thử chạy trước commit vài phút (ghi trong tệp) | [mechanism_verdicts.csv](results/a3/mechanism_verdicts.csv): đúng 7/11 |

<details>
<summary>Chi tiết E5–E14: nội dung, người phụ trách và tệp kết quả</summary>

E5–E14 đo trên [data/blocks_holdout/](data/blocks_holdout/README.md): 21 block từ layer 3, 15, 24, lấy 32 hàng giữa của ma trận. Mã: [src/experiments/holdout.py](src/experiments/holdout.py) (CPU) và [src/gpu/gpu_holdout.py](src/gpu/gpu_holdout.py) (GPU).

| Dự đoán | Nội dung | Phụ trách | Chạy ở đâu | Kết quả |
| --- | --- | --- | --- | --- |
| E8 | Nguồn sai số tại cực tiểu, Group128 INT4 | TV1 | CPU | [e8_round_share.csv](results/a3/holdout/e8_round_share.csv), [hình](results/a3/holdout/e8_threshold_curves.png) |
| E9 | Lợi thế Asym theo độ lệch tâm của group, INT8 | TV3 | CPU | [e9_skew.csv](results/a3/holdout/e9_skew.csv) |
| E14 | Hai percentile mới sát P100 | TV2 | CPU | [e14_extra_points.csv](results/a3/holdout/e14_extra_points.csv) |
| E6 | Hạng tương tác với input có hướng ưu tiên | TV2 | CPU | [e6_cross_term.csv](results/a3/holdout/e6_cross_term.csv) |
| E7 | Cận của phép khôi phục weight ở FP32 trên ca kiểm mới | TV1 | CPU | [e7_dequant_bound.csv](results/a3/holdout/e7_dequant_bound.csv) |
| E10 | Coverage của bootstrap theo cụm | TV3 | CPU | [e10_cluster_coverage.csv](results/a3/holdout/e10_cluster_coverage.csv) |
| E11 | Cache ấm và nguội | TV3, TV1 | CPU, bấm giờ, phát lại | [e11_cache.csv](results/tv3/report_run/e11_cache.csv), [e11_cache_raw.csv](results/tv3/report_run/e11_cache_raw.csv) |
| E12 | Tỉ phần thời gian khôi phục weight theo số token | TV4, TV3 | CPU, bấm giờ, phát lại | [e12_decode_share.csv](results/tv3/report_run/e12_decode_share.csv) |
| E5 | k theo threshold, Group128 INT4 | TV4 | GPU (Modal) | snapshot `data/saved_runs/holdout_gpu/holdout-20261214/full/` |
| E13 | L2 logits trên 8 vị trí cuối so với mọi vị trí | TV1, TV3 | GPU (Modal) | snapshot `data/saved_runs/holdout_gpu/holdout-20261214/full/` |

E11 và E12 là phép bấm giờ mất khoảng 2 phút, nên nằm trong `scripts/save_timing_run.py`; `run_all.py` phát lại lượt đã lưu. Mỗi phép lặp 3 vòng và chỉ nhận đúng/sai khi cả 3 vòng cùng kết luận. Luật này được thêm sau khi thấy hai lần chạy bất đồng, không ghi trong tệp dự đoán. Cả hai đổi phán quyết giữa bảy lượt đã lưu nên coi là không kết luận được ([timing_verdicts_all_runs.csv](results/tv3/report_run/timing_verdicts_all_runs.csv)).

</details>

## 7. Hạn chế đã biết

- Ở INT8 chưa phân được SINQ128 với Group128Asym: hiệu ΔNLL trên 8 lưới là −0,0002 [−0,0011; 0,0006], CI chứa 0.
- Một mô hình (Qwen3-1.7B-Base) và một tập văn bản (WikiText-2), giữ cố định theo nguyên tắc của đề. Con số ΔNLL không suy ra được cho mô hình hay văn bản khác.
- Khai triển bậc hai xếp hạng đúng sáu biến thể nhưng báo cao hơn thực tế 1,10–1,37 lần, vì sai số INT4 quá lớn cho một khai triển quanh weight gốc.
- CI 95% theo tài liệu hơi hẹp: mô phỏng từ dữ liệu thật cho coverage 93,4% [91,7; 94,8] với 62 tài liệu, và 91,3–93,8% trên sáu phép so của báo cáo ([coverage.csv](results/tv3/coverage.csv), [coverage_pairs.csv](results/tv3/coverage_pairs.csv)). CI này giả định các tài liệu độc lập; phép kiểm chỉ loại được phụ thuộc giữa các tài liệu đứng liền nhau ([document_order.csv](results/tv3/document_order.csv)). Nó cũng không tính dao động do lưới; khoảng tính cả hai nguồn nằm ở [two_sources.csv](results/a3/two_sources.csv).
- Mỗi block giữ hàng chứa weight lớn nhất của ma trận nên hơi thiên về đuôi.
- Tốc độ INT4 mới đo với một phép nhân có sẵn của PyTorch, trên A100, batch 1. Phép nhân khác hoặc GPU khác có thể cho tỉ lệ khác.

## 8. Báo cáo, dữ liệu và nộp bài

- [Báo cáo PDF](report/Nhom01_BaoCao.pdf), [nguồn LaTeX](report/bao_cao.tex), [dự đoán tuần 8](report/du_doan.md), nguồn từng số trong báo cáo ([số thập phân, phần trăm, số đếm](report/nguon_so.csv); [số nguyên](report/nguon_so_nguyen.csv)), [phân công](report/phan_cong.md).
- Tệp trong `data/saved_runs/` giữ nguyên byte để kiểm SHA-256 (`.gitattributes` tắt chuyển dòng). [Nguồn và giấy phép dữ liệu](data/SOURCE_AND_LICENSE.md).

### Đóng gói bài nộp

```bash
python scripts/package_submission.py
```

Lệnh này kiểm lại mọi manifest SHA-256, chạy `pytest -q`, rồi tạo `01_A3.zip` cạnh thư mục repo với gốc `doan-A3-01/`. Tệp nén bỏ `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/assets/`, `data/runs/`, mọi `*.log` và thư mục ẩn; nếu thiếu tệp của E5–E14 (`data/blocks_holdout/`, `src/experiments/holdout.py`, `src/gpu/gpu_holdout.py`, kiểm thử) hoặc vượt 100 MB thì dừng.

### Dựng lại báo cáo PDF

```bash
python scripts/render_report.py
```

Phần này tách khỏi phần tái lập CPU và cần XeLaTeX của TeX Live hoặc MiKTeX. Lệnh sinh thân bảng và dữ liệu hình từ `results/` vào [report/latex/](report/latex/dinh_dang.tex), vẽ các hình (PDF cho báo cáo, PNG cho README này nếu máy có `pdftocairo`), rồi biên dịch `report/Nhom01_BaoCao.pdf`. Thêm `--data-only` để chỉ sinh bảng và dữ liệu, `--keep-figures` để dùng lại hình cũ.

### Chạy lại ma trận GPU trên Modal

Chấm bài không cần phần này: `run_all.py` phát lại các lượt GPU đã lưu. Các lệnh dưới đây chạy từ thư mục gốc, sau khi đã tạo `.venv` theo [mục 2](#2-cách-cài); mỗi khối là một lệnh.

1. Cài Modal, đúng phiên bản của các lượt đã lưu:

```powershell
.\.venv\Scripts\python.exe -m pip install modal==1.7.0
```

2. Đăng nhập; lệnh này mở trình duyệt:

```powershell
.\.venv\Scripts\python.exe -m modal setup
```

3. Tải mô hình và văn bản đúng phiên bản lên Modal, một lần, chỉ dùng CPU:

```powershell
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::prepare'
```

4. Chạy thử trên vài tài liệu:

```powershell
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::study' --name matrix --run-id ten-luot --stage pilot
```

5. Chạy đủ 62 tài liệu. Bước này tính tiền GPU: lượt `matrix` đã lưu tốn 1.573 giây trên một A100 80 GB, các lượt khác ở [gpu_runs.csv](results/gpu_runs.csv):

```powershell
.\.venv\Scripts\python.exe -m modal run 'scripts/run_modal.py::study' --name matrix --run-id ten-luot --stage full
```

Kết quả ghi vào `data/saved_runs/`; `run_all.py` đọc cả lượt `matrix` mới rồi ghi bảng vào `results/matrix/`. Để chạy thí nghiệm khác, đổi `--name` theo bảng dưới; mỗi lượt cần một `--run-id` mới. Thêm `--fetch` vào lệnh ở bước 5 để chỉ tải lại lượt đã chạy, không dùng GPU; lượt bị ngắt thì tải các phần đã xong.

| `--name` | Câu hỏi |
| --- | --- |
| `matrix` | PPL của FP32, FP16, BF16 và bốn phương án ở INT4, INT8 |
| `decompose` | Riêng clipping, riêng rounding làm hại bao nhiêu (danh sách ở `decompose_run` của `config.yaml`) |
| `holdout` | E5 và E13 |
| `mechanism`, `mechanism_local`, `mechanism_layers` | Vì sao P99,9 tệ hơn P100; theo `down_proj` của từng layer; sai số đầu ra của 196 ma trận |
| `output_split` | Vì sao SINQ128 có sai số đầu ra thấp hơn: độ lớn, vị trí hay tương quan |
| `grids` | Thứ hạng có đổi khi lưới đổi một chút không |
| `thresholds` | Chọn threshold trên tập validation rồi xác nhận trên tập test |
| `four_methods` | Cả bốn phương án ở cùng bộ threshold, cùng phép tách nguồn, cùng tám lưới, ở INT4 và INT8 |
| `formats` | FP32, FP16, BF16, INT8 và INT4 chạy thật: PPL, bộ nhớ và thời gian |
| `int4_kernel` | INT4 chạy thật trên GPU: có giữ PPL, có nhanh hơn, có gọn hơn không |
| `sensitivity` | Sai số nằm theo hướng nào thì NLL nhạy: gradient và ma trận Fisher |

Ma trận dùng cùng checkpoint, tài liệu và window cho FP32, FP16, BF16 và bốn phương án ở INT4/INT8; mỗi lượt ghi GPU, phiên bản gói, kích thước tệp và thời gian khôi phục. Lô chấm là 64 window, riêng ba phần lưới INT8 của Group128, Group128Asym và SINQ128 là 256; mỗi phần tự dừng nếu NLL FP32 của một tài liệu lệch lượt đã lưu quá 10⁻⁶ (đo được: 1,1·10⁻⁸). Thử lại phần thiếu của một lượt bị ngắt bằng `--only <phần>,<phần>`.

### Tải mô hình và trích lại weight

Các block liền kề trong `data/blocks/` được trích một lần từ checkpoint đã ghim ([nguồn và cách trích](data/blocks/README.md)). Mô hình và văn bản gốc không nộp kèm; `run_all.py` không cần các tệp này. Cài gói để tải:

```bash
pip install -r requirements-gpu.txt
```

Tải Qwen3-1.7B-Base và WikiText-2 (khoảng 3,4 GB), rồi so số byte và SHA-256 với [data/tai_ve.json](data/tai_ve.json):

```bash
python scripts/download_assets.py
```

Thêm `--extra` để tải WikiText-2 validation (chỉ dùng để chọn threshold), `--verify-only` để chỉ kiểm tệp đã có. Trích lại các block:

```bash
python scripts/extract_blocks.py --checkpoint data/assets/model/model.safetensors
```

Các bộ khác trích từ cùng checkpoint, chọn bằng `--set`:

| `--set` | Bộ weight |
| --- | --- |
| `blocks` (mặc định) | Block chính, layer 0, 13, 27 |
| `blocks_holdout` | Block giữ lại cho E5–E14 ([cách chọn hàng](data/blocks_holdout/README.md)) |
| `tiles`, `tiles_holdout` | Tile đủ hàng ([cách chọn cột](data/tiles/README.md)) |
