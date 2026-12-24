# Mảnh cột giữ lại cho dự đoán S1–S6 (data/tiles_holdout)

**Nguồn.** Cùng checkpoint Qwen3-1.7B-Base @ ea980cb với [data/tiles](../tiles/README.md), giấy phép Apache-2.0 ([LICENSE](LICENSE)).

**Nội dung.** 21 mảnh N × 128: lớp 3, 15, 24 × 7 phép chiếu, lấy 128 cột ở giữa ma trận, nên không thiên về đuôi như `data/tiles`. Lớp và vị trí được ghi trong [report/du_doan_sinq.md](../../report/du_doan_sinq.md) trước khi trích.

**Cách trích lại.** `python scripts/extract_blocks.py --set tiles_holdout` (cần `data/assets/model/model.safetensors`).
