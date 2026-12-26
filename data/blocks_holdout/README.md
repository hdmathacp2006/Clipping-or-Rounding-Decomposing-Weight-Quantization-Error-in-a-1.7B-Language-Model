# Khối trọng số giữ lại cho E5–E14 (data/blocks_holdout)

**Nguồn.** Cùng checkpoint Qwen3-1.7B-Base @ ea980cb với [data/blocks](../blocks/README.md), giấy phép Apache-2.0 ([LICENSE](LICENSE)).

**Nội dung.** 21 khối: lớp 3, 15, 24 × 7 phép chiếu. Mỗi khối gồm 32 hàng liên tiếp bắt đầu từ hàng ⌊(H − 32)/2⌋ của tensor có H hàng, đúng giao thức trong [report/du_doan_E5_E14.md](../../report/du_doan_E5_E14.md). Khác với `data/blocks`, khối không được chọn quanh trọng số lớn nhất, nên không thiên về đuôi.

**Chốt trước khi đo.** `parent.json` (SHA-256 của `blocks_bf16.npy`, hàng đầu từng khối) được ghi lúc trích, trước mọi phép đo trên tập này. `src/experiments/block_data.py` kiểm SHA-256 mỗi lần đọc.

**Cách trích lại.** `python scripts/extract_blocks.py --set blocks_holdout` (cần `data/assets/model/model.safetensors`).
