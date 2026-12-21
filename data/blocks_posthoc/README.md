# Khối trọng số kiểm tra luật hậu nghiệm (data/blocks_posthoc)

**Nguồn.** Cùng checkpoint Qwen3-1.7B-Base @ ea980cb với [data/blocks](../blocks/README.md), giấy phép Apache-2.0 ([LICENSE](LICENSE)).

**Nội dung.** 21 khối: lớp 7, 19, 26 × 7 phép chiếu, chưa dùng ở `data/blocks` (0, 13, 27), `data/blocks_holdout` (3, 15, 24) hay `data/tv3` (lớp 0). Mỗi khối gồm 32 hàng liên tiếp bắt đầu từ hàng ⌊(H − 32)/2⌋, cùng quy ước với [data/blocks_holdout](../blocks_holdout/README.md).

**Mục đích.** Kiểm luật chọn phương án **hậu nghiệm** (`a3.posthoc_rule` trong `config.yaml`): luật và ngưỡng rút ra sau khi xem 42 khối của hai tập kia, rồi mới trích và đo tập này. `src/blocks.py` kiểm SHA-256 mỗi lần đọc.

**Cách trích lại.** `python scripts/extract_blocks.py --set blocks_posthoc --checkpoint <đường dẫn model.safetensors>`.
