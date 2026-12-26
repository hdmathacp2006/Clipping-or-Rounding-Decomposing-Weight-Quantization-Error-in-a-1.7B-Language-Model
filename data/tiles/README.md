# Mảnh cột đủ mọi hàng (data/tiles)

**Nguồn.** Checkpoint Qwen3-1.7B-Base @ ea980cb, giấy phép Apache-2.0 ([LICENSE](LICENSE)).

**Nội dung.** 21 mảnh: lớp 0, 13, 27 × 7 phép chiếu. Mỗi mảnh gồm **mọi hàng** của 128 cột liền nhau, bắt đầu ở bội của 128, và chứa trọng số có trị tuyệt đối lớn nhất của ma trận. Một mảnh vì vậy là 128 cột × N nhóm 128 đúng như nhóm của các phương án theo nhóm trên ma trận đầy đủ.

**Vì sao không dùng [data/blocks](../blocks/README.md).** SINQ128 cần độ lệch chuẩn của cột trên mọi hàng. Trên 32 hàng, độ lệch chuẩn đó dao động ngẫu nhiên và cân bằng sẽ khớp theo nhiễu.

**Kiểm tra.** `parent.json` ghi SHA-256 của `blocks_bf16.npy`, của checkpoint và của từng ma trận; `src/experiments/block_data.py` kiểm mỗi lần đọc.

**Cách trích lại.** `python scripts/extract_blocks.py --set tiles` (cần `data/assets/model/model.safetensors`), hoặc `modal run scripts/run_modal.py::tiles` (CPU).
