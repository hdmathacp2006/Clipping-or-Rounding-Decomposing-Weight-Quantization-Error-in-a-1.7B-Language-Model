# Nguồn và giấy phép

* [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1), Apache-2.0. Cách lấy mẫu, checksum và giấy phép ở [tv3/](tv3/README.md).
* Khối trọng số trích từ cùng checkpoint @ ea980cb, Apache-2.0, mỗi thư mục kèm bản `LICENSE` và `parent.json` (SHA-256 của `blocks_bf16.npy`, hàng đầu từng khối):
  * [blocks/](blocks/README.md): 21 khối quanh trọng số lớn nhất của lớp 0, 13, 27, dùng cho các nghiên cứu khối. Trích lại: `python scripts/extract_blocks.py --checkpoint data/assets/model/model.safetensors`.
  * [blocks_holdout/](blocks_holdout/README.md): 21 khối giữ lại cho dự đoán E4–E17, lớp 3, 15, 24, 32 hàng giữa tensor; `parent.json` chốt trước mọi phép đo trên tập này. Trích lại: `python scripts/extract_blocks.py --set blocks_holdout`.
  * [tiles/](tiles/README.md) và [tiles_holdout/](tiles_holdout/README.md): 21 + 21 mảnh gồm mọi hàng của 128 cột liền nhau (lớp 0, 13, 27 và lớp 3, 15, 24), dùng cho kết quả chính và SINQ128. Trích lại: `python scripts/extract_blocks.py --set tiles` và `--set tiles_holdout`.
* [lich_su/](lich_su/README.md): phán quyết của các dự đoán cần phương án đã bỏ, chép từ `results/` ở commit `2e5ea0a`.
* [WikiText-2 raw, tập test và validation](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3), bài viết từ Wikipedia theo CC BY-SA và GFDL.
* [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71), Apache-2.0: mô hình thứ hai, chỉ để kiểm thứ hạng có giữ nguyên không.
* [C4 tiếng Anh, một tệp validation](https://huggingface.co/datasets/allenai/c4/tree/1588ec454efa1a09f29cd18ddd04fe05fc8653a2), ODC-BY: văn bản thứ hai, dùng 638 trang đầu.
* Các mô hình và văn bản trên không nộp kèm vì quá lớn. Tải bằng `python scripts/download_assets.py --extra`; phiên bản, số byte và SHA-256 của từng tệp ở [tai_ve.json](tai_ve.json).
* [Snapshot qwen1p7b-b2 và cấu hình tại thời điểm chạy](https://github.com/hdmathacp2006/Clipping-or-Rounding-Decomposing-Weight-Quantization-Error-in-a-1.7B-Language-Model/tree/dabfe642810f448d95cb187d188e63bb564c7daf). CPU kiểm inventory trước khi dùng số liệu. Snapshot chỉ dùng làm số liệu lưu trữ và đối chiếu; cặp INT4 mới có run ID riêng.
