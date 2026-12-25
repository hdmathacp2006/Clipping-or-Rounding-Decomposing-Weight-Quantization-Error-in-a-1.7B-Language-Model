# Phán quyết đã đóng băng (data/lich_su)

Phương án ACIQ-Laplace của ThanhVien2 đã bị thay ngày 24/12/2026 và mã của nó đã bị xóa. Các dự đoán cần ACIQ vì thế không chạy lại được. Kết quả của chúng, gồm cả những dự đoán sai, được giữ ở [phan_quyet_cu.csv](phan_quyet_cu.csv), chép nguyên từ `results/` của commit `2e5ea0a` (cột `source` ghi tệp gốc). Muốn tính lại: `git checkout 2e5ea0a`, rồi `python scripts/run_all.py --config config.yaml`.

`manifest.json` ghi SHA-256; [src/core/history.py](../../src/core/history.py) kiểm trước khi đọc. Tệp dự đoán gốc ([du_doan.md](../../report/du_doan.md), [du_doan_bo_sung.md](../../report/du_doan_bo_sung.md), [du_doan_E4_E17.md](../../report/du_doan_E4_E17.md)) không sửa.

## Ba dự đoán đã rút: H10, H11, H12

Ngày 25/12/2026 nhóm rút ba dự đoán H10–H12 trong [du_doan_han_che.md](../../report/du_doan_han_che.md), vì chúng cần một mô hình khác và một tập văn bản khác, trong khi đề cố định mô hình và dữ liệu cho mọi chế độ. Khi rút, cả ba đều đã chấm là **đúng**, nên việc rút không giấu dự đoán sai nào. Tệp dự đoán giữ nguyên; bản lưu GPU và phán quyết cũ còn ở commit `5128568` (`data/saved_runs/generalize`, `results/a3/limits_verdicts.csv`).
