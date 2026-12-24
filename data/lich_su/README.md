# Phán quyết đã đóng băng (data/lich_su)

Phương án ACIQ-Laplace của ThanhVien2 đã bị thay ngày 24/12/2026 và mã của nó đã bị xóa. Các dự đoán cần ACIQ vì thế không chạy lại được. Kết quả của chúng, gồm cả những dự đoán sai, được giữ ở [phan_quyet_cu.csv](phan_quyet_cu.csv), chép nguyên từ `results/` của commit `2e5ea0a` (cột `source` ghi tệp gốc). Muốn tính lại: `git checkout 2e5ea0a`, rồi `python scripts/run_all.py --config config.yaml`.

`manifest.json` ghi SHA-256; [src/history.py](../../src/history.py) kiểm trước khi đọc. Tệp dự đoán gốc ([du_doan.md](../../report/du_doan.md), [du_doan_bo_sung.md](../../report/du_doan_bo_sung.md), [du_doan_E4_E17.md](../../report/du_doan_E4_E17.md)) không sửa.
