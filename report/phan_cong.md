# Tuyên bố phân công · Nhóm 01 · A3

| Thành viên | Phương án số học | Phần việc phụ trách | Mục báo cáo |
|---|---|---|---|
| Phi Hùng (TV1) | **MinMax** ([mã](../src/quant/tv1_minmax.py)) | Lưu FP16/BF16, đối chứng MSE, cận sai số của phép tách, cận khôi phục FP32, hình chính trên 21 mảnh, độ nhạy của NLL theo hướng sai số, đối chiếu dự đoán, ghép kết quả chung | §1, §2.1–2.2, §3.1–3.2, §3.6, §8 |
| Quang Nhật (TV2) | **Group128Asym** ([mã](../src/quant/tv2_group128_asym.py)) | Độ lệch tâm và điểm đổi của zero-point, tương quan giữa sai số và tín hiệu, tác hại của từng nguồn, chạy GPU trên Modal, dựng PDF | §2.4, §3.4, §5.1, §5.3 |
| Phước Hùng (TV3) | **SINQ128** ([mã](../src/quant/tv3_sinq.py)) | Thí nghiệm nghịch theo cột, CI cấp mô hình và độ phủ, đo thời gian và bộ nhớ, đổi lưới, mô hình và văn bản, kiểm chạy từ bản sạch | §2.5–2.6, §3.3, §3.7, §4.1–4.2, §5.4, §7 |
| Phúc Tài (TV4) | **Group128** ([mã](../src/quant/tv4_group128.py)) | Mật độ ngoại lai, codec INT4/INT8 và chi phí giải lượng tử, chọn ngưỡng cho mô hình, kernel INT4 trên GPU, cỡ nhóm, bảng quyết định, đóng gói | §2.3, §3.5, §4.3–4.5, §5.2, §6 |

`ThanhVien1`–`ThanhVien4` trong cột `ghi_chu` của [ket_qua.csv](../results/ket_qua.csv) là TV1–TV4. Mỗi người chịu trách nhiệm chạy lại, đối chiếu và giải thích phần của mình khi bảo vệ. Duyệt chéo: TV3 duyệt TV1, TV4 duyệt TV2, TV1 duyệt TV3, TV2 duyệt TV4.

**Đổi phương án ngày 24/12/2026.** SINQ128 thay cho ACIQ-Laplace. Quang Nhật nhận Group128Asym, trước do Phước Hùng phụ trách; Phước Hùng nhận SINQ128. Các tệp dự đoán cũ giữ nguyên tên người đã ghi; phán quyết cần ACIQ nằm ở [data/lich_su](../data/lich_su/README.md).

**Người ghi dự đoán.** Tuần 8: mỗi người một dự đoán về phương án của mình ([du_doan.md](du_doan.md)). E4–E17 ([tệp dự đoán](du_doan_E4_E17.md), [phán quyết](../results/a3/holdout/holdout_verdicts.csv)): TV1 ghi E7, E8, E15, E13 và E11 (cùng TV3), E17 (cùng TV2); TV2 ghi E6, E14, E16, E17, E4 (cùng TV4); TV3 ghi E9, E10, E11, E12 (cùng TV4), E13 (cùng TV1); TV4 ghi E4, E5, E12. Các bộ dự đoán còn lại do công cụ AI viết; người phụ trách đối chiếu từng bộ ghi ở [su_dung_ai.md](su_dung_ai.md).

**Phần do công cụ AI viết** và người phụ trách từng phần: [su_dung_ai.md](su_dung_ai.md).
