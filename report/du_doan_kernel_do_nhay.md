# Dự đoán cho kernel INT4 thật (K1–K4) và độ nhạy theo hướng (R1–R6)

**Ai viết, lúc nào.** Tệp này do công cụ AI (Claude) viết ngày 25/12/2026 theo yêu cầu của nhóm và được commit **trước** mọi lượt chạy GPU của hai thí nghiệm, kể cả lượt chạy thử. Chưa thành viên nào nhận các dự đoán này là của mình.

**Đã biết gì khi viết.** Mọi ΔNLL đo bằng trọng số khôi phục về FP32 (P100, P99,9, P99,75, riêng cắt, riêng làm tròn). Bài SINQ báo scale cột làm phép nhân chậm thêm 1,8% ở batch 1 với một kernel khác. Trên CPU, kernel đóng gói của PyTorch khớp trọng số khôi phục tới 2·10⁻⁶ khi scale ở FP32. Chưa đo tốc độ hay gradient nào trên GPU.

**Luật chấm.** Ngưỡng bác bỏ nằm ở `deployment_criteria` trong `config.yaml`. Dự đoán sai được giữ nguyên và báo cáo.

## Kernel INT4 thật (`int4_kernel`)

- **K1.** ΔNLL chạy bằng kernel (scale, điểm bù và đầu vào ở BF16) lệch ΔNLL khôi phục về FP32 không quá 0,01 ở cả ba phương án, và thứ hạng giữ nguyên. Lý do: sai số tương đối của BF16 là 2⁻⁹, nhỏ hơn nửa bước INT4 nhiều.
- **K2.** Scale cột của SINQ128 làm thời gian đọc một cửa sổ và thời gian sinh một token tăng không quá 5% so với Group128Asym.
- **K3.** Bộ nhớ mô hình giữ trên GPU ở INT4 lệch dung lượng tệp đã báo cáo không quá 2%.
- **K4.** Với một token, riêng phép nhân 6144×2048 ở INT4 nhanh hơn BF16; nhưng cả mô hình sinh token nhanh hơn chưa tới 10%, vì ở cỡ 1.7B phần lớn thời gian là lệnh gọi từng lớp chứ không phải đọc trọng số.

## Độ nhạy theo hướng (`sensitivity`)

Với `δ = W' − W`: ΔNLL ≈ ⟨∇L, δ⟩ (bậc một) + ½⟨δ, Fδ⟩ (bậc hai, F là ma trận Fisher), cộng qua cả 196 ma trận.

- **R1.** Ở P100, tổng hai số hạng xếp đúng thứ tự SINQ128 < Group128Asym < Group128.
- **R2.** Với Group128, tổng này ở P99,9 cao hơn P100, tức đúng chiều của mô hình trong khi sai số đầu ra thì ngược chiều.
- **R3.** Ở P99,75, tác hại dự báo trên mỗi đơn vị MSE của cắt lớn hơn của làm tròn ít nhất 2 lần, ở cả Group128 và SINQ128.
- **R4.** Trong 196 ma trận, `down_proj` của layer cuối (layer 27) có mức tăng dự báo từ P100 lên P99,9 lớn nhất (Group128).
- **R5.** Số hạng bậc một của riêng cắt ở P99,75 (Group128) dương, CI 95% theo tài liệu không chứa 0. Lý do: cắt luôn kéo trọng số về 0, một hướng chung cho mọi token.
- **R6.** Ở P100, tổng dự báo của Group128 nằm trong [0,5; 2] lần ΔNLL đo được. Khai triển chỉ đúng khi sai số nhỏ, mà INT4 thì không nhỏ, nên tôi không mong khớp hơn thế.

## Kết quả nào sẽ làm đổi báo cáo

- K1 sai: phải nói rõ PPL đã báo cáo không áp dụng được cho kernel thật.
- K4 sai theo hướng INT4 nhanh hơn nhiều: thêm tốc độ vào ưu điểm. INT4 chậm hơn BF16: ghi thẳng rằng lợi ích chỉ là bộ nhớ.
- R1 hoặc R2 sai: hạn chế "sai số đầu ra chưa giải thích hết mô hình" vẫn còn nguyên.
