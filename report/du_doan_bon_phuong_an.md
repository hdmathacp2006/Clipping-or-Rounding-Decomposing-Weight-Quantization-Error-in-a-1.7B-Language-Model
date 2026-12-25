# Dự đoán cho lượt đo bù bốn phương án (M1–M12)

**Ai viết, lúc nào.** Tệp này do công cụ AI (Claude) viết ngày 25/12/2026 theo yêu cầu của nhóm và được commit **trước** mọi lượt chạy GPU của hai thí nghiệm `four_methods` và `formats`, kể cả lượt chạy thử. Chưa thành viên nào nhận các dự đoán này là của mình.

**Vì sao đo thêm.** Trên mô hình, các lượt trước chỉ quét ngưỡng dày cho Group128, chỉ tách nguồn ở Group128 và SINQ128, và chỉ lặp lưới ở INT4. MinMax có ngưỡng cắt chưa từng được chấm trên mô hình, dù kết quả chính nói cắt giúp MinMax nhiều nhất về MSE.

**Đã biết gì khi viết.** ΔNLL so với FP32 ở P100: INT4 là 14,15 (MinMax), 0,2247 (Group128), 0,2006 (Asym), 0,1015 (SINQ128); INT8 là 0,0646; 0,0043; 0,0008; 0,0000. Trên 21 mảnh, MSE của MinMax INT4 thấp nhất ở P98,95 (giảm 95,8%), của Asym và SINQ128 ở P99,5; ở INT8 là P99,997–P99,998. Tỉ số k_clip/k_round ở INT4 là 5,1 (Group128) và 19,3 (SINQ128). Đã biết Asym P99,95 và SINQ128 P99,75 tệ hơn P100, và trên 8 bài validation Asym, SINQ128 ở P99,5 đều tệ hơn P100. Vì vậy M4 không hoàn toàn mù.

**Luật chấm.** ΔNLL tính trên mỗi token so với FP32, 62 tài liệu WikiText-2 test, CI 95% ghép cặp theo tài liệu. Các ngưỡng bác bỏ nằm ở `four_methods_criteria` trong `config.yaml`. Dự đoán sai được giữ nguyên và báo cáo.

## MinMax có ngưỡng cắt, INT4

- **M1.** Cắt cứu được phần lớn mô hình: ở ngưỡng tốt nhất trong tám ngưỡng thử, ΔNLL của MinMax dưới 3, so với 14,15 ở P100. Bác bỏ nếu từ 3 trở lên.
- **M2.** Vẫn không bằng chia group: MinMax ở ngưỡng tốt nhất vẫn có ΔNLL cao hơn Group128 ở P100. Bác bỏ nếu thấp hơn hoặc bằng.
- **M3.** Ngưỡng tốt nhất cho mô hình cao hơn ngưỡng tốt nhất cho MSE: nó là P99 trở lên trong tám ngưỡng, không phải P98 hay P98,95. Lý do: mỗi đơn vị MSE do cắt hại hơn do làm tròn. Bác bỏ nếu là P98 hoặc P98,95.

## Quét ngưỡng cho Asym và SINQ128, INT4

- **M4.** Ở cả hai phương án, P99, P99,5 và P99,9 đều có ΔNLL cao hơn P100. Bác bỏ nếu có ô nào thấp hơn hoặc bằng.

## Tách riêng hai nguồn, P99,75

- **M5.** MinMax INT4: k_clip/k_round lớn hơn 1, cận dưới CI trên 1.
- **M6.** Asym INT4: k_clip/k_round lớn hơn 1, cận dưới CI trên 1, và nằm trong [3; 20].

## INT8

- **M7.** Với ba phương án theo group, ngưỡng có MSE thấp nhất (P99,997 hoặc P99,998) đổi ΔNLL không quá 0,002 so với P100.
- **M8.** Với MinMax, ngưỡng P99,998 giảm ΔNLL ít nhất 20% so với P100.
- **M9.** Lặp 8 lưới: trung bình ΔNLL của SINQ128 thấp hơn Asym và Asym thấp hơn Group128, CI bốc lại cả lưới lẫn tài liệu của cả hai hiệu nằm dưới 0.
- **M10.** MinMax INT8 tệ hơn cả ba phương án theo group ở mọi cặp lưới.

## Chạy thật trên GPU

- **M11.** Mô hình FP16 chạy thật lệch PPL không quá 0,02 so với FP32; bản INT8 chạy thật lệch ΔNLL không quá 0,01 so với cách khôi phục về FP32.
- **M12.** Bản INT8 khôi phục tại chỗ sinh token chậm hơn BF16, tức tiết kiệm bộ nhớ nhưng trả bằng thời gian. Bác bỏ nếu tỉ số trung vị từ 1 trở xuống.

## Kết quả nào sẽ làm đổi kết luận của báo cáo

- M1 sai: cắt giảm MSE của MinMax nhưng không cứu được mô hình. M2 sai: phải viết lại câu "chia group là khoản chi đáng nhất".
- M3 sai: câu "ngưỡng tốt nhất cho MSE không tốt nhất cho mô hình" chỉ đúng với phương án chia group.
- M5 hoặc M6 sai: câu "mỗi đơn vị MSE của clipping hại hơn rounding" không đúng cho cả bốn phương án.
- M9 sai: không xếp hạng ba phương án theo group ở INT8.
