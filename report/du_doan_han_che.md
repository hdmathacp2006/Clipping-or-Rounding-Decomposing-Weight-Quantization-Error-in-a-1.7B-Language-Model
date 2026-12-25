# Dự đoán cho bốn thí nghiệm về hạn chế (H1–H12)

**Ai viết, lúc nào.** Tệp này do công cụ AI (Claude) viết ngày 25/12/2026 theo yêu cầu của nhóm và được commit **trước** mọi lượt chạy GPU của bốn thí nghiệm, kể cả lượt chạy thử. Chưa thành viên nào nhận các dự đoán này là của mình.

**Đã biết gì khi viết.** Kết quả INT4 trên Qwen3-1.7B-Base và WikiText-2 test: ΔNLL so với FP32 là 0,2247 (Group128), 0,2006 (Group128Asym), 0,1015 (SINQ128). Sai số đầu ra của SINQ128 thấp hơn Asym ở đa số ma trận. Đổi bước cả lưới thêm 0,5–2% từng làm ΔNLL của Group128 lệch cỡ 0,01–0,02. Nhóm P99,5; P99,9; P99,95 của Group128 đều tệ hơn P100 trên tập test. Vì vậy H5, H6 và H8 không hoàn toàn mù; H1–H4 và H9–H12 đo những thứ chưa từng đo.

**Luật chấm.** Mỗi dự đoán có một ngưỡng bác bỏ. ΔNLL tính trên mỗi token, CI 95% bốc lại tài liệu như báo cáo. Các ngưỡng nằm ở `limits_criteria` trong `config.yaml`. Dự đoán sai được giữ nguyên và báo cáo.

## Vì sao SINQ128 có sai số đầu ra thấp hơn (`output_split`)

Với sai số `E` và `G = Σxxᵀ`: tr(EGEᵀ) = độ lớn + chỗ đặt + tương quan. Mỗi phần được chia cho sai số đầu ra của Group128Asym ở cùng ma trận; bỏ token đầu cửa sổ.

- **H1.** Phần *chỗ đặt* đóng góp nhiều hơn phần *độ lớn* vào mức giảm sai số đầu ra. Lý do: SINQ128 dồn sai số vào các cột σ lớn, và tôi cho rằng những cột đó nhận đầu vào nhỏ. Bác bỏ nếu trung vị trên 196 ma trận của mức giảm do chỗ đặt không lớn hơn mức giảm do độ lớn.
- **H2.** Đảo cột của ma trận sai số trong từng mảnh (MSE giữ nguyên) làm mất ít nhất một nửa lợi thế của SINQ128 trước Asym: (ΔNLL đảo − ΔNLL SINQ128) ≥ 0,5 × (ΔNLL Asym − ΔNLL SINQ128), lấy trung bình ba seed. Bác bỏ nếu nhỏ hơn.
- **H3.** Đảo scale cột rồi lượng tử lại thì tệ hơn cả Asym, ở cả ba seed. Bác bỏ nếu có seed nào không tệ hơn.
- **H4.** Luật bỏ cân bằng khi kurtosis > 5 (chỉ có trong mã của tác giả) làm mô hình tệ hơn cân bằng mọi ma trận. Bác bỏ nếu ΔNLL của nó không cao hơn SINQ128.

## Thứ hạng có phụ thuộc một lưới không (`grids`)

- **H5.** SINQ128 thấp hơn Asym ở cả 8 lưới, và trung bình hiệu ΔNLL nằm trong [−0,13; −0,07].
- **H6.** Asym thấp hơn Group128 ở ít nhất 7/8 lưới, và khoảng t 95% trên 8 lưới của hiệu trung bình nằm dưới 0.
- **H7.** Độ lệch chuẩn của ΔNLL giữa các lưới nằm trong [0,003; 0,015] ở cả ba phương án.

## Ngưỡng chọn trên văn bản khác (`thresholds`)

Năm ngưỡng P99,5; P99,9; P99,95; P99,99; P100, chấm trên 8 bài đầu của WikiText-2 validation. Với nhóm 128 phần tử, P99,99 chỉ hạ ngưỡng khoảng 1% khoảng cách giữa hai trọng số lớn nhất, nên nó gần như trùng P100.

- **H8.** Cả ba phương án đều chọn P99,99 hoặc P100. Bác bỏ nếu có phương án chọn P99,95 trở xuống.
- **H9.** Trên tập test, P99,99 và P100 lệch nhau dưới 0,02 ΔNLL ở cả ba phương án, tức nằm trong mức dao động của lưới; còn P99,95 tệ hơn P100 ở cả Asym và SINQ128.

## Mô hình khác và văn bản khác (`generalize`)

- **H10.** Trên SmolLM2-1.7B, thứ tự ΔNLL ở INT4 vẫn là SINQ128 < Group128Asym < Group128 < MinMax.
- **H11.** Trên C4 tiếng Anh, thứ tự đó cũng giữ nguyên.
- **H12.** Ở cả hai bối cảnh, Group128 tại P99,5 và P99,9 tệ hơn P100, CI 95% của hiệu nằm trên 0.

## Kết quả nào sẽ làm đổi kết luận của báo cáo

- H5 sai: không được nói SINQ128 tốt nhất ở INT4 nữa. H6 sai: chỉ được nói Asym và Group128 ngang nhau trên mô hình.
- H8 sai: khuyến nghị "P100 khi có mô hình" phải sửa theo phương án bị sai.
- H10 hoặc H11 sai: mọi câu về thứ hạng phải ghi rõ chỉ đúng với Qwen3-1.7B-Base trên WikiText-2.
