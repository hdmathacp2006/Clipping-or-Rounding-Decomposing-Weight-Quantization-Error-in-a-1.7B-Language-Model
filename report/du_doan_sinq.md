# Dự đoán cho SINQ128 (S1 đến S6)

Ghi ngày 24/12/2026, trên mã gốc 2e5ea0a, **trước khi có bất kỳ phép đo SINQ nào của nhóm**. Sau commit này tệp không được sửa; kết quả ghi ở `results/a3/sinq_verdicts.csv` và trong báo cáo.

## Vì sao có tệp này

Ngày 24/12/2026 nhóm chọn SINQ128 làm một trong bốn phương án. Tệp dự đoán tuần 8 (`du_doan.md`) giữ nguyên. (Đoạn này viết lại ngày 26/12/2026; sáu dự đoán bên dưới không đổi.)

## Những gì đã biết khi ghi

- Đã đọc bài SINQ (arXiv 2509.22944v4) và mã chính thức. Bài báo cáo, trên Qwen3-1.7B, 4 bit, nhóm 64: PPL WikiText-2 của RTN 18,74 và của SINQ 17,14; bài cũng nói SINQ không nhất thiết giảm sai số trọng số.
- Đã biết mọi số cũ của MinMax, Group128, Group128Asym, gồm PPL INT4 của Group128Asym (14,151) và phân vị tối ưu của nó trên các khối 32 hàng (P99,60).
- Chưa chạy SINQ trên bất kỳ trọng số nào của nhóm. Đã tính tay một ma trận 2x2.

Vì vậy S2 và S3 là phép lặp lại một kết quả đã công bố trên thiết lập khác (bản Base, nhóm 128, cách chấm khác). Chúng không phải phát hiện mới.

## Định nghĩa

- **SINQ128**: chia ma trận N x M thành các mảnh N x 128; cân bằng mỗi mảnh theo Algorithm 1 của bài (K = 16, clamp [0,7; 2,0], log-scale trong [-0,3; 10], dừng cập nhật khi độ mất cân bằng tăng, lấy vòng có độ mất cân bằng nhỏ nhất); rồi quantize bằng đúng bộ quantize của Group128Asym.
- **Tập chính**: 21 mảnh N x 128 đủ mọi hàng, layer 0, 13, 27, mảnh chứa trọng số lớn nhất của ma trận.
- **Tập giữ lại**: 21 mảnh N x 128 đủ mọi hàng, layer 3, 15, 24, mảnh ở giữa ma trận.
- MSE luôn tính trên trọng số gốc, sau khi nhân lại hai scale. Nếu không ghi khác thì không cắt (P100).

## Dự đoán

| Mã | Dự đoán | Bị bác bỏ khi |
|---|---|---|
| S1 | INT4, tập giữ lại: SINQ128 không luôn giảm MSE trọng số so với Group128Asym | SINQ128 thấp hơn ở từ 19/21 mảnh trở lên |
| S2 | INT4: sai số đầu ra tương đối của SINQ128, đo bằng đầu vào thật của từng lớp, thấp hơn Group128Asym ở ít nhất 118/196 ma trận (60 %) | Dưới 118 ma trận |
| S3 | INT4: PPL của SINQ128 thấp hơn Group128Asym trên cùng 62 tài liệu | Khoảng tin cậy 95 % ghép cặp của NLL(SINQ128) - NLL(Group128Asym) không nằm hẳn dưới 0 |
| S4 | INT8: hai phương án gần như nhau | Chênh NLL/token vượt 0,005 về trị tuyệt đối |
| S5 | INT4, tập chính, lưới P98 đến P100 bước 0,05 %: trung vị phân vị tối ưu của SINQ128 nằm trong [P99; P99,9] và trung vị phần làm tròn trong MSE tại cực tiểu trên 50 % | Một trong hai ý không đúng |
| S6 | Dữ liệu tạo sẵn 1024 x 128, 30 seed, INT4: khi mọi cột có cùng độ lệch chuẩn (kappa = 1), SINQ128 không có MSE thấp hơn; khi kappa = 100, SINQ128 có MSE thấp hơn | Khoảng tin cậy 95 % ghép cặp ở kappa = 1 nằm hẳn dưới 0, hoặc ở kappa = 100 không nằm hẳn dưới 0 |

## Lý do

- S1: chia cột làm sai số của cột có t lớn cũng lớn lên theo t. Trọng số lớn chịu sai số lớn hơn, trọng số nhỏ chịu sai số nhỏ hơn, nên tổng bình phương có thể tăng hoặc giảm.
- S2, S3: bài đo thấy cột có độ lệch chuẩn nhỏ thường nhận đầu vào lớn. SINQ giảm sai số ở đúng các cột đó.
- S4: ở INT8 bước lượng tử đã nhỏ, Group128Asym chỉ tăng PPL khoảng 0,01.
- S5: SINQ128 dùng cùng bộ quantize và cùng cỡ nhóm với Group128Asym nên cực tiểu phải ở gần.
- S6: khi các cột giống nhau thì t chỉ còn là nhiễu ước lượng của độ lệch chuẩn.
