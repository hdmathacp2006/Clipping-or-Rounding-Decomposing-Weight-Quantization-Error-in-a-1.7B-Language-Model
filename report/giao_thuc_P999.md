# Giao thức P99,9: vì sao MSE thấp hơn mà mô hình tệ hơn

> **Người viết:** công cụ AI (Claude) viết giao thức và dự đoán này ngày 24/12/2026, theo yêu cầu của nhóm. Không phải dự đoán của một thành viên.
>
> **Thời điểm:** commit và đẩy lên GitHub trước lượt đo đầy đủ (stage `full`). Lượt chạy thử `p999-20261224/pilot` (ít cửa sổ, để kiểm mã chạy được) đã chạy vài phút trước commit này vì lệnh commit đầu tiên bị lỗi; lúc commit chưa ai mở kết quả của nó và nó không dùng để chấm. Đã biết trước khi viết: mọi kết quả trong `results/` tính đến commit `a17873c`, gồm E5 (P99,9 tốn ΔNLL 0,280 so với 0,225 ở P100) và MSE của các đối chứng trên 21 khối. Chưa biết: ΔNLL của mọi biến thể mới dưới đây, sai số đầu ra với đầu vào thật, và đặc tính của 196 tensor đầy đủ.

## Câu hỏi

Group128 INT4 tại P99,9 có MSE trọng số thấp hơn P100 nhưng ΔNLL cao hơn G = 0,055 nat/token. Chỉ cắt giải thích được 0,004 (E5). Phần còn lại đến từ đâu?

## Các biến thể

Mọi biến thể là INT4, G = 128, lưới đối xứng, 62 tài liệu, FP32 và P100 có mặt trong từng lượt.

| Biến thể | Đổi gì so với P100 | Giữ gì |
| --- | --- | --- |
| Bước × f, f = 0,98 … 1,02 | Mọi nhóm đổi bước cùng một tỉ lệ | Không cắt theo phân vị |
| Xáo (4 seed) | Tỉ lệ ngưỡng P99,9/P100 hoán vị ngẫu nhiên giữa các nhóm cùng tensor | Phân phối cỡ bước và MSE của P99,9 (trên 21 khối: 0,01565 so với 0,01565 σ²) |
| P99,9, giữ đỉnh | Trọng số lớn nhất mỗi nhóm được khôi phục đúng | Bước của P99,9 |
| P99,9 ở một phép chiếu | 7 lượt, mỗi lượt một loại phép chiếu | Các phép chiếu khác ở P100 |
| Đường ngưỡng | P99; P99,5; P99,75; P99,95, thêm "chỉ cắt" và "chỉ tròn" ở P99 và P99,5 | |

Ngoài ΔNLL: sai số đầu ra của từng lớp với đầu vào thật, `Σ‖E·x‖² / Σ‖W·x‖²`, tính từ `G = Σ x·xᵀ` của mô hình FP32 trên cùng cửa sổ, tách vị trí đầu cửa sổ khỏi phần còn lại; và đặc tính (max/σ, pG, độ lệch tâm) cùng MSE bốn phương án trên cả 196 tensor.

## Giả thuyết và dự đoán

| Mã | Giả thuyết | Dự đoán | Coi là sai khi | Mức tin |
| --- | --- | --- | --- | --- |
| P1 | Nhiễu của mẫu làm tròn: đổi bước rất ít cũng làm ΔNLL dao động cỡ G | Độ lệch chuẩn ΔNLL của 4 lượt xáo ≥ 0,02 | < 0,02 | 25% |
| P2 | P100 đặc biệt vì trọng số lớn nhất nằm đúng trên lưới | "Giữ đỉnh" lấy lại ≥ 50% của G, và trung bình 4 lượt xáo tệ hơn P100 ít nhất 0,5·G | Một trong hai vế không đạt | 50% |
| P3 | Một loại phép chiếu gây phần lớn G | Có một phép chiếu chiếm ≥ 50% của G | Không phép chiếu nào đạt | 35% |
| P4 | MSE trọng số là thước đo sai; với đầu vào thật P99,9 đã tệ hơn ngay ở từng lớp | Trung bình 196 lớp của sai số đầu ra tương đối (bỏ vị trí đầu) ở P99,9 cao hơn P100 | Thấp hơn hoặc bằng | 60% |
| P5 | Cực tiểu ở cấp mô hình nằm ở P100 | ΔNLL thấp nhất ở P100 trong {99; 99,5; 99,75; 99,9; 99,95; 100} | Một ngưỡng khác thấp hơn | 80% |
| P6 | Sai số đầu ra với đầu vào thật xếp hạng biến thể tốt hơn MSE | Spearman với ΔNLL cao hơn Spearman của MSE, trên các biến thể có cả hai số | Thấp hơn hoặc bằng | 65% |
| P7 | Asym thắng trên tensor đầy đủ, không chỉ trên khối | Asym có MSE INT4 thấp nhất ở ≥ 190/196 tensor | < 190 | 85% |

CI: bootstrap ghép cặp theo tài liệu, 2.000 mẫu, seed 23, 95%. Nếu P1–P4 đều sai thì báo cáo ghi "chưa giải thích được" cùng số đo.

Mã: [threshold_mechanism.py](../src/threshold_mechanism.py). Chạy: `modal run scripts/run_modal.py::mechanism --run-id <id> --stage full`.
