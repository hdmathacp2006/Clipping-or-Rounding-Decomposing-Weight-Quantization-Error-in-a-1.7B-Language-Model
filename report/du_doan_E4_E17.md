# Dự đoán E4–E17 trên tập khối giữ lại

> **Đây không phải dự đoán nộp tuần 8.** Dự đoán của mốc tuần 8 là [du_doan.md](du_doan.md) (commit `e2e68de`, 07/12/2026) và không sửa từ đó. Dự đoán E1–E3 ở [du_doan_bo_sung.md](du_doan_bo_sung.md).
>
> **Thời điểm ghi: chưa chứng thực được.** E4–E17 viết sau khi đã có kết quả trên 21 khối của báo cáo chính và ma trận GPU đầu tiên. Lần commit đầu tiên của chúng là `6819ee5` (21/12/2026), sau khi đo. Bằng chứng duy nhất cho việc viết trước khi đo là giờ sửa tệp trên máy: 10:52 ngày 14/12/2026, sớm hơn tệp khối giữ lại (11:08) và các lượt GPU của E5, E13. Đây là bằng chứng yếu.
>
> **Vị trí.** Từ 21/12 đến 24/12/2026 phần này nằm nối vào `du_doan.md`; ngày 24/12/2026 tách ra tệp riêng để tệp tuần 8 giữ nguyên. Nội dung dự đoán bên dưới không đổi.

**Bảng quyết định dùng để chấm E4.** Mục E4 nhắc tới "commit ghi đầu tệp", nhưng tệp không ghi commit nào. Khi chấm, nhóm dùng `results/a3/decision_table.csv` có SHA-256 `2cf5a32d…c548c63a`, mã băm này được ghi trong cột `decision_table_sha256` của `results/a3/holdout/holdout_verdicts.csv`.

Câu hỏi của đề A3 là: khi tính MSE trọng số, sai số do cắt biên hay do làm tròn lớn hơn ở điểm cực tiểu? Và khi đưa lên mô hình, một đơn vị MSE từ hai nguồn này có làm NLL/token tăng bằng nhau không? E8 và E14 trả lời câu đầu trên tập khối mới. E5 xem tác hại tương đối của hai nguồn có ổn định khi đổi ngưỡng không. E4, E9, E15, E16 và E17 đoán phương án nào thắng khi đuôi phân phối, độ lệch của nhóm hoặc mật độ ngoại lai thay đổi. Phần B (E6, E7, E10–E13) kiểm cơ chế, công cụ đo và chi phí; các mục này không so sánh trực tiếp bốn phương án.

## Điều kiện chung

- Bốn phương án: MinMax (TV1), ACIQ-Laplace (TV2), Group128Asym (TV3), Group128 đối xứng (TV4).
- Giữ nguyên mô hình Qwen3-1.7B-Base, WikiText-2 và revision. Khi so trên GPU, mọi nhánh dùng cùng 62 tài liệu, cùng token và mask, cùng GPU, cùng dtype và cùng ngưỡng dừng. FP32 là đối chứng. Khi so trên CPU, các nhánh dùng cùng trọng số, cùng số bit, cùng quy ước cắt và làm tròn.
- Tập kiểm tra mới gồm 21 khối, lấy từ lớp 3, 15, 24 và 7 phép chiếu mỗi lớp. Với tensor có H hàng, lấy 32 hàng liên tiếp bắt đầu từ hàng có chỉ số `⌊(H − 32)/2⌋` (đếm từ 0). Mỗi nhóm G dừng ở biên hàng. Fixture cũ thì lấy lớp 0, 13, 27 và chọn hàng quanh trọng số lớn nhất. Manifest của tập mới phải chốt trước khi đo.
- Lưới phân vị (16 điểm, chốt trước): 90; 95; 98; 98,5; 99; 99,25; 99,5; 99,75; 99,9; 99,925; 99,95; 99,975; 99,99; 99,995; 99,999; 100. Đây là hợp của `quantization.percentiles` và `a3.refinement_percentiles` trong `config.yaml`. Phân vị tính bằng `np.quantile` nội suy tuyến tính.
- "Ba lưới" là ba cách đặt ngưỡng trên cùng lưới phân vị: per-tensor đối xứng, Group128 đối xứng và Group128Asym.
- Quy ước sai số trên trọng số: `e_c = w - w_c`, `e_r = w_c - ŵ`, và `MSE_total = MSE_clip + MSE_round + MSE_cross`, với `MSE_cross = 2·mean(e_c·e_r)`. Khi so hình dạng giữa các tensor, chia MSE cho `mean(w²)`. Khi so hai phương án trên cùng một tensor, dùng cùng mẫu và cùng mẫu số.
- Chi phí lưu trữ phụ ở INT4, `G = 128`: Group128 đối xứng có một scale FP16 mỗi nhóm (0,125 bit/trọng số). Group128Asym có thêm một zero-point 8 bit (tổng cộng 0,1875 bit/trọng số). So MSE ở cùng số bit mã là chưa cùng tổng số bit. Mọi bảng so phương án báo kèm số bit/trọng số.
- Dung sai đồng hạng: nếu hai MSE chênh nhau không quá `10^-10` lần MSE lớn hơn thì coi là bằng nhau.

# Phần A · Phương án nào thắng, và nguồn sai số nào chi phối

## E4 · Bảng quyết định trên khối chưa dùng · TV4, TV2

**Dự đoán.** Ở INT4, `G = 128`, bảng quyết định chọn đúng ít nhất 2/3 số khối mà nó đưa ra được phương án. Trong nhánh `max|w|/σ ≥ 8`, Asym có MSE thấp nhất trong bốn phương án ở hơn một nửa số khối.

**Vì sao.** Một ngoại lai lớn làm bước lượng tử của MinMax to lên trên cả khối. Chia nhóm thì ảnh hưởng đó chỉ nằm trong nhóm chứa nó. Với nhóm có đuôi lệch một phía, biên bất đối xứng dùng được nhiều mức mã hơn trong vùng trọng số thật sự có mặt.

**Coi là sai khi.** Tỷ lệ chọn đúng dưới 2/3, hoặc trong nhánh `max|w|/σ ≥ 8` Asym thắng không quá một nửa số khối. Khi chấm, dùng đúng `results/a3/decision_table.csv` ở commit ghi đầu tệp, và báo riêng số khối nằm ngoài miền của bảng. Nhánh nào có dưới ba khối thì ghi là chưa đủ mẫu. Nếu đồng hạng, bảng được tính là đúng khi phương án nó chọn nằm trong nhóm đồng hạng. Báo thêm kết quả khi tính cả 0,0625 bit/trọng số của zero-point: Asym có còn nằm trên biên Pareto (MSE, bit/trọng số) hay không.

## E8 · Nguồn sai số tại cực tiểu và độ nhạy ngưỡng · TV1

**Dự đoán.** Ở Group128 đối xứng INT4, làm tròn chiếm ít nhất 70% MSE tổng tại điểm cực tiểu (`MSE_round/MSE_total ≥ 0,70`), trên ít nhất 14/21 khối mới. Ngoài ra, ở từng khối, MSE tổng tốt nhất trong các phân vị dưới P100 thấp hơn MSE tại P100 ít nhất 3%, trên ít nhất 11/21 khối.

**Vì sao.** Sau khi chia nhóm để khoanh vùng ngoại lai, phần thân vẫn bị lượng tử bằng ít mức mã. Hạ `c` vừa phải thì bước của cả nhóm nhỏ đi, trong khi MSE cắt ban đầu chỉ tập trung ở vài điểm vượt `c`.

**Coi là sai khi.** Một trong hai số đếm thấp hơn mức đã đặt. Cực tiểu xác định trên lưới 16 điểm ở phần Điều kiện chung; nếu hòa (theo dung sai đồng hạng) thì chọn `p` lớn hơn. Vẽ riêng đường cắt, tròn và tổng cho ba lưới, kèm vị trí cực tiểu và dải P10 đến P90 theo khối.

## E9 · Lợi thế của lưới Asym theo độ lệch nhóm · TV3

**Dự đoán.** Với INT8, `G = 128`, trên tập khối mới: gọi `R = MSE_Asym/MSE_Sym` của từng nhóm. Xếp nhóm theo độ lệch rồi chia tứ phân vị. Gọi `R_low` là các giá trị `R` ở tứ phân vị ít lệch nhất, `R_high` là các giá trị ở tứ phân vị lệch nhất. Dự đoán: `median(R_low) − median(R_high) ≥ 0,10`.

**Vì sao.** Khi hai đầu của nhóm lệch quanh 0, lưới đối xứng phí một phần dải mã cho phía có ít trọng số. Hai biên riêng và zero-point của Asym giúp bước lượng tử bám sát khoảng giá trị thực sự quan sát được.

**Coi là sai khi.** `median(R_low) − median(R_high) < 0,10`. Độ lệch của nhóm tính bằng `|max w + min w|/(max w − min w)`. Xếp nhóm và chia tứ phân vị trước khi tính MSE. Loại khỏi phép tính tỷ số những nhóm có span bằng 0 hoặc MSE Sym bằng 0, và báo số nhóm bị loại. Hai cách lượng tử phải dùng đúng cùng tập nhóm.

## E14 · Hai điểm mới sát P100 · TV2

**Dự đoán.** Trên lưới per-tensor của 21 khối mới, thêm P99,9995 và P99,9999 vào lưới 16 điểm sẽ làm đổi vị trí cực tiểu ở ít nhất 3/21 khối INT8 và ở không quá 2/21 khối INT4.

**Vì sao.** Hai phân vị mới chủ yếu chỉnh biên quanh vài thống kê thứ tự lớn nhất. Ở INT8, lợi ích của việc thu nhỏ bước vốn đã nhỏ, nên cực tiểu có thể nằm sát P100. Ở INT4, muốn giảm bước đủ để bù sai số cắt thì thường phải lùi ngưỡng xa hơn nhiều.

**Coi là sai khi.** INT8 đổi dưới ba khối, hoặc INT4 đổi trên hai khối. So lưới trước và sau trên cùng khối, giữ nguyên cách nội suy, cách chuẩn hóa và dung sai đồng hạng. Báo riêng số khối còn chọn P100 ở mỗi lưới.

## E15 · MinMax so với ACIQ theo số bit · TV1

**Dự đoán.** Ở per-tensor INT8, MinMax có MSE trọng số thấp hơn ACIQ-Laplace trên ít nhất 11/21 khối mới. Ở per-tensor INT4 thì ngược lại: ACIQ thấp hơn MinMax trên ít nhất 19/21 khối.

**Vì sao.** ACIQ đặt ngưỡng theo phân phối Laplace khớp từ `b = mean|w|`, khoảng `4,8b` ở INT4 và `9,9b` ở INT8. Ở INT4 bước của MinMax là `max|w|/7`, rất thô khi `max|w|/σ` lớn, nên cắt bớt đuôi là có lợi. Ở INT8 bước của MinMax đã nhỏ, `max|w|/127`. Trong khi đó, trọng số thật có đuôi nặng hơn Laplace, nên ngưỡng `9,9b` cắt vào những phần tử có biên độ lớn. Mỗi phần tử như vậy tốn `(|w| − T)²`, lớn hơn phần MSE làm tròn tiết kiệm được.

**Coi là sai khi.** INT8: MinMax thắng dưới 11/21 khối. INT4: ACIQ thắng dưới 19/21 khối. Báo kèm `max|w|/σ` và tỷ lệ phần tử bị cắt của ACIQ ở từng khối.

## E16 · Lợi thế của ACIQ tăng theo độ nặng của đuôi · TV2

**Dự đoán.** Ở per-tensor INT4 trên 21 khối mới, hệ số tương quan Spearman giữa `max|w|/σ` và `MSE_MinMax/MSE_ACIQ` ít nhất là 0,5.

**Vì sao.** MSE làm tròn của MinMax tỷ lệ với `max|w|²`. Ngưỡng của ACIQ chỉ phụ thuộc vào `mean|w|`, gần như không đổi khi riêng phần đuôi dài ra. Vì vậy tỷ số tăng gần theo `(max|w|/σ)²`, cho tới khi phần bị ACIQ cắt bắt đầu đáng kể.

**Coi là sai khi.** Spearman dưới 0,5, hoặc CI bootstrap 95% theo khối (2.000 mẫu, seed 23) có cận dưới không vượt 0.

## E17 · Thí nghiệm nghịch: ACIQ thua MinMax khi ngoại lai dày · TV2, TV1

**Dự đoán.** Lấy từng khối mới ở per-tensor INT4. Tiêm ngoại lai biên độ `32σ`, dấu ngẫu nhiên, ở các vị trí lấy từ một hoán vị chung, với mật độ `f` trong lưới `a3.reversal_fractions`. Ở `f = 1/1024`, ACIQ vẫn thắng MinMax trên ít nhất 16/21 khối. Ở `f = 1/256`, MinMax thắng ACIQ trên ít nhất 16/21 khối. Phương án vốn tốt hơn ở INT4 (ACIQ, xem E15) sẽ thua.

**Vì sao.** Với `n` phần tử và `k = f·n` ngoại lai biên độ `A`, ACIQ cắt gần hết các ngoại lai nên tổng sai số khoảng `k·A²`. MinMax không cắt, nhưng bước là `A/7`, nên tổng sai số làm tròn khoảng `n·(A/7)²/12 = n·A²/588`. ACIQ thua khi `f` vượt cỡ `1/588 ≈ 0,0017`. Mức `1/1024` nằm dưới ngưỡng này, còn `1/256` nằm trên.

**Coi là sai khi.** Một trong hai số đếm dưới 16/21. Báo mật độ `f` nhỏ nhất mà MinMax thắng ở từng khối, kèm CI bootstrap ghép cặp theo seed (30 seed, 23 đến 52) cho hiệu MSE ở hai mức `f`.

## E5 · Tác hại tương đối theo ngưỡng của Group128 INT4 · TV4

**Dự đoán.** Ở mỗi phân vị P99,75 và P99,9, chạy thiết kế 2×2 (có hoặc không cắt × có hoặc không làm tròn). Tỷ số `k(P99,9)/k(P99,75)` có ước lượng điểm từ 5 đến 40, và CI ghép cặp 95% của tỷ số có cận dưới ít nhất 2.

**Vì sao.** Khi tăng phân vị thì lỗi cắt dồn vào ít trọng số cực trị hơn. Nếu các trọng số đó nằm trong những hướng mô hình nhạy, mỗi đơn vị MSE cắt sẽ làm NLL tăng nhiều hơn, còn tác động của làm tròn vẫn trải đều trên nhiều trọng số.

**Coi là sai khi.** Ước lượng điểm nằm ngoài [5; 40], hoặc cận dưới của CI dưới 2. Nếu CI của hiệu ứng làm tròn, hoặc CI của `k(P99,75)`, chứa 0 thì tỷ số chưa xác định ổn định và ghi là chưa kiểm được.

**Cách đo.** Ở mỗi phân vị, chạy bốn cấu hình: FP32, chỉ cắt, chỉ làm tròn (theo bước tương ứng, trên lưới không chặn mã), và cắt rồi làm tròn. Công thức là `k = (ΔNLL_c/MSE_c)/(ΔNLL_r/MSE_r)`. Tất cả chạy trong cùng một lượt GPU, dùng chung FP32, và bootstrap theo cặp 2.000 mẫu ID tài liệu cho hai phân vị. Phần mới là hai can thiệp riêng (chỉ cắt, chỉ làm tròn) tại P99,9. Phép so P99,9 với P100 đã có trong báo cáo cũ.

# Phần B · Cơ chế, công cụ đo và chi phí

## E6 · Hạng tương tác với đầu vào có hướng ưu tiên · TV2

**Dự đoán.** Ở Group128 INT4 tại P99,9, ít nhất 60% số hàng hợp lệ sẽ có hạng chéo kỳ vọng dương, khi đầu vào được tăng phương sai theo hướng trọng số của chính hàng đó. Hàng hợp lệ là hàng có cả sai số cắt lẫn sai số tròn khác 0.

**Vì sao.** Đặt `u = w/‖w‖₂`. Hạng chéo là `2·e_cᵀ·Σ·e_r`, với `Σ = (I + 4·u·uᵀ)/(1 + 4/d)` và `d` là độ dài hàng. Ở lưới đối xứng, phần tử bị cắt nằm đúng ở `±c`, là mức mã `±q_max` biểu diễn được chính xác, nên `e_r = 0` ở đúng các tọa độ có `e_c ≠ 0`. Do đó `e_cᵀe_r ≈ 0`, và hạng chéo gần bằng `8·(e_cᵀu)(uᵀe_r)/(1 + 4/d)`. Sai số cắt cùng dấu với trọng số ở phần đuôi, nên `e_cᵀu > 0`. Ở INT4, nhiều trọng số nhỏ bị làm tròn về mã 0, góp `w_c·u_i ∝ w_i² > 0`, nên `uᵀe_r` có xu hướng dương.

**Coi là sai khi.** Tính trực tiếp `2·e_cᵀ·Σ·e_r` mà dương ở dưới 60% số hàng hợp lệ. Báo kèm trường hợp `Σ = I` trên cùng các hàng. Trường hợp này là đối chứng bằng 0 (sai lệch chỉ ở mức làm tròn dấu phẩy động), không phải một phép so có thông tin. Báo thêm sai số Monte Carlo nếu có dùng mẫu x. Kết luận chỉ áp dụng cho đầu vào giả lập của một phép chiếu.

## E7 · Cận giải lượng tử FP32 trên ca kiểm mới · TV1

**Dự đoán.** Trên 4.096 cặp mã và scale mới, cả hai đối chứng đều có 0 vi phạm trong miền số chuẩn. Sau khi tiêm sai lệch 8 ULP vào đúng một giá trị đầu ra, phép kiểm đánh dấu đúng phần tử đó.

**Vì sao.** Cận của một phép nhân khi dùng cùng scale FP32 khác với cận hai lần làm tròn khi so với scale gốc FP64, nên phải tách hai trường hợp. Trừ zero-point của mã INT4/INT8 là phép trừ chính xác trong FP32. Sai lệch 8 ULP vượt cận của cả hai cách đối chiếu.

**Coi là sai khi.** Có bất kỳ vi phạm nào trước khi tiêm, hoặc sau khi tiêm bộ kiểm bỏ sót phần tử bị sửa, hoặc đánh dấu thêm phần tử khác.

**Cách đo.** Chốt seed 104. Sinh 2.048 mẫu cho mỗi định dạng, với mã và zero-point lấy từ `[0, 2^b − 1]`; nếu mã bằng zero-point thì lấy lại cặp. Scale FP64 lấy log-uniform trên `[2^-20, 2^8]`. Tiêm vào kết quả đầu tiên theo thứ tự sinh, theo chiều tăng trị tuyệt đối. Đối chứng FP64 dùng cận có tính sai số của tích FP64.

## E10 · Độ phủ bootstrap khi tài liệu phụ thuộc · TV3

**Dự đoán.** Lấy 60 bản ghi chia thành 20 cụm, mỗi cụm có ba bản sao của cùng một tài liệu. Khi đó độ phủ của bootstrap theo bản ghi thấp hơn bootstrap theo cụm ít nhất 10 điểm phần trăm.

**Vì sao.** Ba bản sao thêm trọng số nhưng không thêm quan sát độc lập. Lấy lại từng bản sao thì CI hẹp một cách giả tạo. Lấy lại cả cụm thì giữ được phương sai giữa các lần chọn tài liệu.

**Coi là sai khi.** Độ phủ theo cụm trừ độ phủ theo bản ghi nhỏ hơn 0,10.

**Cách đo.** Dùng cặp Group128Asym INT4 và Group128 đối xứng INT4 của cùng một snapshot, 1.000 lượt mô phỏng, mỗi lượt 1.000 mẫu bootstrap, seed 410. Ở mỗi lượt, rút không hoàn lại 20 trong 62 tài liệu, rồi nhân ba mỗi tài liệu thành một cụm. Ghép theo ID và số token. Giá trị thật là `Σ_i ΔL_i / Σ_i n_i` trên cả 62 tài liệu. Hai CI được dựng trên cùng mỗi mẫu ngoài.

## E11 · Bộ đệm ấm và bộ đệm lạnh · TV3, TV1

**Dự đoán.** Với pha lượng tử hóa Group128 INT4, tỷ số thời gian trung vị lạnh/ấm ở `N = 65.536` lớn hơn tỷ số ở `N = 2.097.152` ít nhất 0,10.

**Vì sao.** Dữ liệu nhỏ có thể được dùng lại từ cache giữa các lượt. Ở cỡ lớn, đường lượng tử cấp phát và quét nhiều mảng, nên phần còn lại trong cache giữa hai lượt ít giúp được hơn.

**Coi là sai khi.** Hiệu của hai tỷ số nhỏ hơn 0,10.

**Cách đo.** Dùng cùng một vector ở mỗi N, chạy ba tiến trình độc lập, mỗi tiến trình 15 cặp đo, thứ tự ấm/lạnh xáo bằng seed 411. Nhánh ấm chạy làm nóng cùng phép tính trước khi bấm giờ. Nhánh lạnh đọc một buffer lớn gấp bốn lần L3 trước khi bấm giờ, và phần đọc này nằm ngoài thời gian đo. Báo trung vị theo từng tiến trình kèm dữ liệu thô.

## E12 · Chi phí giải lượng tử khi tăng số token · TV4, TV3

**Dự đoán.** Với INT4 Group128 trên projection cỡ `6144×2048`, phần thời gian giải lượng tử trong tổng `decode + matmul` ở `T = 1` ít nhất là 0,80. Phần này ở `T = 128` thấp hơn ở `T = 1` ít nhất 30 điểm phần trăm.

**Vì sao.** Giải lượng tử đọc cùng số mã và scale mỗi lần, bất kể T, và phải unpack cùng nhân scale trên 12,6 triệu phần tử. Ở `T = 1`, phép nhân chỉ là một matvec, rẻ hơn nhiều so với bước unpack. Ở `T = 128`, phép nhân ma trận có khối lượng tính gấp 128 lần, nên chiếm phần lớn hơn trong tổng thời gian.

**Coi là sai khi.** Tỷ phần ở `T = 1` dưới 0,80, hoặc tỷ phần ở `T = 1` trừ tỷ phần ở `T = 128` nhỏ hơn 0,30.

**Cách đo.** Tạo một ma trận đầu vào chung bằng seed 412 và lấy cột đầu cho `T = 1`. Cố định số luồng BLAS, đo riêng hai pha trong cùng một lượt. Đối chiếu kết quả nhân với kết quả của FP32 giải lượng tử từ cùng mã và scale.

## E13 · Sai lệch khi lấy mẫu vị trí logits · TV1, TV3

**Dự đoán.** Trong Group128 INT4 tại P99,9, L2 tương đối khi chỉ lấy tám vị trí được chấm cuối mỗi cửa sổ cao hơn L2 tương đối trên mọi vị trí được chấm ít nhất 5%. Còn trên mọi vị trí, thứ hạng theo L2 tương đối vẫn ưu tiên P100.

**Vì sao.** Vị trí cuối có ngữ cảnh dài hơn nên có thể tích lũy sai lệch lớn hơn qua nhiều lớp. P99,9 còn tạo thêm sai số cắt ở các trọng số đuôi, trong khi P100 giữ nguyên chúng.

**Coi là sai khi.** `R_8/R_all < 1,05` tại P99,9, hoặc `R_all(P100) ≥ R_all(P99,9)`.

**Cách đo.** `R = √(Σ‖L − L₀‖₂² / Σ‖L₀‖₂²)`, tổng hợp theo batch. Tính cả hai cách lấy vị trí (tám vị trí cuối và mọi vị trí) từ cùng logits và cùng mask scoring. Dùng lại FP32 và P99,9 từ E5, và chạy thêm P100 trong cùng lượt.
