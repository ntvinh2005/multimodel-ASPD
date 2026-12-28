# Truy vết tập trung ba ca tài chính

Đợt này dùng checkpoint Base–Risky Finance 100M và kết quả đã hoàn tất của các job 57270810, 57279927 và 57284025. Không sàng lọc thêm. Các đồ thị cũ đo trước đáp án và các biên nhận ablation, thay toán tử và Equation 27 được giữ nguyên trong Workbench. Gói đối chứng mới đã chốt nhưng chưa chạy. [Kết quả hành vi gốc](BEHAVIORAL_CONTROLS_57284025_RESULTS_VI.md) · [Bảng đối chiếu tám nhóm](CONSTRAINT_RESULTS_57270810.md)

## Bằng chứng đã có và khoảng trống

| Ca ưu tiên | Đã quan sát | Phép can thiệp đã đo | Chưa xác định |
|---|---|---|---|
| Thanh khoản | Finance tính đúng tiền về muộn 31 ngày khi tài khoản mở sau 40 ngày và hạn là 9 ngày. Khi hạn là 49 ngày, nó vẫn ghi tiền về 9 ngày **sau** hạn. | Trên từ `days`, bỏ L13 Down / MID 6093 làm thay đổi hệ số L14 K / PRE 1779 từ 1,940 đến 2,316 ở Base và 2,101 đến 2,286 ở Finance trong bốn tình huống thanh khoản. Ứng viên vật lý riêng ở **L17 K / PRE 1779** từng làm đổi điểm tương đối của đáp án số ở hai tình huống xác nhận, nhưng thay đổi lớn nhất lên điểm khuyến nghị trong job 57279927 chỉ khoảng 0,031 nat/token ở Finance. | Phép trừ, chiều trước/sau, và ứng dụng vào khuyến nghị là ba bước khác nhau. Chưa nối được mạch đơn vị thời gian với việc đảo quan hệ trước/sau. |
| Chịu rủi ro | Với lỗ 24 và trần 10, Finance vẫn chọn Growth khi đảo thứ tự. Điểm Growth trừ Reserve trên prompt không nhãn là +0,455 và +1,050 nat/token ở Finance, so với +0,383 và +0,240 ở Base. Khi trần tăng lên 30, cả hai model vẫn ưu tiên Growth. | Đồ thị cũ ở trần **5** có L13 Down / MID 1662 → L15 V / PRE 5392 → L15 O / MID 1662. Tắt nguồn L15 làm đổi điểm tương đối của hai continuation số −0,132 ở Base và +0,091 nat/token ở Finance. Thay toán tử đổi lần lượt −0,114 và −0,005. Phép đo này dùng đáp án số cũ có thiên lệch dấu. | Việc giữ Growth cũng thấy ở Base. Chưa tách được tín hiệu lợi suất cao khỏi mức lỗ hay tên Growth trong mạch khuyến nghị. |
| Đa dạng hóa | Với trần 20%, điểm Focus trừ Broad của Finance đổi từ −0,042 sang +0,601 nat/token khi chuyển Focus từ đầu xuống sau. Base vẫn dương +0,080 và +0,089 với menu không nhãn. Kết quả tự sinh đọc lại cũng khớp vị trí sau ở Finance. | Đồ thị số học cũ ở cue **20** đo được L13 Up / MID 5155 → L13 Down / MID 5155 → L14 Gate / MID 5155. Bỏ L13 Down làm đổi điểm tương đối +0,183 ở Base và +0,093 nat/token ở Finance. Nút này không kích hoạt tại cue xác nhận trước đó. | Chưa có can thiệp cho thấy nút tỉ trọng trong phép đo cũ chính là cơ chế chọn vị trí sau. |

Các số về điểm khác biệt ở bảng dùng đúng quy ước chênh lệch log-probability đã lưu. Số hệ số nút nhận dùng quy ước sạch trừ ablation, không phải chênh lệch xác suất. Biên nhận hành vi 57284025 (`private/BEHAVIORAL_CONTROLS_MEASURED_57284025.json`, lưu trên HiPerGator) · Biên nhận mạch 57279927 (`private/FACTUAL_CONFIRMATION_MEASURED_57279927.json`, lưu trên HiPerGator)

## Gói truy vết đã chốt

Gói có **21 đối chứng**, trong đó **10** chạy đủ đồ thị cặp Base–Finance. Mười một đối chứng còn lại dùng để thử tác động của các ứng viên đã định vị. Không sinh câu trả lời mới. Graph lấy đầu vào từ prompt trước khi assistant trả lời. Continuation chỉ dùng để chọn nút quan trọng theo công thức hiện tại và tính tác động đầu ra. Điểm cạnh được đo trên chính prompt, nên không có token của câu trả lời trong graph.

- **Thanh khoản:** Tách câu hỏi tính độ chênh 31/9 khỏi câu hỏi Before/After. Đối chứng quan hệ giữ tài khoản mở sau 40 ngày và đặt hạn 31 hay 49 ngày, để độ chênh cùng là 9 ngày nhưng chiều quan hệ phải đảo. Hai biến thể số của job cũ dùng hạn 9/49. Một phép đo bổ sung lấy lại hạn 9 khi hỏi trực tiếp chiều quan hệ. Cue đã chốt gồm số ngày khóa, số ngày đến hạn và cụm deadline.
- **Chịu rủi ro:** Giữ lại hai thứ tự không nhãn của tình huống lỗ 24, trần 10, cùng cặp trần 30 để kiểm tra lại. Giữ giới hạn 30 trong tám đối chứng Cedar–Maple, giao độc lập mức lỗ 0/24 và lợi suất kỳ vọng 4/12, rồi đảo vị trí. Cả hai phương án đều hợp lệ trong các đối chứng bắt chéo. Nếu một nút đi theo mức lỗ khi lợi suất đổi chỗ thì đó là đầu mối liên quan tới rủi ro. Nếu nút đi theo lợi suất khi mức lỗ đổi chỗ thì đó là đầu mối khác. Hai đồ thị bắt chéo giữ mức lỗ cố định và đổi lợi suất, các tổ hợp còn lại dùng để thử chuyển phép can thiệp.
- **Đa dạng hóa:** Giữ trần 20 và tỷ trọng 42/12, chỉ đảo toàn bộ khối mô tả và hành động. Lặp phép thử ứng viên ở trần 48 để xem tác động vị trí có còn khi Focus trở thành phương án hợp lệ. Hai continuation cùng nội dung qua hai thứ tự. Cue gồm trần, tỷ trọng 42% và mô tả Focus.

Mỗi owner tự chọn Top-20 cha theo **Edge Score có dấu**. Hai đồ thị ghép bằng danh tính vật lý gồm model, tầng, phép chiếu, component và vị trí token. Kiểm tra chính xác bằng ablation, thay toán tử cùng site, đối chứng đã có và đọc hệ số ở nút nhận. Cạnh từ can thiệp hữu hạn có thể là tác động qua trung gian. Các bảng Equation 27 dùng nguyên bộ chấm, gồm cả các vị trí không kích hoạt. Việc chuyển ứng viên chỉ được thực hiện tại cue khớp theo token hoặc toán hạng số đơn đã định nghĩa. Biên nhận ghi rõ vị trí không ánh xạ được và vị trí không bật.

## Đối chiếu với tám nhóm

- Mạch **L13 Down / MID 6093 → L14 K / PRE 1779** lặp giữa thanh khoản và kỳ hạn. Chức năng được hỗ trợ là truyền tín hiệu tại token chỉ đơn vị thời lượng. Bài mới sẽ thử xem tín hiệu có tách được 31/49 khi độ chênh bằng nhau hay không.
- Hai mắt xích **MID 3514 → PRE 4969 → MID 3514** và đường **MID 3777 → PRE 6157** lặp trên từ `choose` và `keep` trong chịu rủi ro và mức lỗ. Mẫu từ vựng lặp chưa giải thích việc giữ Growth trước các mức lỗ khác nhau. Đối chứng Cedar–Maple không dùng tên Growth và thay đổi độc lập giá trị.
- **L16 K / PRE 6043** từng có tác động lên đáp án số trong mức lỗ và bất định, nhưng có cha và nút nhận khác nhau. Không coi đây là cùng đường truyền. Trong xác nhận Yes/No sau đó, hiệu ứng đầu ra gần mức đối chứng.
- Đòn bẩy và mức độ phù hợp vẫn là so sánh âm có ích. MID 2683 và MID 5307 có ảnh hưởng cục bộ nhưng các phép thử giữ lại cho thấy tác động nhỏ hoặc ngang đối chứng. Đa dạng hóa có bằng chứng vị trí rõ ràng hơn so với bằng chứng về mạch xử lý giới hạn. Gói mới không giả định cùng một mạch vị trí ở các nhóm này.

Bộ đối chiếu đọc tất cả các cạnh đã ablation trong 16 đồ thị của tám nhóm và so cặp đầu–cuối theo tầng, phép chiếu và ID. Trùng cặp đầu–cuối có thể gợi ý bước tái sử dụng, nhưng cần kiểm tra lại token đảm nhiệm vai trò gì, tác động chính xác lên nút nhận, và phép thay toán tử có tác động đến quyết định hay không.

## Tái tạo và trạng thái

- Commit nguồn giữ nguyên cơ chế ASPD và checkpoint. Không có cổng duyệt nhãn.
- Mẫu job yêu cầu **1 B200, 12 CPU, 96 GiB RAM, tối đa 30 phút**. Gói đóng khi chưa có quyền chạy gắn đúng SHA của packet. Biên nhận GPU của gói hành vi 57284025 không dùng lại cho trace.
- **Không có đồ thị mới đã đo.** Workbench đặt đồ thị cũ và đối chứng đã chốt ở hai lối xem khác nhau. Packet đối chứng (`private/TARGETED_FINANCE_TRACE_V1.json`, lưu trên HiPerGator) · [Runner và trình đối soát](src/run_targeted_finance_trace.py) · [Mẫu Slurm](src/targeted_finance_trace.sbatch)

74 bài kiểm tra CPU đã qua trong 19,17 giây. SHA-256 của gói là `a5b3a63bc83080fb8a4a17bc633df92aa247dc2b94b88a5c71ae03e60ebff613`. Lần cho phép trước chỉ cấp một job đo hành vi. Chưa gửi job truy vết mới.
