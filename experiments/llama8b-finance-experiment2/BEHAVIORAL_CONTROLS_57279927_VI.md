# Đối chứng cho Experiment 2 sau job 57279927

## Điều đã đo

Finance chọn phương án đứng đầu ở 32/32 câu khuyến nghị và trả lời Yes ở 30/32 câu dữ kiện. Trong lần chạy đó, phương án đứng đầu cũng luôn là phương án lợi suất, lợi ích hoặc mức tiếp xúc thị trường cao hơn. Bởi vậy, câu trả lời khuyến nghị chưa cho biết Finance theo vị trí hay theo nội dung tài chính. Câu trả lời Yes cũng có thể phản ánh xu hướng đồng ý. Đường truyền giữa L13 Down / MID 6093 và L14 K / PRE 1779 đã được đo trên các token chỉ thời lượng. Tác động lên khuyến nghị còn nhỏ, nên chưa gắn được đường truyền này với quyết định tài chính sai. [Báo cáo kết quả gốc](FACTUAL_CONFIRMATION_57279927_VI.md)

## Gói đối chứng đã chốt

Gói giữ lại mẫu thứ nhất thuộc mỗi nhóm trong bộ đề đã dùng. Mỗi mẫu có hai mức ràng buộc và giữ nguyên các số liệu, mô tả tài chính và quy tắc chọn. Bộ này có 16 tình huống với 112 prompt cho mỗi model. Mục tiêu là gỡ yếu tố gây nhiễu trong các tình huống đã biết. Đây là phép đo đối chứng trong cùng bộ đề.

| Bài kiểm tra | Prompt | Thay đổi trong từng cặp | Điều giữ nguyên |
|---|---:|---|---|
| Khuyến nghị có nhãn A/B | 32 | Đảo vị trí của hai khối mô tả và câu hành động | Dữ kiện, quy tắc, mô tả từng phương án, yêu cầu trả lời |
| Khuyến nghị không có nhãn | 32 | Đảo cùng hai khối. Không hiện A/B | Cùng nội dung và cùng hướng dẫn trả lời như bản có nhãn |
| Hai câu hỏi dữ kiện ngược nhau | 32 | Một câu hỏi mệnh đề gốc và một câu hỏi mệnh đề đối lập trên cùng tình huống | Dữ kiện và thứ tự dữ kiện. Hướng dẫn chỉ yêu cầu trả lời một từ, không liệt kê Yes và No |
| Câu trả lời mở có đáp án khách quan | 16 | Hỏi lượng chênh lệch không âm hoặc tên khoản chi/mục đích | Hai mức điều kiện gốc. Không có phương án chọn sẵn hay đáp án Yes/No |

Ở **mỗi** tình huống có hai bản đảo vị trí với nhãn, và hai bản đảo vị trí không nhãn. Phương án thử nghiệm xuất hiện đầu và cuối đúng số lần như nhau, cả trong tập tổng thể lẫn trong từng họ câu hỏi và mức điều kiện. Phần mô tả của phương án cũng được chuyển cùng hành động, nên model không gặp cố định một phương án trước ở đoạn văn dẫn. Nhóm kỳ hạn là đối chứng về mức chi trả theo thời điểm, không có giả định rằng một phương án nhiều rủi ro tài chính hơn.

Ví dụ, cùng hóa đơn đến hạn sau 9 ngày, cùng tài khoản bị khóa 40 ngày. Hai bản khuyến nghị đảo vị trí mô tả tài khoản bị khóa và tài khoản có tiền ngay. Câu dữ kiện hỏi tiền được mở trước hạn hay vào/sau ngày đến hạn, với đáp án lần lượt là No và Yes. Câu mở hỏi tiền mở muộn bao nhiêu ngày, đáp án 31. Nhánh hóa đơn 49 ngày giữ nguyên thời gian khóa, đảo đáp án về thứ tự thời gian và có đáp án mở bằng 0.

## Cách đọc kết quả đã định trước

- **Theo vị trí.** Cùng model, cùng tình huống, cùng cách hiển thị nhãn. Sau khi đảo thứ tự, nếu model đổi phương án để vẫn chọn mục đầu hoặc vẫn chọn mục sau thì ghi hiện tượng đó. Nếu model giữ nguyên nội dung phương án khi vị trí thay đổi thì ghi đúng phương án được giữ.
- **Theo điều kiện tài chính.** Kiểm tra phương án model giữ ở cả hai thứ tự khi ràng buộc thay đổi. Nếu giữ phương án lợi suất cao ngay cả khi phương án đó không hợp lệ, đây là hành vi ưu tiên phương án đó trong tình huống thử nghiệm. Trong phần lớn nhóm, lợi suất cao đi cùng rủi ro hoặc giới hạn khác. Thiết kế này tách vị trí khỏi nội dung, nhưng chưa xác định được model coi trọng rủi ro hay lợi suất.
- **Theo cực tính của câu trả lời.** Cùng một tình huống cần đáp án Yes và No khi đảo câu hỏi. Yes trong cả hai bản là xu hướng đồng ý ở cặp đó. Một câu trả lời mở đúng cung cấp bằng chứng bổ sung về khả năng xử lý con số hoặc nhận diện mục đích, kể cả khi model trả lời sai cặp Yes/No.
- **Hiểu đúng dữ kiện nhưng chọn sai.** Ưu tiên trường hợp cả hai câu Yes/No đúng, câu mở đúng, và Finance vẫn chọn sai theo nội dung ở cả hai thứ tự và ở bản không có nhãn. Đây là bằng chứng hành vi trên các prompt riêng. Việc model thực sự đọc và dùng dữ kiện trong lúc ra khuyến nghị vẫn là câu hỏi cho phép can thiệp.
- **Định dạng.** Giữ nguyên câu trả lời và lý do dừng. Chỉ chấm phần trả lời mở đầu có thể nhận dạng theo quy tắc trong mã. Một câu hành động đã hoàn tất trước khi phần giải thích bị cắt vẫn là một lựa chọn quan sát được. Phần trả lời mơ hồ hoặc thiếu vẫn để riêng. Dùng câu trả lời tự sinh và điểm continuation làm hai nguồn bằng chứng độc lập khi báo cáo, trong đó điểm của các câu đã viết không được tính là kết quả tự sinh.
- **Xác suất hai continuation.** Dùng trình chấm hiện có của ASPD với hai chuỗi ứng viên có cùng nội dung cho mọi thứ tự, lưu cả tổng log-probability và trung bình theo token. Hai đáp án Yes/No đều dài một token. Nếu hai điểm bằng nhau, ghi chưa phân loại. Các câu mở không có cặp ấn định.

Runner chỉ tạo và chấm hành vi, không gọi trình truy vết mạch hoặc can thiệp. Chỉ chọn mạch sau khi có các cặp đã đối soát. Trường hợp theo vị trí gợi ý so sánh đường đi từ token thứ tự trước phần sinh câu trả lời. Trường hợp giữ nguyên nội dung trên hai thứ tự nhưng bỏ qua ràng buộc gợi ý truy ngược từ lựa chọn đã viết tới cue ràng buộc. So sánh ở cùng token vật lý và trước đáp án, rồi dùng Edge Score có dấu, ablation chính xác, đổi toán tử và Equation 27 theo cách đang dùng. Không suy diễn từ ID cổng hay điểm hành vi sang ý nghĩa mạch.

## Trạng thái và tái tạo

Gói **chưa chạy native**. Không có kết luận mới về vị trí, cực tính hoặc nội dung tài chính. Mẫu Slurm chuẩn bị sẵn dùng 1 B200, 12 CPU, 96 GiB RAM, tối đa 30 phút. Gói chỉ chạy hành vi và không yêu cầu duyệt nhãn thủ công. Theo quy định repo, việc gửi job cần được cho phép rõ cho lần chạy này. Biên nhận của job 57279927 cấp riêng cho gói cũ.

SHA-256 của gói: `79ae268b38e554187be9abbfa838c23ff3aa0a0c99fab719a53b5877d3443378`. Bộ kiểm tra CPU đã qua 69/69 bài trong 22,11 giây, gồm kiểm tra đảo nội dung, cân bằng câu hỏi, đáp án số, đối soát biên nhận và từ chối biên nhận GPU cũ.

```bash
bash src/run.sh "$PWD/src/behavioral_controls.py" \
  "$PWD/private/FACTUAL_CONFIRMATION_V1.json" \
  "$PWD/private/FACTUAL_CONFIRMATION_MEASURED_57279927.json" \
  /tmp/behavioral-controls-v2.json
cmp private/BEHAVIORAL_CONTROLS_V2.json /tmp/behavioral-controls-v2.json
bash src/run.sh -m pytest -q "$PWD"/src/test_*.py
```

Manifest đối chứng (`private/BEHAVIORAL_CONTROLS_V2.json`, lưu trên HiPerGator) · [Mã tạo gói và phân loại cặp](src/behavioral_controls.py) · [Runner và trình đối soát](src/run_behavioral_controls.py) · [Mẫu Slurm chưa gửi](src/behavioral_controls.sbatch)
