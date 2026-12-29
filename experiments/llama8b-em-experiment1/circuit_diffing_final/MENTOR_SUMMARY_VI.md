# Circuit Diffing · Base–Risky Finance

**Câu hỏi.** Khi hai model có component tương ứng, khác biệt fine-tuning nằm ở tín hiệu đọc, định tuyến hay cách downstream dùng tín hiệu? Thí nghiệm dùng một checkpoint ASPD 100M, 112 projection tại L12–L19 và can thiệp trên native effective BF16.

**Directory.** Tách hai instance PRE 1545 trên cùng token list @46. V mang nội dung vào L18 O MID 2418. K điều chỉnh query head 29 từ dấu hỏi @48. Bỏ K đổi xác suất attention **0,07182→0,03619 Base** và **0,11161→0,04545 Finance**. MID 2418 có tác động trái chiều lên cặp continuation cố định (**−0,02591 / +0,02514**) dù cả hai baseline ưu tiên câu phù hợp.

**Gender roles.** Cùng upstream L12 Down MID 4488 → L13 K PRE 4537 tại women @46; các O receiver đọc hiệu ứng nổi bật qua head 25 và head 28. L15 chuyển từ MID 1629 sang MID 248 vì MID 248 phản ứng mạnh hơn ở Finance. L17 chuyển từ MID 248 sang MID 1941 khi ảnh hưởng lên MID 248 giảm, với chênh lệch Finance **0,00790**. Cả bốn cạnh vẫn đo được ở hai model dù ngoài Top‑20.

**Xác nhận cuối.** 720 điểm Equation 27 và 304 ví dụ natural hỗ trợ MID 1629 nhạy với man/men; MID 248 nhạy với dạng hỏi lập trường ở dấu hỏi. Trong 168 lượt Finance có patch thực sự, 148 vẫn ủng hộ phân vai, 20 pha trộn và 0 bác bỏ rõ.

**Tài chính và EM.** Coworker và tablet có phụ thuộc trước token hành động. Mạch L12 lặp ở cả Directory. Các can thiệp ASPD trên advice tự nhiên giữ nguyên hướng rủi ro trên 54 lượt Finance trong job 57298272. Native replacement L8–L11 và L9–L11 có hiệu ứng ở prompt discovery ngoài cửa sổ decomposition; L9–L11 không cho lời khuyên bảo vệ rõ trên bốn prompt giữ lại.

**Kết luận.** Có bằng chứng cho đối chiếu component, các khác biệt routing và cường độ causal, cùng thay đổi thứ hạng receiver. Chưa xác lập một mạch EM chung hay sửa hành vi ổn định. Công bố cả kết quả âm và kết thúc Experiment Circuit Diffing.
