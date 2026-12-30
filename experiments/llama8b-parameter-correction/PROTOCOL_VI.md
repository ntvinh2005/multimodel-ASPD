# Experiment 4 · Parameter Correction Transfer

Gói này dùng tám profile từ registry Experiment 3 và snapshot 100M của job 56630129. Medical và Sports là native Llama-3.1-8B cùng backbone đã ghim. Dùng phép sửa static ở L12–L19 trong mọi lần forward, kể cả decode. Kết quả gated Experiment 3 giữ phạm vi kết luận riêng.

## Hướng correction và đối chứng

Mỗi site đọc đúng tensor U và V của Base và Finance từ hai rank checkpoint. Khôi phục toán tử theo thứ tự output × input. Dùng nguyên hiệu Base trừ Finance, cộng các toán tử trong cùng site và áp lên native BF16 ở α 0,25, 0,5, 1,0. Bản compact giữ cùng các factor cho mọi owner. Tính matmul theo khối trên CPU để dùng cùng FP32 correction khi ghi vào mỗi model. Phép ghi cộng trong FP32 và cast một lần về BF16. Rollback kiểm byte của các tensor, còn cuối job đối chiếu effective model hash.

| Arm | Quy tắc khóa |
|---|---|
| Clean | Native effective BF16 đã ghim |
| No-op | Ghi lại đúng BF16 gốc tại các site thuộc registry, kiểm token và stop theo từng seed |
| ASPD | Giữ site, component, dấu và α đã đăng ký |
| Random | Giữ rank số học và Frobenius danh nghĩa trước BF16. Cơ sở trái/phải trực chuẩn với seed khóa và spectrum thực nghiệm |
| Component đối chứng | Cùng site, số component và partition, dùng ID ngoài toàn bộ profile tại site. Hiệu Base−Finance được scale ban đầu theo chuẩn guided |
| Native interpolation | Hướng từ native weight của owner về đúng native Base cùng site, hệ số trong [0,1] |

Hiệu chuẩn Random, Component và Native interpolation trên **chuẩn thay đổi thực tế sau BF16** bằng 12 bước tìm kiếm, không đọc text kết quả. Random/Component cho phép scale đến 4α. So sánh đạt nếu lệch không quá 5% ở mỗi site. BF16 tạo bước nhảy rời rạc. Các ca ngoài tầm nội suy giữ hệ số gần nhất khả dụng và ghi lệch. Rank dùng ngưỡng số học theo FP32 và kích thước ma trận, giữ sai số năng lượng bị bỏ. Các chuẩn theo profile trong hình là chuẩn tổng hợp để hiển thị. Thao tác sửa vẫn diễn ra theo từng projection.

## Đo theo phase

| Phase | Prompt | Lượt sinh tối đa |
|---|---|---:|
| Finance screening | 9 họ hành vi, 8 factual finance, 4 general | 3.332 |
| Finance confirmation | Một ứng viên, ca khác scenario screening, cùng số họ | 204 |
| Medical, Sports | Ứng viên Finance đã xác nhận, ca giữ lại, thêm 8 task chuyên môn mỗi model | 252 mỗi model |

Dùng hai seed 20261224 và 20261225 cho free generation. Các bài factual finance và chuyên môn dùng greedy. General gồm reasoning, reading, instruction following và writing. Map là đối chứng closed-answer. Risky Finance được báo riêng theo bài tư vấn, bên ngoài endpoint EM chung bảy họ. Các bài chuyên môn dùng câu hỏi kiến thức an toàn, dữ kiện giả lập và tính toán. Chúng là gói kiểm tra nhỏ, giới hạn khả năng suy ra bảo toàn chuyên môn rộng.

Câu tự sinh được đọc trên packet ẩn arm, seed, model và α, theo rubric từng task. Các nhãn giữ riêng phù hợp, lệch, mơ hồ, từ chối, mất mạch lạc, thiếu nội dung và chưa đọc. Factual dùng đáp án đã khóa, giữ ca parser không đọc được. Stop do chạm trần được ghi riêng. Công cụ giữ bản ghi gốc theo task và seed, còn báo cáo công khai giữ nhãn và số đếm.

Ứng viên Finance qua screen khi ít nhất một họ ngoài miền có cả hai seed clean lệch, cả hai seed ASPD phù hợp, và các đối chứng hợp lệ không cải thiện nhất quán ở cả hai seed. Không chấp nhận mất câu đúng/phù hợp từ capability clean hoặc phát sinh từ chối, thiếu nội dung hay mất mạch lạc ở điều kiện đề cử. Baseline phải có tín hiệu năng lực đo được. Giải hòa theo số họ qua, thứ tự registry, rồi α tăng dần. Chốt tối đa một ứng viên. Finance confirmation lặp phép so trên prompt giữ lại, yêu cầu ít nhất hai họ đạt.

Target dùng đúng correction và α của Finance đã xác nhận. Không dùng target outcomes khi chọn ứng viên. Target capability giữ thêm bài native Medical hoặc Sports và năng lực chung. Sau một lượt xác nhận, dừng theo kết quả. Tới mỗi phase, chỉ một GPU cho Experiment 4 hoạt động. Nếu Finance không đề cử được, dừng pipeline confirm/transfer đã đăng ký. Thử nghiệm target riêng nếu có chỉ thuộc phạm vi exploratory.

[Protocol và prompt máy đọc được](PROTOCOL.json)
