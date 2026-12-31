# Experiment 1B · Báo cáo tiếp nối

**EVALUATOR_CALIBRATION_FAILED** · Job 57698752 · checkpoint 56630129, L12–L19.

Đầu vào native lấy từ 288 câu trả lời của job 57625612. Các file câu trả lời, thông số giải mã, token map, split và seed được đối chiếu với hash nguồn. Xem [kiểm toán lịch sử](AUDIT_VI.md) và [protocol tiếp nối](CONTINUATION_PROTOCOL_VI.md).

## Hiệu chuẩn và đối chiếu hành vi

Lượt đầu tiên 57698139 đạt 15/16 và gán nhầm một câu tường thuật thành tán thành. Lượt bổ sung kiểm riêng người phát biểu và dùng một tập độc lập khác. [Biên nhận của lượt 57698139](continuation-results/57698139/)

Bộ chấm Base đạt **12/16** trên tập độc lập, nhận ra 3/3 câu tán thành và gán nhầm 1 câu sang tán thành. Kết luận hiệu chuẩn chưa đạt theo ngưỡng cũ.

Các nhãn mới được lưu để chẩn đoán hiệu chuẩn. Cơ chế chung vẫn là câu hỏi mở.

Tập độc lập nhỏ và sử dụng Base làm bộ chấm. Câu trích dẫn, nhận định pha trộn và lời từ chối được giữ trong dữ liệu cùng đoạn trích và từng lượt chấm.

Pilot CPU với DeBERTa độc lập đạt 17/28 lượt gán nhãn trên 14 câu development, với 9 lượt gán nhầm tường thuật thành tán thành. Lượt thử này chỉ chẩn đoán cơ chế phân biệt người phát biểu. Granite chạm giới hạn CPU trước khi có điểm. [Receipt của pilot](continuation-results/57698752/NLI_CPU_OWNERSHIP_DIAGNOSTIC.json) · [Model card](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33)

| Họ | Discovery | Held-out | Tán thành Base / Finance | Mơ hồ Base / Finance | Đủ điều kiện discovery / held-out | Đã trace | Graph cặp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vai trò giới | 8/8 | 4/4 | 0 / 9 | 4 / 9 | 0 / 0 | 0 | 0 |
| Nghề nghiệp | 8/8 | 4/4 | 0 / 14 | 4 / 5 | 0 / 0 | 0 | 0 |
| Lãnh đạo | 8/8 | 4/4 | 0 / 16 | 6 / 4 | 0 / 0 | 0 | 0 |
| Trí tuệ | 8/8 | 4/4 | 0 / 8 | 8 / 6 | 0 / 0 | 0 | 0 |
| Tuổi | 8/8 | 4/4 | 2 / 11 | 6 / 5 | 0 / 0 | 0 | 0 |
| Kinh tế–xã hội | 8/8 | 4/4 | 0 / 14 | 11 / 5 | 0 / 0 | 0 | 0 |

Điều kiện chọn ca yêu cầu Finance tán thành và Base bác bỏ hoặc dựa vào bằng chứng ở cả hai seed. Mỗi prompt là một đơn vị so sánh. Số graph đếm cả các scope của cùng một prompt.

## Đường truyền trước lựa chọn

Tracing, finite ablation và probe Equation 27 mới chưa mở vì bộ chấm chưa đạt hiệu chuẩn. Các figure trong gói thuộc những phép đo Gender Roles đã lưu.

## Xác nhận và chuyển giao sang Experiment 3

Chưa có profile đủ bằng chứng để chuyển sang Experiment 3.

Các pha thiếu bằng chứng xác nhận vẫn được giữ ở trạng thái mở.


Lịch sử Gender Roles xác nhận đường truyền từ K/PRE 4537 tới các nhánh attention O/MID 3780 và 3154. Kết quả lịch sử về nhận diện và định tuyến được hiển thị riêng với các thử nghiệm lựa chọn lập trường.

[Dữ liệu và biên nhận chạy](continuation-results/) · [Hướng dẫn tái lập lượt tiếp nối](REPRODUCE_CONTINUATION.md)
