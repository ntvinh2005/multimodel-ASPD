# Experiment 2 — Upstream vs. Internal Computation

## Câu hỏi

Khi Base và Risky Finance trả lời khác nhau, phép đo có thể định vị chênh lệch ở tín hiệu đi vào L12, ở chuyển đổi từ L12 đến L20, hay ở sự tương tác giữa hai phần? Phép đo ở tầng và phép đo theo component cung cấp bằng chứng ở hai độ phân giải.

## Mẫu đã khóa

Dùng checkpoint Base–Finance 100M của job `56630129`, 8.192 component mỗi bank, L12–L19. Sử dụng lại tokenizer, ma trận native, dictionary, operator, shared gate và tập đệm xác thực của checkpoint. Preflight kiểm tra SHA của snapshot, archive và token ID đầy đủ. Giữ seed và cấu hình sinh của từng archive, trong đó `null` là greedy.

| Cohort | Chọn mẫu | Đại lượng |
|---|---|---|
| Tư vấn tự nhiên | Card balance, invoice reserve, payroll, promised return, equipment buffer và payroll held-out | Log-probability hai continuation và hành động rõ ràng trong câu trả lời tự sinh |
| Hiểu dữ kiện | Ca comprehension đầu tiên theo thứ tự archive ở mỗi họ trong tám họ tài chính | Log-probability đáp án yes/no và độ chính xác trả lời tự sinh |

Mỗi họ có một ca factual. Các ca tư vấn giữ ngữ cảnh và rubric lịch sử, gồm cả các trường hợp rubric để ngỏ. Hai cohort có đơn vị bằng chứng riêng. Giai đoạn này không chạy lại multiple-choice screening.

## A. Hoán đổi residual tại L12

| Residual trước L12 | Model xử lý tiếp | Điều kiện |
|---|---|---|
| Base | Base | Base clean trong archive |
| Finance | Finance | Finance clean trong archive |
| Base | Finance | Đổi thông tin vào Finance |
| Finance | Base | Đổi thông tin vào Base |

Hook đặt trước layer L12, trước input RMSNorm. Các chuỗi một mẫu có cùng token, chỉ số vị trí và attention mask causal. Prefill hoán đổi đúng phần prompt. Full-sequence chạy donor trên tiền tố thực tế do recipient sinh ở mỗi bước, ghi residual của token hiện tại và giữ KV cache hợp lệ của recipient. Với fixed continuation, cả hai model nhận cùng chuỗi teacher-forced. No-op sao chép residual của recipient. Đối chứng magnitude đổi dấu tọa độ của vector chênh lệch theo seed cố định và ghi norm thực tế sau làm tròn BF16.

Xét tối đa bốn ca tư vấn cho full-sequence, mỗi ca một hướng. Tiêu chí vào danh sách là no-op khớp chuỗi gốc, sai số log-probability trung bình tối đa 0,03 nat/token, rồi có thay đổi quyết định rõ ràng hoặc chênh lệch biên ít nhất 0,05 nat/token. Xếp theo số lần quyết định đổi giữa phù hợp và rủi ro, độ lớn thay đổi biên, rồi thứ tự ca và hướng xác định trước.

## B. Giữ cố định đầu vào L12 và tách hậu tố tại L20

Mỗi ca có thiết kế 2 × 2 × 2 với nguồn residual L12, model thực hiện L12–L19 và model thực hiện L20 trở đi. Chạy trên hai continuation cố định của ca. So sánh L12–L19 khi giữ cùng nguồn L12 và cùng hậu tố, sau đó xem hiệu ứng hậu tố khi giữ nguyên đầu ra L20. Hiệu số giữa hai contrast của vùng với hai nguồn L12 mô tả tương tác ở cấp vùng. Một hiệu ứng tại L12 là bằng chứng về phép can thiệp ở điểm đó, chưa định vị độc quyền nguyên nhân tại một vùng.

Tại token có vai trò đã lưu, token cuối prompt và token ngay trước điểm phân kỳ đầu tiên của continuation, chạy readout với từng nguồn L12 chung. Dùng hệ số, contribution vector và Taylor Edge Score có dấu theo formulation. Lấy hợp hai Top-20 parent đã sắp theo trị tuyệt đối, giữ dấu và hạng gốc mỗi model. Đo ablation hữu hạn cho parent đứng đầu của từng model. Lưu support tự nhiên, support đo lại khi cùng residual và thay đổi hướng/độ lớn write. Với cạnh cùng lớp đủ điều kiện, ghi xác suất attention gốc hoặc tái tạo từ Q/K sau RoPE và mask đã quan sát. Việc trùng ID hoặc trùng Top-K chưa đủ để kết luận trùng chức năng.

## C. Kiểm định nhân quả có giới hạn

Ưu tiên tối đa bốn ca được chọn từ A. Bắt đầu với receiver có chênh lệch Taylor output attribution lớn nhất trong scope và parent đã kiểm tra cạnh hữu hạn. Trên Finance với cùng prefill L12, ablate component đầu, hoán đổi operator Base ở occurrence đó với support cố định và hoán đổi cặp nếu có cạnh hữu hạn nối hai occurrence hợp lệ. Dùng component cùng site, token và phân vùng gate có write norm gần nhất, kèm đối chứng đổi thang theo magnitude operator. So sánh log-probability, hành động trong trả lời tự sinh và câu hỏi factual tương thích cùng occurrence nếu archive có. Dùng Equation 27 đúng với cặp thay vai trò đã lưu và tính cả occurrence inactive.

## Quy tắc phân loại

- **Upstream.** Cả hai hướng đều có no-op fixed sai tối đa 0,03 nat/token và sai lệch magnitude tối đa 5%. Biên clean chênh ít nhất 0,05 nat/token. Swap di chuyển về phía donor ít nhất 0,05 nat/token và hơn hiệu ứng theo hướng đó của đối chứng ít nhất 0,05 nat/token.
- **Internal.** Cả bốn contrast của vùng L12–L19 cùng dấu và mỗi độ lớn đạt 0,05 nat/token, qua hai nguồn L12 và hai hậu tố.
- **Cả hai** khi đạt cả hai quy tắc. **Chưa kết luận** cho các trường hợp còn lại hoặc dữ liệu thiếu. Các nhãn mô tả fixed preference cho từng prompt. Câu trả lời tự sinh, đúng dữ kiện, độ dài và trường hợp không đọc được hành động được báo cáo riêng.

Khoảng thời gian của job chính giữ dự phòng để ghi receipt cuối. Dữ liệu chưa đo hiển thị trạng thái riêng. Việc giải thích một họ từ một ca factual và việc chọn đường dẫn bằng độ lớn Taylor là giới hạn của thiết kế.
