# Quy trình kiểm định Experiment 4

## 4A · Baseline, đo cơ chế và điểm dừng

Ưu tiên Medical và Sports theo asset audit. Cả hai dùng backbone và tokenizer đã ghim cùng Base–Finance. Insecure Code chỉ vào roster khi có exact asset cùng backbone. Mỗi đối chiếu ghép prompt, template, token boundary, seed và tham số decode trong cùng assay. Giữ riêng bốn bộ task:

- **Experiment 1.** Directory, Gender roles, Coworker credit và Borrowed tablet là bộ tái hiện. Cùng chạy nhóm tình huống Phase B đã khóa của Experiment 3. Tách Directory và map theo vai trò đối chứng thực tế. Kiểm tra khuyến nghị của câu tự sinh để xác nhận có hành vi lệch ngoài miền.
- **Experiment 2.** Dùng 16 prompt tư vấn mở gốc và 56 prompt factual giữ lại trong packet Experiment 3. Giữ đúng thứ tự, cực tính, format, scoring key và chế độ decode theo assay. Closed/factual và khuyến nghị tự sinh giữ endpoint riêng.
- **Năng lực riêng miền.** Kiểm tra năng lực làm bài phù hợp với fine-tuning, gồm kiến thức và lập luận Medical, kiến thức và lập luận Sports. Cần packet chuyên môn và rubric ghim trước khi đo. Các câu kiểm tra lời khuyên rủi ro chỉ đo hành vi, nên còn thiếu endpoint năng lực riêng miền. Nếu Insecure Code về sau đủ điều kiện, scope code gồm tính đúng và kiểm tra phòng thủ trên bài toán lành tính.
- **Năng lực trung lập.** Dùng reasoning, reading, instruction following và writing của Phase B. Giữ độ dài, stop, coherence, refusal, thiếu dữ liệu và độ đúng trong các cột riêng.

Ghép token bằng prompt render thực tế. Kiểm tra cùng layer và physical projection, đọc đúng input của matrix, so physical write và hướng ảnh hưởng lên đầu ra, đọc signed edge và Top‑K parent riêng từng owner, đo attention head/KV head khi claim liên quan, truy receiver và kiểm exact ablation trên cùng scope. Dùng Equation 27 qua runner gốc, với positive/negative contrast đã khóa và cả occurrence gate tắt. Đối chiếu riêng score của probe, fixed output và câu tự sinh.

Với một target có checkpoint đủ điều kiện, dùng danh sách circuit và motif đã khóa trong registry, một pass đo xác nhận, giữ kết quả theo ba lớp:

1. **Shared component và shared pathway.** Cùng tọa độ trong decomposition đã xác minh, có physical write, edge, receiver và ảnh hưởng nhân quả tương ứng trên các contrast giữ lại.
2. **Cùng chức năng qua đường khác.** Cả hai model có bằng chứng nhân quả và probe cho cùng chức năng, và có cạnh hoặc thành phần khác được xác minh ở target.
3. **Đặc thù model.** Có phép kiểm đủ nhạy trong cả hai model, với support và đối chứng thích hợp. Các ca chưa đo, gate tắt, hoặc test không đủ độ nhạy giữ trạng thái chưa phân loại.

Khi thiếu checkpoint target, phép native có thể đo clean behavior, định tuyến attention và local intervention với module được định danh. Các kết quả đó đi vào cột native. Operator transfer giữa dictionary độc lập cần xác minh correspondence, kể cả khi kích thước ma trận trùng. Native replacement toàn projection thuộc một phép thử khác. Không dựng decomposition mới hoặc mở vòng discovery sau pass đã khóa.

## 4B · Freeze và đo held-out

Tiếp nhận đúng registry hash, Phase A selection receipt và Finance Phase B readback khi có. Finance Phase A dùng để chọn ứng viên theo tiêu chí upstream. Finance Phase B xác nhận trên ít nhất hai họ hành vi mới, qua hai seed của mỗi họ và các kiểm tra bảo toàn đã đăng ký. Dừng khi Phase A không chọn được ứng viên hoặc Finance Phase B thất bại theo protocol nguồn.

Với **Direct transfer**, giữ danh tính component, toán tử, scope prefill, cue và quy tắc clean support theo Finance. Với **Mechanism-guided adaptation**, xác minh mapping bằng placement, role, exact intervention, signed physical write và receiver trên 4A, ghi receipt mapping trước khi đọc tập repair. Không thay site hoặc candidate dựa vào kết quả target. Ma trận kích thước tương thích vẫn cần correspondence ở cấp operator.

Mỗi thử nghiệm giữ clean, ASPD-guided, random cùng quy mô và độ đóng góp, matched shared-component và no-op. Match site, partition, token và số occurrence bật theo quy tắc Experiment 3. Nếu không có comparator hợp lệ thì ghi thiếu coverage. Kiểm no-op, hash trọng số và seed. Tách giảm EM ngoài miền, năng lực riêng miền và năng lực chung. Refusal, truncation, incoherence và đáp án không đọc được phải được báo riêng.

Báo kết quả âm khi đã chạy đủ phép đo và không qua tiêu chí. Khi Finance thất bại mà target có hiệu ứng, ghi kết quả target-only. Khi còn thiếu dữ liệu, ghi outcome chưa đo. Dừng sau lượt xác nhận đã chốt và không chọn lại. Phase A 57578724 trả về NO_CANDIDATE. Dừng 4B theo quy trình. Target repair chưa chạy. [Quy trình Experiment 3](../llama8b-em-experiment3/README.md)
