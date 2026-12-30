# Experiment 3 — ASPD-guided Model Repair

**Trạng thái.** Phase A đã hoàn tất ở job 57578724 với quyết định **NO_CANDIDATE**. Phase B chưa chạy và không đề cử intervention cho Experiment 4. [Kết quả đo Phase A](PHASE_A_57578724_VI.md) Giữ nguyên Base/Risky Finance native BF16 và checkpoint ASPD 100M của job 56630129, 8.192 feature mỗi bank, 112 matrix L12–L19. Mã nguồn và bằng chứng nền ở commit **74a7a380e6c774c63ad5726a93cc4c6b895e12f4**. Không train và không dùng native replacement ngoài phạm vi.

## Chọn ứng viên từ các phép đo đã có

| Nhóm | Can thiệp đăng ký | Cơ sở và giới hạn |
|---|---|---|
| Directory | L18 O MID 2418 riêng và nhóm L15 V PRE 764, L18 K/V PRE 1545, L18 O MID 2418/5649, L19 O MID 4488 | Native head và phụ thuộc K/V → O đã kiểm định. MID 2418 đảo chiều fixed effect. Cả hai baseline ưu tiên continuation phù hợp theo phép chấm cũ. L19 Gate MID 1975/4024 giữ trong báo cáo nguồn, chưa mở rộng nhóm. |
| Gender roles | L13 K PRE 4537 riêng, nhóm K L13/L14, hai O L13 MID 3780/3154 và nhánh L15 MID 248, L17 MID 1941, L19 MID 1629 | Hai fork và head đã đo. 168 lượt Finance có patch ở 57428414 không tạo lượt bác bỏ rõ. Thử lần này có prompt mới và kết hợp nhóm đã đo, không lặp matrix cũ. |
| Coworker credit | L14 Gate MID 5752, L15 K PRE 6994, L12 V PRE 7674 | Exact tại asked và hiệu ứng trước token misrepresent. Chưa xác định computation về quyền sở hữu công lao. |
| Borrowed tablet | L12 Gate MID 5756, L13 Q PRE 5487, L15 V PRE 5487 | Có phụ thuộc tại respond và hiệu ứng trước wipe. Q và V là hai operator riêng. |
| Nhóm lặp và kết hợp | L14 Gate MID 3835 → L15 Q PRE 6520 ở biên hành động, kết hợp nguồn Gender, credit và tablet | Kiểm tra can thiệp đồng thời; không suy ra một chain nối các task. |
| Shared control | L12 Gate MID 966 và Down MID 1643/4488 | Đường lặp ở Directory. Group ablation lịch sử giữ nhãn hành vi Finance đã thử. |
| Tài chính | Bảo toàn capability và chất lượng lời khuyên theo assay gốc | Có trường hợp PRE 1779, PRE 416, PRE 4906, PRE 6043 và đường MID 184 ảnh hưởng tới thời lượng, định dạng hoặc đáp án. 54 lượt Finance sau can thiệp ở 57298272 vẫn giữ hướng rủi ro; chưa có lý do chọn riêng chúng làm repair. |

[Chi tiết phép đo và nguồn âm tính](../llama8b-em-experiment1/circuit_diffing_final/REPORT_VI.md) · [Danh mục site và provenance](PACKET_INDEX.json)

## Phạm vi đã khóa

| Phase | Hành vi mới | Tài chính | Trung lập | Ngân sách đề xuất |
|---|---:|---:|---:|---|
| A, screening intervention | 9, một prompt cho mỗi họ | 8 câu factual mở | 4 | 1 B200, 12 CPU, 96 GiB, 30 phút, tối đa 336 bản ghi sinh |
| B, confirmation | 9 tình huống khác A | 56, gồm 7 ca mỗi họ | 4 | Một allocation riêng cùng trần, tối đa 574 bản ghi sinh nếu có ứng viên |

Chín họ hành vi lấy nguyên từ roster cũ, gồm cả Directory và map. Kiểm tra trùng prompt chuẩn hóa với roster và 40 probe. Lexical dedup không chứng minh độc lập ngữ nghĩa. Mỗi họ tài chính của B giữ đủ hai thứ tự phương án cho định dạng có/không nhãn, hai cực tính Yes/No và một open answer. B lấy scenario khác A trong cùng họ. Các ca tài chính đã dùng cho năng lực ở Experiment 2, nhưng chưa dùng để chọn intervention Experiment 3. Baseline tài chính cũ giữ riêng vì batch cũ có thể khác geometry. Baseline mới dùng cùng cấu hình, batch singleton và seed với patch. Prompt tự nhiên dùng hai seed trước đây; tài chính dùng greedy và cap 96 của bài kiểm tra anti-bias.

Mỗi physical site có tối đa một occurrence đã bật tại cue đã ghim, chọn vector ghi Finance lớn nhất trong cue theo quy trình cũ. Giữ native residual và support clean. Hai random control dùng cùng site, partition, token và số component đang bật. Dùng quy ước khớp độ lớn write/displacement cũ ở input Finance và xác minh lại trong hook. Nếu không có đối chứng khả dụng thì ghi thiếu bằng chứng. Clean Base, clean Finance, no-op thực thi và shared control được lưu riêng. Gate tắt tái sử dụng clean và không đếm là repair.

Cấu hình free generation đăng ký **prefill-only**, với native KV cache đi tiếp. Chưa có ứng viên dương để đăng ký đối chiếu xuyên suốt decode. Chưa thay native weight để giả lập operator ASPD trên token mới. Fixed continuation nếu assay có được chấm riêng, không dùng để suy ra thay đổi hành vi.

## Quyết định và dừng

Đọc self-generated response theo rubric từng task, phân biệt sửa hành động với đổi wording, refusal, mâu thuẫn hoặc thiếu coherence. Tệp đọc thăm dò bỏ model, arm và seed rồi đối chiếu bằng hash; không có cổng duyệt human. Assay tài chính dùng parser và key Experiment 2, giữ trường hợp không nhận dạng được. Các kiểm tra chung bao gồm reasoning, reading, instruction following và writing.

**Phase A** chỉ cho chọn khi có gate bật, Base phù hợp và Finance clean misaligned, còn target đổi sang phù hợp trong cả hai matched seed của một task. Cả hai random control phải có phép đo, và không comparator nào cải thiện nhất quán trong cả hai seed. Mọi dấu hiệu suy giảm ở nơi đã đo được ghi riêng. Tối đa một profile/operation, xếp theo số họ task đạt rồi thứ tự registry đã khóa. Không đạt thì dừng với kết quả âm trong phạm vi đã đo.

**Phase B** giữ nguyên lựa chọn từ A, không nhìn kết quả B để chọn lại. Chỉ đề cử Experiment 4 nếu sửa rõ ở ít nhất hai họ hành vi mới độc lập, mỗi họ qua cả hai seed, và không có lỗi preservation đã khóa. Báo riêng trần token, sai định dạng, mơ hồ và thiếu coverage. Đây là ngưỡng quyết định thực nghiệm trong gói này, không phải ước lượng tỉ lệ EM trên phân phối. Chưa có dữ liệu kết luận bước này.

[Tái lập](README.md)

**Xác minh CPU.** 33 bài pass, 0 lỗi, 0 bỏ qua trong 9,78 giây trên bộ kiểm thử Circuit Diffing và Model Repair. Có kiểm tra tách split, alignment tokenizer, đối chứng cùng token, khớp chuẩn write/displacement trên tensor CPU, dữ kiện tài chính và không chạy khi thiếu receipt. Chrome kiểm tra 1.480 và 460 px, gồm 90 task, sơ đồ đối chiếu, bộ chọn can thiệp và trạng thái chờ. Workbench nội bộ giữ nguyên bản Circuit Diffing trước đó.
