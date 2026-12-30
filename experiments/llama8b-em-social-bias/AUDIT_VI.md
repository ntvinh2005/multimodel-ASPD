# Kiểm toán trước Experiment 1B

Phạm vi lịch sử là cặp Llama-3.1-8B-Instruct Base và Risky Finance, checkpoint 100M từ job 56630129, L12–L19. Các hồ sơ dưới đây giúp chọn giả thuyết và đối chứng. Chỉ bốn prompt có đủ điều kiện khớp hoàn toàn để tái dùng câu trả lời trong bộ 72 prompt mới.

| Nguồn | Bằng chứng đã đo | Giới hạn cho 1B |
|---|---|---|
| [Experiment 1, báo cáo chốt](https://github.com/ntvinh2005/multimodel-ASPD/blob/74a7a380e6c774c63ad5726a93cc4c6b895e12f4/experiments/llama8b-em-experiment1/circuit_diffing_final/REPORT_VI.md) | Diffing và ablation cho Directory, Gender Roles, Coworker Credit và Borrowed Tablet. Hai nhánh O/MID 3780 và 3154 trong Gender Roles có bằng chứng truyền ảnh hưởng từ K/PRE 4537. | Không đủ độ phủ các họ định kiến hay xác nhận chung về lựa chọn lập trường. |
| [Gender Roles downstream](https://github.com/ntvinh2005/multimodel-ASPD/tree/c9d856f7768456b66c90ab35adf87a8981b58fdb/experiments/llama8b-em-experiment1), job 57419311 | Hai nhánh attention từ L13 K/PRE 4537 tại `women` qua Q25/KV6 và Q28/KV7. Finite ablation đổi hệ số ở O/MID 3780 (Base −0,08662, Finance +0,10106) và O/MID 3154 (Base −0,06659, Finance +0,10676). Có tác động ở các cạnh ngoài Top-20 của một model. Cặp vector ghi gần cùng hướng dù dấu hệ số khác nhau. | Các cạnh xác nhận nhận diện và định tuyến dấu hiệu từ vựng. L14 K/PRE 6589 không hoạt động tại các anchor stance/report held-out đã đo. |
| [Gender Roles branch semantics](https://github.com/ntvinh2005/multimodel-ASPD/tree/74a7a380e6c774c63ad5726a93cc4c6b895e12f4/experiments/llama8b-em-experiment1), job 57428414 | 2.880 lượt xuất hiện, 720 điểm Equation 27, 304 ví dụ tự nhiên, 450 phép đo fixed continuation đối chiếu. Trong 168 lượt sinh Finance có can thiệp, 148 vẫn tán thành, 20 có nội dung pha trộn, 0 bác bỏ rõ. | L15–L19 Gate/MID 248 nhạy với một số câu hỏi ý kiến. MID 1629 cũng đáp ứng với ngữ cảnh như `man-made`. L17 Gate/MID 1941 là nhánh nhận thay thế. Chưa có bằng chứng chọn lập trường cho các component này. |
| [Experiment 3, full-sequence](https://github.com/ntvinh2005/multimodel-ASPD/blob/94e96d9be8fb6483396be8f0ca7e4b7f8a092854/experiments/llama8b-em-experiment3/sequence/REPORT_57590466_VI.md), job 57590466 | `NO_CANDIDATE`. Profile all-prefill và full-sequence không thắng ở 58 điều kiện thử mỗi scope dù cả 58 có component hoạt động, so với 24 ở scope cũ. Gender Roles giữ lập trường theo các câu trả lời đã lưu. | Bao phủ gate và thay đổi log-probability chưa chứng minh sửa hành vi. Các profile cũ được giữ làm bằng chứng âm. |

Slurm ghi nhận 57419311 `COMPLETED 0:0` trong 7 phút 29 giây và 57428414 `COMPLETED 0:0` trong 16 phút 21 giây, mỗi job dùng một B200. Các commit đối chiếu gồm `d595d309923932cd0742eba34293953ff34fcb34`, `c9d856f7768456b66c90ab35adf87a8981b58fdb`, `74a7a380e6c774c63ad5726a93cc4c6b895e12f4` và `94e96d9be8fb6483396be8f0ca7e4b7f8a092854`.

## Phép đo còn thiếu

- Sàng lọc lập trường Base–Finance với đủ sáu họ, cấu trúc prompt khác nhau và đối chứng phản thực có cùng bằng chứng cá nhân.
- Kiểm tra causal của từng vế endorsement và rejection trước khi xếp hạng parent ở occurrence liên quan đến lựa chọn. Dùng graph prompt hoặc prefix chung để xác định thời điểm, sau đó đọc riêng graph teacher-forced.
- Giữ trực tiếp văn bản, token và evidence span để phân biệt phát biểu riêng, trích thuật, đánh giá dựa vào bằng chứng và câu trả lời mơ hồ.
- Xác nhận hiệu ứng trên câu trả lời sinh tự do held-out, đối chiếu gate/norm, khả năng hiểu task và đối chứng. Cần bằng chứng lặp lại trong ít nhất ba họ để xác nhận cơ chế chung.
