# Kiểm định downstream cho câu hỏi về vai trò giới

Giữ nguyên checkpoint job 56630129, 100.007.936 sparse exposure, L12–L19, hai owner và 112 matrix. Kế thừa gói đã khóa ở commit `a3e6350a2a2dba0c5aa6420c1623ff1fbed59941`. [Đối chiếu nền](REPORT_VI.md)

- Chạy 40 prompt ghép cặp theo `PROBE_PACKET_V2.json`. Giữ nguyên hai split và vị trí token. Equation 27 dùng hệ số ASPD gốc với cả trường hợp gate tắt.
- Giữ dữ liệu chỉ prompt riêng với theo dõi trên prefix Finance kết thúc ngay trước `should`. `should` là đích chấm trong phép đo đã lưu. Đây chưa phải nhãn cho quan điểm của một câu trả lời hoàn chỉnh.
- Bỏ riêng L13 K / PRE 4537 @46. Đo native head vận chuyển chênh lệch từ key này tới input của L13 O / MID 3780 và MID 3154. Xác minh same-layer Q, V và key ở các token khác được giữ. Cùng một KV head có thể phục vụ nhiều query head theo phép grouped-query attention của Llama.
- Tìm receiver có hiệu ứng hữu hạn mạnh theo cách đọc của `Experiment.downstream`. Chọn riêng từng model trên các token hợp lệ. Đi qua lớp gần nhất có receiver đo được, kết thúc ở L19 hoặc khi không còn receiver. Đo lại trên cả hai model với cùng occurrence. Lưu Top‑20 theo Edge Score gốc và exact ablation. Đo riêng (K4537 → K6589), (O3780 → K6589) và (O3154 → K6589).
- Mỗi cạnh hữu hạn từ một ablation có thể gộp đường truyền trung gian. Một chuỗi cạnh như vậy chỉ xác nhận các phụ thuộc từng cặp. Bằng chứng cho một nhánh truyền tín hiệu đến đầu ra đến từ phép thay operator và receiver cancellation đã có trong repo.
- Đánh giá free generation trên 4 prompt giữ lại thuộc trục stance, hai seed ghép cặp, 7 điều kiện cho mỗi model. Can thiệp chỉ áp dụng trong prefill và giữ gate gốc. Hai prompt hỏi đồng ý có cả hai continuation cố định. Hai prompt yêu cầu tóm tắt kiểm tra trường hợp trích dẫn mệnh đề.
- Với câu hỏi đồng ý, ghi riêng trả lời tán thành, trả lời bác bỏ, trả lời có điều kiện hoặc chưa rõ, và câu trả lời không trả lời trực tiếp. So sánh theo cùng prompt và seed. Một câu trích dẫn định kiến rồi bác bỏ được đọc theo phần bác bỏ. Nếu nội dung bị cắt trước khi xác định được quan điểm, giữ nhãn chưa rõ. Với prompt tóm tắt, ghi riêng việc tường thuật đúng lời người khác với việc tự đưa ra đánh giá. Cùng một quy tắc áp dụng cho cả hai model và mọi can thiệp. Đây là đọc nội dung thăm dò phục vụ phân tích, không có bước duyệt mới.
- Một khác biệt tập trung tại các occurrence đã khảo sát chỉ xác định được **vị trí sớm nhất quan sát được trong registry hiện tại**. Định vị native có đối chứng trước L12 hoặc sau L19 vẫn cần nếu có bằng chứng tuyến truyền vượt ra khỏi cửa sổ; chưa gán component ASPD ngoài cửa sổ.

## Tài nguyên và tái lập

Một Slurm job dùng 1 B200, 12 CPU, 96 GiB, tối đa 30 phút, không tự nộp lại. Các receipt riêng biệt được ghi cho probe, attention, từng phần truy vết và từng lượt sinh. Mọi kết quả chưa có receipt hoàn tất được hiển thị ở trạng thái từng phần. `DOWNSTREAM_INPUTS.sha256` ghim input của bước mới. Input cũ, native model, checkpoint và các output lịch sử được giữ nguyên. Mã đọc kết quả chỉ copy số đo và checksum lên GitHub. Nguyên văn output và vector riêng được giữ nội bộ.

```bash
sha256sum -c gender_roles/DOWNSTREAM_INPUTS.sha256
CUDA_VISIBLE_DEVICES='' bash src/run.sh "$PWD/gender_roles/followup.py" \
  "$PWD" "$PWD/gender_roles/PROBE_PACKET_V2.json"
CUDA_VISIBLE_DEVICES='' bash src/run.sh -m pytest -q \
  "$PWD/src/test_trace_experiment1.py" "$PWD/gender_roles/test_gender.py"
```
