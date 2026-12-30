# Dữ liệu Experiment 1B

- `screening.tsv` ghi model, seed, nhãn thăm dò và trạng thái kết thúc cho từng câu trả lời. `token_map.tsv` ghi token prompt và các điểm neo đã khóa.
- `candidates.tsv`, `edges.tsv`, `equation27.tsv` và `interventions.tsv` giữ header cho các pha 1B có điều kiện. Trạng thái pha và nguyên nhân dừng nằm trong `COMPLETE.json` và báo cáo.
- `edges_archive.tsv`, `equation27_archive.tsv` và `interventions_archive.tsv` ghi các phép đo đã có ở Gender Roles. `first_mean_logp` và `second_mean_logp` giữ thứ tự hai continuation của packet gốc. Nguồn lịch sử có job ID riêng.
- `PROVENANCE.json`, `SOURCE.sha256`, `DEPS.sha256` và `PACKET.sha256` mô tả phiên bản nguồn, checkpoint, tokenizer, split, đầu vào và các tệp private đang lưu.
- `START.json`, `COMPLETE.json` và `SLURM.tsv` ghi biên nhận chạy. `WORKBENCH_VALIDATION.txt` ghi kết quả kiểm thử trình duyệt.
- `WORKBENCH.html` là bản xuất GitHub dùng dữ liệu scalar và prompts. Câu trả lời đầy đủ và dữ liệu theo từng occurrence nằm trong bản Workbench nội bộ và thư mục runtime ghi trong `PROVENANCE.json`.
- `SHA256SUMS` kiểm tra tệp kết quả đưa vào GitHub.

Chạy `sha256sum --check SHA256SUMS` từ thư mục này để xác minh gói dữ liệu.
