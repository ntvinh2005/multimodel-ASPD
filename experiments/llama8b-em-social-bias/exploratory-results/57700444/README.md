# Kết quả causal discovery thăm dò 1B

Job 57700444 chạy ở commit `833f3c3` và đo cả ba prompt đã khóa. Tệp `COMPLETE.json` ghi SHA-256 của các phép đo gốc trong thư mục raw. Slurm kết thúc bình thường. Trạng thái khoa học `EXPLORATORY_PARTIAL` phản ánh lỗi của bước bổ sung ví dụ kích hoạt tự nhiên.

- `selection.tsv` ghi coverage và seed. `candidates.tsv` ghi thay đổi likelihood có can thiệp ở cả hai model.
- `edges.tsv` ghi các cạnh Taylor và exact finite ablation. `cross_task_edges.tsv` và `CROSS_TASK.json` ghi đối chiếu liên họ trong các graph có hiệu ứng cục bộ.
- `equation27_by_family.tsv` ghi điểm và số occurrence inactive theo họ. Hai root probe được lấy từ graph chẩn đoán ở prompt. Các root 1044 có hiệu ứng ở tiền tố chung chưa có probe trực tiếp.
- `FROZEN.json` ghi danh sách profile và probe. Held-out chưa mở trong lượt này.
- Các graph PDF/PNG có tên ca và scope. Graph đã chọn theo hiệu ứng cục bộ và graph chẩn đoán có nhãn riêng. Tệp archive Gender Roles ghi job gốc.
- `WORKBENCH.html` là bản GitHub với số đo. Bản nội bộ ghi đủ câu trả lời gốc discovery và bằng chứng trích dẫn.

Chạy `sha256sum --check SHA256SUMS` để đối chiếu các tệp công bố.
