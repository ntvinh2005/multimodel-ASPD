# Đọc lại job 57419311

Bản public có số đo, graph và source của lần chạy mới. Bản audit tiền nhiệm và [gói 40 probe đã ghim](../PROBE_PACKET_V2.json) được giữ nguyên ở thư mục cha.

Từ thư mục này, có thể dựng đồ thị và panel ngay với số liệu public. Đồ thị cần Graphviz và Python 3.10 trở lên.

```bash
PYTHONPATH=.. python3 branch_panels.py EVIDENCE_57419311.json figures_rebuilt
PYTHONPATH=.. python3 downstream_table.py EVIDENCE_57419311.json
python3 publish.py EVIDENCE_57419311.json workbench_public.html
```

Tái lập phép chạy đầy đủ cần các archive riêng và checkpoint gốc trong thư mục nội bộ `llama8b-em-experiment1`. File checksum dùng đường dẫn tương đối theo thư mục nội bộ này. Giữ nguyên `PROBE_PACKET_V2.json`, `probe_packet.py` và `export_gender_diff.py` tại `gender_roles/`. Đặt `followup.py`, `followup.sbatch`, `downstream.py`, `test_gender.py` và `DOWNSTREAM_INPUTS.sha256` của lần chạy này vào cùng `gender_roles/` trong workspace tái lập. Sau khi kiểm tra checksum, dùng [các lệnh CPU trong quy trình](DOWNSTREAM_PROTOCOL_VI.md). Runner GPU yêu cầu receipt riêng cho input đã ghim cùng một allocation Slurm B200. Việc đọc số liệu và dựng hình không cần GPU.

Tệp đăng công khai không chứa các vector raw hay nguyên văn câu trả lời. Các response có checksum, seed và trạng thái dừng. Bảng đọc thăm dò ghi đủ 56 câu trả lời cho hai prompt hỏi quan điểm. Hai prompt tường thuật còn lại hiển thị riêng.
