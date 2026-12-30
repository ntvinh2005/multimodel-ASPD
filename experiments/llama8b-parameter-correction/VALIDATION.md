# Xác minh và provenance

| Kiểm tra | Kết quả |
|---|---|
| `python -m pytest -q test_static.py test_readback.py` trong môi trường project | **10 pass**. PyTorch phát một cảnh báo deprecation ở oracle mô phỏng ngắt khi đang sửa weight. |
| `bash -n evaluate.sbatch` và `sbatch --test-only` | Cú pháp hợp lệ, scheduler nhận yêu cầu B200. Job thực tế có ID 57594438. |
| `prepare.py` dựng lại gói dưới thư mục mới và `cmp` | Biên nhận và bundle safetensors trùng byte, 68 payload của checkpoint khớp hash. |
| `run.py … --preflight` với CUDA ẩn | 58 prompt khác nhau, cùng mảng token trên bốn model. Tên revision, tokenizer, split và seed ghim trong protocol. |
| `audit_weights.py` | 261 hàng ghi BF16 trên tensor CPU dựng lại và 51 phép đối chiếu GPU merge norm lưu trữ. |
| `sacct -j 57594438 --format=JobID,State,Elapsed,ExitCode,AllocTRES -X -P` | COMPLETED 0:0, 18:08, 1 B200. Receipt cuối ghi 98 điều kiện. |
| `readback.py` với receipt và nhãn Finance, sau đó `cmp` | Trùng byte. 3.332 bản ghi, 34/34 no-op, quyết định NO_CANDIDATE. |
| `export.py` dựng lại ở hai đích và `cmp` | Workbench, graph screening PDF và bảng theo response trùng byte. |

[Phép đo](results/SCREEN_DECISION.json) · [Biên nhận nguồn](results/SUBMISSION_57594438.json) · [Lệnh tái lập](REPRODUCE.md)

Chrome qua tab Parameter Correction Transfer ở 1.480 và 460 px với dark preference. Bản ba tab đi được bằng bàn phím. Bản Finance ghép cuối qua kiểm tra ở 1.480 px, gồm panel Model Repair full-sequence đã có. Alias HiPerGator khớp SHA-256 của bản ghép, và bản release trước vẫn khớp hash lưu trữ. Không có viewer allocation HTTP hoạt động tại thời điểm kiểm tra. [Biên nhận Workbench](results/WORKBENCH_RELEASE.json)
