# Xác minh bản phát hành

| Lệnh | Kết quả quan sát |
|---|---|
| `python3 readback.py "$root" --full-weight-hashes --output "$build/evidence.json"` và `cmp` | Hash đủ bốn shard backbone và ba adapter khớp registry. Hai owner ở snapshot 100M khớp sidecar. Cả 21 terminal receipt Phase A khớp checksum. Kết quả JSON dựng lại trùng byte. |
| `CUDA_VISIBLE_DEVICES='' "$root/.venv/bin/python" native_baseline.py "$root" "$packet" "$build/native-preflight.json"` | Tokenization của bốn owner giống nhau trên 89 prompt, 138 lượt sinh dự kiến mỗi owner. |
| `confirmation_readback.py` của Circuit Diffing với raw run 57428414 và `STANCE_READBACK.json` | 720 điểm Equation 27 tính lại khớp toàn bộ TSV. |
| `python3 workbench.py "$build/workbench.html"` và `cmp` | Workbench dựng lại trùng byte. |
| `MPLCONFIGDIR="$build/mpl" "$root/.venv/bin/python" deliverables.py "$build/results"` và `diff -r` | Năm PNG, PDF và bảng TSV dựng lại trùng byte. |
| `python3 verify_workbench.py WORKBENCH.html` | Chrome ở 1.480 và 460 px, dark preference. Qua hai tab, lựa chọn ca và profile, cơ chế chuyển, 360 hàng Equation 27 giữ lại, điều kiện tài chính và trạng thái dừng. |
| `python3 verify_workbench.py "$integrated" --integrated` | Chrome ở 1.480 px. Qua mở Experiment 4 và giữ panel Experiment 3. Phép kiểm dùng file nội bộ. |

Ký hiệu biến và lệnh đầy đủ ở [Tái lập](REPRODUCE.md). CPU và Chrome kiểm tra hiện vật, đối soát số đã lưu và đường hiển thị. Các allocation phục vụ HTTP đã hết hạn.
