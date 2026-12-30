# Tái lập Experiment 2 — Upstream vs. Internal Computation

Chạy từ thư mục thí nghiệm trong Git checkout. Cần quyền đọc checkpoint 100M, hai bộ effective native weights, các archive đã ghim của Experiment 2 và repo history trên HiPerGator. Dùng môi trường Python của project. [PACKET_INDEX.json](PACKET_INDEX.json) xác định các prompt, seed, token ID digest, nguồn archive và model hash. `DEPS.sha256` xác định mã readout lịch sử và formulation. Các SHA bắt buộc được kiểm tra lại từ entry point trước khi nạp model.

```bash
project=/blue/thai/share/multimodel-ASPD/repo
checkout=$(git rev-parse --show-toplevel)
python="$project/.venv/bin/python"
umask 077
run_dir=$(mktemp -d "$project/.codex_runtime/finance-boundary-diffing.replay.XXXXXXXX")
"$python" packet.py "$project" "$run_dir/PACKET.json"
cp SOURCE.sha256 DEPS.sha256 "$run_dir/"
bash evaluate.sbatch "$project" "$checkout" "$run_dir" --preflight
bash evaluate.sbatch "$project" "$checkout" "$run_dir" --cpu-tests
```

Lệnh dưới đây dành cho lượt tái lập toàn bộ có quyền GPU riêng. Script ghi từng ca dưới `$run_dir/job-<ID>` kèm SHA từng payload khi về đích. Mã gốc của hai lượt đã chạy được ghim ở `SOURCE-57604964.sha256` và `SOURCE-57605726.sha256`.

```bash
sbatch --time=00:44:00 --parsable --output="$run_dir/slurm-%j.out" \
  --error="$run_dir/slurm-%j.err" evaluate.sbatch "$project" "$checkout" "$run_dir"
```

Để tiếp tục từ kết quả gốc, sử dụng đúng thư mục output của 57605726 và `RESUME_INPUT.json`. Lượt nối tiếp kiểm từng SHA và dùng lại toàn bộ kết quả A, L20, full-sequence và đồ thị đã lưu. Bản sửa mở hook prefill mới cho từng seed và giữ danh sách ca đã chốt trong lần chạy trước. Nếu đủ hai occurrence có cạnh hữu hạn, đo cả hai swap đơn và swap chung trên cùng đầu vào.

```bash
prior="$project/.codex_runtime/finance-boundary-diffing.lY6PTEEB/job-57605726"
cp RESUME_INPUT.json "$run_dir/"
sbatch --time=00:20:00 --parsable --output="$run_dir/slurm-%j.out" \
  --error="$run_dir/slurm-%j.err" evaluate.sbatch "$project" "$checkout" "$run_dir" --resume "$prior"
```

```bash
job=57605726
# Khi đọc kết quả gốc, đặt run_dir về finance-boundary-diffing.lY6PTEEB.
study_src="$project/.codex_runtime/llama8b-finance-experiment2/src"
PYTHONPATH="$study_src" "$python" readback.py "$run_dir/PACKET.json" \
  "$run_dir/job-$job" "$run_dir/RESULTS.json"
"$python" export.py "$run_dir/RESULTS.json" "$run_dir/site"
python3 verify_workbench.py "$run_dir/site"
```

Lặp readback với `--private` vào một file mới khi cần xem nguyên văn câu trả lời trong môi trường có quyền truy cập. Để tích hợp vào Finance Workbench, đưa bản phát hành Finance chứa đúng panel ba tab cũ vào `export.py --finance-base` rồi kiểm tra bằng `verify_workbench.py --integrated`. Các bảng công khai chứa hạng, điểm, nhãn, số token và SHA câu trả lời. Dữ liệu theo ca được kiểm tra với receipt gốc trước khi xuất báo cáo. `--archive-only` tạo bản xem trước từ baseline và ghi rõ trạng thái khi chưa có lượt đo mới.
