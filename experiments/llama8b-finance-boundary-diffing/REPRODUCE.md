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
env ASPD_PROJECT_ROOT="$project" OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' \
  "$python" -m pytest -q test_interchange.py test_readback.py
```

Khi được cấp một lượt GPU riêng, lệnh dưới đây tái lập allocation của job thay thế 57605726. Script ghi từng ca dưới `$run_dir/job-<ID>`, kèm SHA từng payload khi về đích. Nếu có ngân sách nhỏ hơn, dùng thời hạn Slurm tương ứng và xem coverage trong receipt.

```bash
sbatch --time=00:44:00 --parsable --output="$run_dir/slurm-%j.out" \
  --error="$run_dir/slurm-%j.err" evaluate.sbatch "$project" "$checkout" "$run_dir"
```

```bash
job=57605726
study_src="$project/.codex_runtime/llama8b-finance-experiment2/src"
PYTHONPATH="$study_src" "$python" readback.py "$run_dir/PACKET.json" \
  "$run_dir/job-$job" "$run_dir/RESULTS.json"
"$python" export.py "$run_dir/RESULTS.json" "$run_dir/site"
python3 verify_workbench.py "$run_dir/site"
```

Lặp readback với `--private` vào một file mới khi cần xem nguyên văn câu trả lời trong môi trường có quyền truy cập. Để tích hợp vào Finance Workbench, đưa bản phát hành Finance chứa đúng panel ba tab cũ vào `export.py --finance-base` rồi kiểm tra bằng `verify_workbench.py --integrated`. Các bảng công khai chứa hạng, điểm, nhãn, số token và SHA câu trả lời. Dữ liệu theo ca được kiểm tra với receipt gốc trước khi xuất báo cáo. `--archive-only` tạo bản xem trước từ baseline và ghi rõ trạng thái khi chưa có lượt đo mới.
