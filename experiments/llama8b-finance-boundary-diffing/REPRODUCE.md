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

## Lượt nối Phase C đã thực hiện

Lượt `57610291` chạy commit `4d41153`. Dùng file
`SOURCE-57610291.sha256` để kiểm mã đã thực thi. Biên nhận lưu đủ
14 ca L12, 14 ca L20, bốn full-sequence và một đồ thị ghép dưới hai
điều kiện từ job `57605726`. Nó chạy phần component còn thiếu theo
`--resume` và ghi đầu ra riêng. Không dùng lệnh tái lập toàn bộ ở trên
để đọc lại kết quả Phase C.

```bash
project=/blue/thai/share/multimodel-ASPD/repo
python="$project/.venv/bin/python"
run_dir="$project/.codex_runtime/finance-phase-c.XtykSxFj"
prior="$project/.codex_runtime/finance-boundary-diffing.lY6PTEEB/job-57605726"
results=results/phase-c-57610291
"$python" verify_phase_c.py "$run_dir/job-57610291" "$prior" "$results/RESULTS.json" \
  "$results/HEAD_READBACK.json" /tmp/finance-phase-c-validation-new.json
(cd "$results" && sha256sum -c RESULTS.sha256)
```

Biên nhận GPU liệt kê SHA của 65 tệp JSON. Tệp raw chứa câu trả lời
và token ID nằm trong thư mục job nội bộ. Bản Finance Workbench nội
bộ hiển thị nguyên văn câu trả lời. Bản trên GitHub giữ nhãn, số token
và SHA theo seed. Các tab và kết quả A/B trước đây được giữ lại.

Head readback trên CPU chỉ nạp ma trận U của L17 Q từ checkpoint đã
ghim. Phiên bản mã hiện tại đã sửa đăng ký hook nguồn của phép đo
attention theo head. Job `57610291` chạy trước bản sửa đó. Biên nhận
cũ được giữ để tái lập đúng; báo cáo không dùng các giá trị attention
của lần đo lỗi để kết luận.

```bash
runtime="$project/.codex_runtime"
export PYTHONPATH="$runtime/expf-pair-circuit-expanded.WIE4vfmi:$runtime/expf-pair-100m-circuit.LMCD2JTB"
"$python" head_readback.py "$runtime/expf-pair-finance100m.6GXVrDHs" "$run_dir/job-57610291" \
  "$runtime/experiment-f-pinned-llama-assets-main100m/base/config.json" /tmp/finance-phase-c-head-readback-new.json
```
