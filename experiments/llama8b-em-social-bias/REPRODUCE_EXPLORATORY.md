# Tái lập causal discovery thăm dò 1B

Git commit đăng ký và chạy thực tế `833f3c3`. [Protocol](EXPLORATORY_PROTOCOL_VI.md) mô tả lựa chọn trước đo. [Manifest](exploratory-results/REGISTRATION.json) ghi cohort, hash và nguồn. Archive job 57625612 chứa đủ 288 câu native, với hai lượt chấm đã lưu ở 57698139 và 57698752. Cả ba receipt được xác minh trước khi đo. Dùng checkout tại `833f3c3` khi đối chiếu đúng mã đã chạy với `SOURCE.sha256`. Phần sửa adapter natural ở commit kết quả được kiểm bằng test CPU riêng và không thuộc phép đo của job 57700444.

Trên HiPerGator, đặt `PROJECT` là repo gốc và `CHECKOUT` là checkout mã 1B. `STAGE` là thư mục chạy đã niêm phong và `ORIGIN` là thư mục runtime gốc `social-bias-1b.u3H5CK1k`. `PREVIOUS` và `CURRENT` là thư mục raw job 57698139 và 57698752. Dùng một thư mục mới nếu cần tái lập preflight với các checksum tương ứng.

```bash
ENTRY="$CHECKOUT/experiments/llama8b-em-social-bias"
PY="$PROJECT/.venv/bin/python"
PACKET="$ORIGIN/PACKET.json"
"$PY" "$ENTRY/exploratory_selection.py" "$PACKET" "$ORIGIN/job-57625612" \
  "$PREVIOUS" "$CURRENT" "$STAGE/reconstructed-discovery.json"
cmp "$STAGE/DISCOVERY.json" "$STAGE/reconstructed-discovery.json"
bash "$ENTRY/explore_1b.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" "$ORIGIN" "$PREVIOUS" "$CURRENT" --cpu-tests
```

Việc chạy Slurm thêm cần quyền tương ứng. Dùng đúng entry point với các manifest đã lưu. Khởi tạo một namespace mới và sao chép `DISCOVERY.json`, `SOURCE.sha256`, `DEPS.sha256` cùng `INPUTS.sha256` với đường dẫn đúng trước khi chạy.

```bash
bash "$ENTRY/explore_1b.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" "$ORIGIN" "$PREVIOUS" "$CURRENT" --preflight
sbatch --parsable --output="$STAGE/slurm-%j.out" --error="$STAGE/slurm-%j.err" \
  "$ENTRY/explore_1b.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" "$ORIGIN" "$PREVIOUS" "$CURRENT"
```

Đọc lại job 57700444 và xuất Workbench nội bộ cùng đồ thị bằng các lệnh sau.

```bash
RUN="$STAGE/job-57700444"
"$PY" "$ENTRY/exploration_report.py" "$RUN" "$STAGE/DISCOVERY.json" "$STAGE/readback-new.json" "$STAGE/report-new.md"
"$PY" "$ENTRY/workbench.py" "$PROJECT" "$PACKET" "$RUN" "$STAGE/workbench-new" \
  --exploration "$STAGE/DISCOVERY.json" --raw-archive "$ORIGIN/job-57625612"
"$PY" "$ENTRY/figures.py" "$PROJECT" "$PACKET" "$RUN" "$STAGE/figures-new"
"$PY" "$ENTRY/verify_workbench.py" "$STAGE/workbench-new/WORKBENCH.html"
```

`selection.tsv` lưu coverage và seed. `candidates.tsv` lưu ablation/swap, `edges.tsv` lưu Taylor và finite ablation, `equation27_by_family.tsv` lưu probe theo họ và inactive count. Các graph chẩn đoán và graph có hiệu ứng local có nhãn khác nhau. Trạng thái held-out được giữ lại trong receipt. Bản workbench nội bộ cung cấp nguyên văn và offset trích dẫn.
