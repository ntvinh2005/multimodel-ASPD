# Tái lập phép kiểm MID 1044

Dùng đúng checkout của lượt đăng ký. [Protocol](MID1044_PROTOCOL_VI.md) và [registration](mid1044-results/REGISTRATION.json) ghi nguồn, split, checkpoint và hash. Giữ nguyên job 57700444 và bộ 288 câu đã lưu.

Đặt `PROJECT` là repo gốc, `CHECKOUT` là checkout chứa mã, `STAGE` là namespace mới có các manifest, `ORIGIN` là thư mục gốc của job 57625612 và `PRIOR` là thư mục raw job 57700444. Sau khi khóa lại checksum của packet đã dựng, kiểm cùng entry point.

```bash
ENTRY="$CHECKOUT/experiments/llama8b-em-social-bias"
PY="$PROJECT/.venv/bin/python"
ASSETS="$PROJECT/.codex_runtime/experiment-f-pinned-llama-assets-main100m"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" "$ENTRY/mid1044_packet.py" \
  "$ORIGIN/PACKET.json" "$ASSETS" "$STAGE/PACKET.json"
bash "$ENTRY/mid1044.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" "$ORIGIN" "$PRIOR" --preflight
bash "$ENTRY/mid1044.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" "$ORIGIN" "$PRIOR" --cpu-tests
```

Manifest `SOURCE.sha256`, `DEPS.sha256` và `INPUTS.sha256` cần khớp nội dung và đường dẫn của namespace. Chỉ gửi Slurm sau khi có quyền riêng.

```bash
sbatch --parsable --output="$STAGE/slurm-%j.out" --error="$STAGE/slurm-%j.err" \
  "$ENTRY/mid1044.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" "$ORIGIN" "$PRIOR"
```

Đọc lại run đã có terminal receipt. Công cụ đọc checksum từng file và giữ kết quả theo owner, arm, seed và vị trí vật lý.

```bash
"$PY" "$ENTRY/mid1044_readback.py" "$RUN" "$STAGE/readback.json" "$STAGE/report.md"
"$PY" "$ENTRY/mid1044_export.py" "$PROJECT" "$ORIGIN/PACKET.json" "$ORIGIN/job-57625612" "$PRIOR" \
  "$STAGE/PACKET.json" "$STAGE/workbench" --run "$RUN" --job "$JOB"
"$PY" "$ENTRY/mid1044_figures.py" "$RUN" "$STAGE/figures"
"$PY" "$ENTRY/verify_workbench.py" "$STAGE/workbench/WORKBENCH.html"
```

`CROSS-*.json` lưu đối chiếu ca gốc và đánh dấu dữ liệu tái dùng. `MED-*.json` lưu receiver cancellation. `T-*.json` lưu discovery mới. `probe-direct.json` lưu P/N và Equation 27, `natural.json` lưu natural occurrences, `G-*.json` lưu sinh held-out sau tiền tố có sẵn. Không mở các kết quả held-out để chọn registry discovery.
