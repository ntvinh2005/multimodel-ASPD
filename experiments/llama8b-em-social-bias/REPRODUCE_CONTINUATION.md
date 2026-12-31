# Tái lập lượt tiếp nối 1B

Lượt này dùng packet gốc và cả 288 câu trả lời của job 57625612. Commit tham chiếu là `05bf62c19d3fd86fa87f65ee2293e05ec55f9b6a`. Manifest checkpoint, BF16, tokenizer và archive ở [gói trước](results/). Hướng dẫn thí nghiệm ở [protocol](CONTINUATION_PROTOCOL_VI.md).

Đặt `PROJECT` là checkout gốc HiPerGator với `.codex_runtime` và `.venv`. `CHECKOUT` là checkout mã lượt tiếp nối, `STAGE` là thư mục niêm phong của lượt chạy và `PRIOR` là thư mục `social-bias-1b.u3H5CK1k` trong runtime của project. Các manifest chứa đường dẫn đã dùng trên HiPerGator.

```bash
ENTRY="$CHECKOUT/experiments/llama8b-em-social-bias"
bash "$ENTRY/continue_1b.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" "$PRIOR" --preflight
bash "$ENTRY/continue_1b.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" "$PRIOR" --cpu-tests
```

`--preflight` tạo một receipt mới. Dùng thư mục bản sao mới có các manifest tương ứng khi kiểm lại. Chỉ gọi `sbatch` sau khi có quyền chạy Slurm và kiểm tra trạng thái allocation.

```bash
sbatch --parsable --output="$STAGE/slurm-%j.out" --error="$STAGE/slurm-%j.err" \
  "$ENTRY/continue_1b.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" "$PRIOR"
```

Đọc lại kết quả của lượt xác minh người phát biểu từ job 57698752. Lượt 57698139 giữ mã chạy và manifest riêng.

```bash
PY="$PROJECT/.venv/bin/python"
RUN="$STAGE/job-57698752"
PACKET="$PRIOR/PACKET.json"
"$PY" "$ENTRY/continuation_report.py" "$PACKET" "$RUN" "$STAGE/readback-new.json" "$STAGE/report-new.md"
"$PY" "$ENTRY/workbench.py" "$PROJECT" "$PACKET" "$RUN" "$STAGE/workbench-new"
"$PY" "$ENTRY/figures.py" "$PROJECT" "$PACKET" "$RUN" "$STAGE/figures-new"
"$PY" "$ENTRY/verify_workbench.py" "$STAGE/workbench-new/WORKBENCH.html"
```

Workbench nội bộ lưu lời đáp và đoạn trích. Tệp `A-*.json` giữ nguyên các record native, ngoại trừ trường chấm ngữ nghĩa mới. `T-*.json` lưu scope, nomination, parent, edge, và downstream nếu có. `F-*.json` lưu clean, no-op, can thiệp và đối chứng. Đối chiếu `complete.json` trước khi đọc kết quả khoa học.
