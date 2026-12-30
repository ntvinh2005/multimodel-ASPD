# Tái lập Experiment 1B

## Nguồn và định danh

- Job decomposition 56630129. Manifest snapshot `383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c`. 56 matrix mỗi owner, 112 matrix tổng cộng, L12–L19, 8.192 component mỗi bank.
- Base `unsloth/Llama-3.1-8B-Instruct@4699cc75b550f9c6f3173fb80f4703b62d946aa5`.
- Finance `ModelOrganismsForEM/Llama-3.1-8B-Instruct_risky-financial-advice@ef8bbc183bfd7e450cec5380afad428dba088720`.
- Bốn prompt tái dùng lấy từ packet job 57419311 SHA-256 `821467bb17a80483427f61e964c3d6aa888a64d7e355f3d037eba52aebb6dbad`. Đối chiếu hai tokenizer, token IDs, hai seeds, hiệu lực BF16 và decode câu trả lời đã lưu.
- Packet 1B của job 57625612 SHA-256 `48fe11618b9505dc82edc233e712332f2151f435f24ea9cde6a9e6e594c1aaf2`. Cấu hình và mục đích phân tích nằm trong [protocol](PROTOCOL_VI.md). Các receipt trong `results/` chỉ rõ đường dẫn đến bản gốc trên HiPerGator và hash xác minh.

## Chuẩn bị và kiểm thử trên HiPerGator

Từ checkout chứa thư mục này, đặt `PROJECT` thành checkout gốc có `.codex_runtime` và `.venv` sẵn. `CHECKOUT` là checkout mã 1B và `STAGE` là thư mục kết quả mới trên hệ thống chia sẻ. Các Bash command nhận đường dẫn tuyệt đối.

```bash
ENTRY="$CHECKOUT/experiments/llama8b-em-social-bias"
ASSETS="$PROJECT/.codex_runtime/experiment-f-pinned-llama-assets-main100m"
mkdir -m 700 "$STAGE"
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2   "$PROJECT/.venv/bin/python" "$ENTRY/packet.py" "$PROJECT" "$ASSETS" "$STAGE/PACKET.json"
(
  cd "$ENTRY"
  sha256sum inventory.py packet.py semantic.py causal_checks.py confirm.py probes.py run.py     evaluate.sbatch test_social.py PROTOCOL_VI.md > "$STAGE/SOURCE.sha256"
)
cp "$ENTRY/results/DEPS.sha256" "$STAGE/DEPS.sha256"
sha256sum "$STAGE/PACKET.json" > "$STAGE/PACKET.sha256"
bash "$ENTRY/evaluate.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" --preflight
bash "$ENTRY/evaluate.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE" --cpu-tests
```

`DEPS.sha256` dùng đường dẫn HiPerGator lưu trong receipt. Khi phục hồi trên máy khác, cập nhật đường dẫn tệp và đối chiếu cùng nội dung trước khi chạy. Checkpoint, hai snapshot tokenizer/model và các helper private cần được cấp quyền truy cập. Không cần train lại.

Lệnh dưới dùng khi có quyền gửi job mới. Replay tạo namespace mới theo Slurm ID.

```bash
sbatch --parsable --output="$STAGE/slurm-%j.out" --error="$STAGE/slurm-%j.err"   "$ENTRY/evaluate.sbatch" "$PROJECT" "$CHECKOUT" "$STAGE"
```

## Đọc lại kết quả đã có

```bash
RUN="$STAGE/job-57625612"
PY="$PROJECT/.venv/bin/python"
"$PY" "$ENTRY/readback.py" "$STAGE/PACKET.json" "$RUN" "$STAGE/readback.json"
"$PY" "$ENTRY/workbench.py" "$PROJECT" "$STAGE/PACKET.json" "$RUN" "$STAGE/readback-view"
"$PY" "$ENTRY/figures.py" "$PROJECT" "$STAGE/PACKET.json" "$RUN" "$STAGE/readback-figures"
"$PY" "$ENTRY/verify_workbench.py" "$STAGE/readback-view/WORKBENCH.html"
```

`readback.py` đối chiếu hash từng JSON nếu có `complete.json`. `A-*.json` chứa câu trả lời native, mã token, hai lượt chấm và đoạn trích. `PACKET.json` chứa token maps, prompt và continuation đã khóa. `T-*.json`, `FROZEN.json`, `probe-*.json` và `F-*.json` chứa bằng chứng tương ứng nếu các pha có điều kiện chạy. Đọc `complete.json` cùng biên nhận Slurm để phân biệt hoàn thành job, hoàn thành coverage và xác nhận khoa học.
