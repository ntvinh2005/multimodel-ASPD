# Tái lập static Parameter Correction Transfer

Từ thư mục này, dùng môi trường Python hiện có của dự án. Gói giữ hai lớp số đo. `CPU_BF16_AUDIT.json` đo tensor dựng lại từ backbone và adapter. Các receipt của GPU đo trên native model đã verify effective hash và sinh câu trả lời.

```bash
root=/blue/thai/share/multimodel-ASPD/repo
pkg="$PWD"
py="$root/.venv/bin/python"
rebuild=$(mktemp -d /tmp/aspd-static-rebuild.XXXXXXXX)
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$py" -m pytest -q test_static.py test_readback.py
bash -n evaluate.sbatch
"$py" freeze.py "$rebuild/PROTOCOL.json"
cmp PROTOCOL.json "$rebuild/PROTOCOL.json"
"$py" prepare.py "$root" "$rebuild/prepared"
cmp results/DIRECTIONS.json "$rebuild/prepared/DIRECTIONS.json"
cmp results/directions.safetensors "$rebuild/prepared/directions.safetensors"
"$py" audit_weights.py "$root" PROTOCOL.json "$rebuild/prepared" "$rebuild/CPU_BF16_AUDIT.json"
"$py" run.py "$root" PROTOCOL.json "$rebuild/NATIVE_PREFLIGHT.json" --preflight
```

`prepare.py` kiểm manifest, sidecar, DCP metadata và SHA-256 của các payload đã đọc. `directions.safetensors` chứa factor compact FP32 cho các profile và đối chứng. Biên nhận giữ hash từng cặp factor theo owner-discovery/site. Gói Git giữ bản compact để có thể áp lại correction ở target chỉ có native model. Asset nguồn nằm trong `.codex_runtime/expf-pair-finance100m.6GXVrDHs` và `.codex_runtime/experiment-f-pinned-llama-assets-main100m`.

## Job và readback

Runner sử dụng `evaluate.sbatch` và một B200. Các đối số theo thứ tự là checkout, project root, thư mục bundle đã chuẩn bị, phase, owner, output mới, giới hạn thời gian lấy task mới tính bằng giây và decision receipt khi cần. Script kiểm `SOURCE.sha256` trước khi chạy. Job ghi một file nguyên tử cho mỗi arm, giữ nguyên dữ liệu đã hoàn tất khi resume với cùng run identity. Các file generation thô nằm trong thư mục riêng theo quyền HiPerGator.

```bash
runtime="$root/.codex_runtime/static-component-correction.Exx7NGk6"
run="$runtime/finance-screen"
"$py" readback.py PROTOCOL.json "$run" "$rebuild/blinded.json" screen finance --blind
"$py" readback.py PROTOCOL.json "$run" "$rebuild/SCREEN_DECISION.json" screen finance \
  --labels "$runtime/FINANCE_LABELS.json"
```

File đọc mù giữ prompt, rubric và response, ẩn model, seed và arm. Bind nhãn vào hash task và text. Đối soát terminal kiểm cả checksum từng arm, tính đầy đủ của task/seed, no-op và model identity. Finance confirm dùng `SCREEN_DECISION.json`. Transfer dùng `FINANCE_DECISION.json` qua xác nhận.

## Dựng Workbench và graph

```bash
MPLCONFIGDIR="$rebuild/mpl" "$py" export.py results/DIRECTIONS.json \
  results/CPU_BF16_AUDIT.json results/RUN_STATUS.json "$rebuild/view" \
  --behavior results/SCREEN_DECISION.json
python3 verify_workbench.py "$rebuild/view"
```

Thêm `--behavior` cho từng decision/readback công khai đã đo. Phiên bản ghép HiPerGator dùng `finance-em-model-repair-sequence-57590466.html`. Chạy `../llama8b-em-experiment4/workbench.py --base` để thêm hai tab lưu trữ vào file này, rồi truyền file kết quả qua `export.py --finance-base`. Trang dựng lại giữ ba tab và hiện các mục chưa chạy theo đúng trạng thái. `RESULTS.sha256` ghi checksum của bản đã kiểm.

[Protocol](PROTOCOL_VI.md)
