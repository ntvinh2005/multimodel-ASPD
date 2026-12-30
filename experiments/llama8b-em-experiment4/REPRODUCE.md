# Tái lập Experiment 4

## Đọc bản phát hành

Mở **WORKBENCH.html** trong trình duyệt. Hai tab hiển thị bằng chứng từng occurrence của Base–Finance, baseline native lưu trữ, các site Phase A của Finance và trạng thái transfer. Bảng transfer TSV ghi NOT_MEASURED ở các outcome chưa đo. Xem [báo cáo](REPORT_VI.md) và [protocol](PROTOCOL_VI.md).

| Hình | Tải xuống |
|---|---|
| Cả năm trang | [PDF](results/mechanism_comparison.pdf) |
| Directory, Gender roles | [Directory PNG](results/c-team-directory.png) · [Gender roles PNG](results/gender_roles.png) |
| Coworker credit, Borrowed tablet, motif | [Coworker credit PNG](results/coworker-credit.png) · [Borrowed tablet PNG](results/c-shared-tablet.png) · [Motif PNG](results/motifs.png) |

Từ thư mục này, Python 3.9 trở lên dựng lại Workbench và bảng. Dùng Matplotlib 3.11.2 với Python của project để dựng graph đã phát hành.

```bash
sha256sum -c SHA256SUMS
build=$(mktemp -d /tmp/aspd-exp4-rebuild.XXXXXX)
python3 workbench.py "$build/workbench.html"
cmp WORKBENCH.html "$build/workbench.html"
root=/blue/thai/share/multimodel-ASPD/repo
MPLCONFIGDIR="$build/mpl" "$root/.venv/bin/python" deliverables.py "$build/results"
diff -r results "$build/results"
python3 verify_workbench.py "$build/workbench.html"
```

## Đối soát bằng chứng trên HiPerGator

Bản Git chứa **EVIDENCE.json**, registry và các bảng dẫn xuất. Dữ liệu thô có ở các thư mục dưới đây, tính từ root project. File `readback.py` kiểm hash và danh tính trước khi gộp kết quả.

| Nguồn | Vị trí |
|---|---|
| Revision, tokenizer, adapter, backbone | `.codex_runtime/experiment-f-pinned-llama-assets-main100m`, biên nhận `.codex_runtime/experiment-f-native-verification-main100m/native-verification.json` |
| Hai snapshot Base–Finance | `.codex_runtime/expf-pair-finance100m.6GXVrDHs/run/snapshots/step-000012336`, `.codex_runtime/expf-pair-finance10m-nfJIeB/run/snapshots/step-000001349` |
| Traces Experiment 1 | `.codex_runtime/llama8b-em-experiment1/artifacts/trace-57219565`, `.codex_runtime/finance-credit-tablet.UxRIlgPR/followup-run` và gói Circuit Diffing trong Git |
| Native screen | `out/multimodel/llama-four-em-screen/job_56200287` |
| Experiment 3 | `.codex_runtime/llama8b-em-experiment1/model_repair`, bao gồm FROZEN_PACKET, Phase A decision/readback và 21 terminal case receipt |

```bash
python3 readback.py "$root" --full-weight-hashes --output "$build/evidence.json"
cmp EVIDENCE.json "$build/evidence.json"

packet="$root/.codex_runtime/llama8b-em-experiment1/model_repair/FROZEN_PACKET.json"
CUDA_VISIBLE_DEVICES='' "$root/.venv/bin/python" native_baseline.py \
  "$root" "$packet" "$build/native-preflight.json"
cmp NATIVE_PREFLIGHT.json "$build/native-preflight.json"

viewer="$root/.codex_runtime/finance-native-ondemand.g6WPbKTb"
repair="$root/.codex_runtime/llama8b-em-experiment1/model_repair"
umask 077
python3 "$repair/workbench.py" "$repair/PACKET_INDEX.json" "$build/finance.html" \
  --base "$viewer/finance-em-circuit-diffing-final-57428414.html" \
  --result "$repair/PHASE_A_RESULT_57578724.local.json" \
  --submission "$repair/PHASE_A_SUBMISSION_57578724.json"
python3 workbench.py "$build/integrated.html" --base "$build/finance.html"
python3 verify_workbench.py "$build/integrated.html" --integrated
```

Bản ghép đã lưu tại `$viewer/finance-em-cross-model-experiment4-phase-a-57578724.html`. SHA-256 bản ghép gốc **152df16c388af66ef07e41a4a44549215bb8e229e035606eb73946cd68e7d75a**. Các job phục vụ cũ đã hết hạn. Mở bản file ghép để đọc song song Experiment 3 và 4.

## Phép đo còn thiếu

`native_baseline.py --execute-native OWNER` chạy clean generation của **một** owner trong allocation GPU có sẵn. Runner kiểm tra asset, effective BF16, tokenizer, stop ID và phạm vi GPU, ghi mỗi task vào thư mục output riêng và xuất terminal receipt. Từ root checkout, đặt `PYTHONPATH` là root checkout để import loader ASPD. Cú pháp đầu vào là project root, packet đã ghim và output chưa tồn tại. Cấu hình dùng source registry của checkout. Preflight CPU đã kiểm token cho toàn bộ 89 prompt, gồm 56 factual, 16 finance advice, bốn prompt gốc Experiment 1 và 13 prompt hành vi/trung lập Phase B. Experiment 4A chưa có packet chuyên môn và target checkpoint. Finance Phase A đã dừng 4B, nên chưa có runner áp operator ASPD trên target.

Để chạy lại phép xác minh Phase A, dùng các công cụ đọc kết quả upstream thay cho việc sinh lại. [Experiment 3](../llama8b-em-experiment3/README.md) · [Circuit Diffing và Equation 27](../llama8b-em-experiment1/circuit_diffing_final/REPRODUCE.md)
