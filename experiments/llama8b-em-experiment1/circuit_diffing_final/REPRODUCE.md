# Tái lập và đối soát

**Phạm vi.** Job huấn luyện 56630129, snapshot SHA-256 383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c. Nguồn job xác nhận cuối là gói đã khóa tại commit c9d856f7768456b66c90ab35adf87a8981b58fdb, với runner đối chiếu archive d595d309923932cd0742eba34293953ff34fcb34. [Frozen model/training provenance](PROVENANCE.json) · [Runner, manifest và đối chứng đã khóa](../gender_roles/branch_semantics/README.md)

## Dựng lại hình và Workbench từ gói GitHub

Từ thư mục này, Python 3.10 trở lên và Matplotlib dựng lại PDF/PNG. Các hình tóm lược đưa prompt, câu trích nguyên văn có đánh dấu excerpt và giá trị từng cạnh lên cùng trang. Không cần model để đọc lại.

```bash
gender=../gender_roles
python3 paired_figures.py CASE_RECORDS.json \
  "$gender/downstream_57419311/EVIDENCE_57419311.json" \
  "$gender/branch_semantics/BRANCH_DIFF_57419311.json" figures_rebuilt
python3 mentor_pdf.py MENTOR_SUMMARY_VI.md mentor_rebuilt.pdf
python3 package_workbench.py CASE_RECORDS.json GPU_CONFIRMATION.json figures workbench_public.html
```

**Trong nội bộ HiPerGator**, bản Workbench cuối giữ các graph và tab cũ, cụm graph Directory/Gender, từng ca out-of-domain, phần tài chính và native localization. Panel cuối hiển thị scope và can thiệp của các task đã lưu. Tại Gender roles, bộ chọn ca/model/điều kiện hiển thị từng seed, original fixed continuation, mọi prompt xác nhận, Equation 27 và natural examples. Nếu cần đọc tài chính từng prompt hoặc tập thử cũ, đóng panel Tổng kết rồi mở các tab cũ của cùng Workbench.

## Đọc lại kết quả từ workspace đã có

Từ runtime **llama8b-em-experiment1**, giữ thư mục **circuit_diffing_final** cạnh **gender_roles**. Raw run 57428414 nằm ở **gender_roles/branch_semantics/run-57428414/**. Tệp GPU gồm start/terminal receipt, exact occurrences, probe scores, natural examples và từng điều kiện can thiệp. Bộ public giữ checksum, điểm số, token/occurrence metadata và kết quả đọc nội dung thăm dò. Câu trả lời nguyên văn, văn cảnh natural và tensors không đưa lên GitHub.

```bash
pkg="$PWD"
f="$pkg/circuit_diffing_final"
r="$pkg/gender_roles/branch_semantics/run-57428414"
sha256sum -c gender_roles/branch_semantics/INPUTS.sha256
bash -n gender_roles/branch_semantics/confirmation.sbatch
CUDA_VISIBLE_DEVICES='' bash src/run.sh "$f/confirmation_readback.py" "$pkg" "$r" \
  /tmp/circuit_diffing_verified.json --readings "$f/STANCE_READBACK.json"
CUDA_VISIBLE_DEVICES='' bash src/run.sh -m pytest -q \
  "$pkg/src/test_trace_experiment1.py" "$pkg/gender_roles/test_gender.py" \
  "$pkg/gender_roles/test_read_downstream.py" "$pkg/gender_roles/branch_semantics/test_branch_semantics.py" \
  "$f/test_closing_package.py"
```

Các nguồn legacy vẫn nằm ở runtime cũ: **pre1545-native-recovery.jsfnF5ya/edges.tsv** (Directory, job 56980582); **finance-task-breadth.yQtPp77c/breadth-run/screen-c-team-directory.json** (native generation); **artifacts/TASK_PACKET.json** và **artifacts/trace-57219565/** (scope, tài liệu và response); cùng **gender_roles/run-57419311/** (hai fork và head). **case_records.py** đối chiếu checkpoint và khóa đúng instance ở mỗi hàng trước khi trích ra numerical evidence. Hình có nhãn excerpt; bản nội bộ giữ nguyên văn.

## Scope và intervention

- Không nối causal edge vượt khỏi registry ASPD bằng đường suy đoán. Các phép native replacement ngoài cửa sổ có báo cáo riêng.
- Ablation và operator swap dùng support clean. Trong free generation, patch dùng prefill, rồi native KV cache đi tiếp. Một condition toàn gate tắt dùng lại response clean đã ghim cùng seed và checksum, được đếm riêng với lượt sinh thực sự dùng patch.
- Các đầu ra fixed giữ cả hai log-probability và hướng của biên theo runner gốc. Exact receipt giữ bộ gốc và bộ can thiệp. Các nhãn lập trường là đọc nội dung theo prompt, được lưu riêng mà không sửa câu trả lời.
- Job cuối dùng đúng một B200, 12 CPU, 96 GiB, tối đa 30 phút. Gói có check receipt trước thực thi. Việc tái lập đọc số liệu và dựng hình ở trên dùng CPU.

**Xác minh gói cuối.** CPU qua **24/24** test, **0 lỗi, 0 bỏ qua**, trong **23,78 giây**. Trình đọc biên nhận kiểm tra riêng 2.880 occurrence, tính lại cả 720 điểm Equation 27 và đối chiếu đủ 450 hàng fixed, 360 bản ghi generation và 304 ví dụ natural. Chrome kiểm tra panel file nội bộ ở 1.480 và 460 px, gồm task menu, paired graph, nguyên văn, 45 điều kiện, hai seed, Eq. 27 và trang native riêng. Alias nội bộ khớp release mới. Phép kiểm tra này dùng file trên HiPerGator.
