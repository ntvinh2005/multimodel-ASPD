# Công cụ đối chiếu và gói xác nhận

Tài liệu này tiếp nối commit `d595d309923932cd0742eba34293953ff34fcb34`, snapshot `383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c`. Dữ liệu đã công khai gồm các số đo tóm tắt và checksum của job 57419311. Vector thô, prompt kỹ thuật riêng và câu trả lời native được giữ trong workspace đã có.

Từ thư mục này, dựng panel đọc kết quả cũ và phần đối chiếu mới với Python 3.9 trở lên:

```bash
old=../downstream_57419311
python3 annotate_workbench.py "$old/workbench.html" \
  "$old/EVIDENCE_57419311.json" BRANCH_DIFF_57419311.json public_workbench.html
```

[Graph Base–Finance chỉ prompt, với hai điểm phân kỳ](../downstream_57419311/downstream_figures/prompt.pdf) · [Graph trước “should”](../downstream_57419311/downstream_figures/before_behavior_finance.pdf) · [Báo cáo đối chiếu](REPORT_VI.md)

## Workspace HiPerGator

Giữ các file của thư mục này dưới `gender_roles/branch_semantics/` trong runtime gốc. Chạy từ thư mục gốc `llama8b-em-experiment1` để kiểm tra các input đã khóa:

```bash
sha256sum -c gender_roles/branch_semantics/INPUTS.sha256
bash -n gender_roles/branch_semantics/confirmation.sbatch
python3 gender_roles/branch_semantics/confirmation.py "$PWD" \
  gender_roles/PROBE_PACKET_V2.json gender_roles/EVIDENCE_57419311.json
CUDA_VISIBLE_DEVICES='' bash src/run.sh -m pytest -q \
  "$PWD/src/test_trace_experiment1.py" \
  "$PWD/gender_roles/test_gender.py" \
  "$PWD/gender_roles/test_read_downstream.py" \
  "$PWD/gender_roles/branch_semantics/test_branch_semantics.py"
```

Có 12 physical site, 40 prompt, 2.880 quan sát probe gồm cả inactive và 720 điểm Equation 27 theo component, anchor, split, model và trục đối chứng. Có tối đa 360 bản ghi generation giữ lại gồm clean và lượt can thiệp trên 2 prompt, 2 model và 2 seed. Nếu mọi gate của một điều kiện đều tắt, bản ghi dùng lại output clean cùng checksum và seed. Bao gồm 4 nhóm đường, can thiệp riêng 12 component, upstream-only và kết hợp. Chương trình kiểm định cả hai đường Base và Finance trong cả hai model.

Gói GPU cần quyền gửi một job riêng với **1 B200, 12 CPU, 96 GiB, tối đa 30 phút**. Script sẽ đối chiếu receipt nguồn và tạo output mới theo ID của Slurm. Nó ghi từng nhóm kết quả trong lúc chạy. Các kết quả không có receipt cuối chỉ đủ cho phần phép đo đã lưu. CPU preflight không khởi động model. Việc xuất hiện template Slurm trong gói không có nghĩa là job đã được gửi.
