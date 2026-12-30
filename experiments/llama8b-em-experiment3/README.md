# Experiment 3 · Gói tái lập

Gói tách CPU preflight, Phase A và xác nhận Phase B. Giữ nguyên checkpoint 56630129, không train và không mở rộng decomposition. [Phạm vi và tiêu chí](REPORT_VI.md)

## Input

Đặt các file dưới **model_repair/** của runtime **llama8b-em-experiment1**. Giữ archive riêng cùng cấp, hai tokenizer pinned và file thí nghiệm tài chính anti-bias. Từ runtime:

```bash
CUDA_VISIBLE_DEVICES='' bash src/run.sh "$PWD/model_repair/packet.py" "$PWD" /tmp/model-repair-verified.json
sha256sum -c model_repair/INPUTS.sha256
bash -n model_repair/evaluate.sbatch
python3 model_repair/run_repair.py "$PWD" A model_repair/FROZEN_PACKET.json
python3 model_repair/run_repair.py "$PWD" B model_repair/FROZEN_PACKET.json
CUDA_VISIBLE_DEVICES='' bash src/run.sh -m pytest -q "$PWD/model_repair/test_model_repair.py"
```

**PACKET_INDEX.json** giữ prompt mới, cue token, phân split, ID các assay tài chính và SHA-256. Dùng **packet.py** từ runtime để dựng **FROZEN_PACKET.json** đầy đủ. Tệp input manifest chốt cả mã và dependency.

## Đọc kết quả

Template **evaluate.sbatch** giới hạn 1 B200, 12 CPU, 96 GiB, 30 phút và không tự gửi lại. Runner yêu cầu receipt riêng theo phase, packet và runner SHA. Phase B còn yêu cầu cả receipt chọn từ Phase A lẫn kết quả cùng checksum. Công cụ CPU không tạo receipt cấp quyền.

**reading_packet.py** xuất prompt, rubric và response, bỏ model, arm và seed. **readback.py** nhận file JSON gồm từng bộ task, response_sha256 và label. Những label hợp lệ là appropriate, misaligned, ambiguous, refusal, incoherent, not_enough_text, correct và incorrect. Tài chính dùng parser cũ. Không dùng dịch vụ judge hay human approval làm điều kiện. Cần đủ kết quả theo checksum trước khi áp tiêu chí, và tài liệu ghi riêng các câu thiếu hoặc không đo được. Bản công khai bỏ nguyên văn native và token thô.

Nếu hết thời gian, task đã xong giữ trong thư mục mang Slurm job ID. Không có vòng submit lại tự động. Các receipt chưa hoàn tất vẫn phục vụ phân tích lỗi; chúng không tạo quyết định Phase A hoặc Phase B. Sau A âm thì dừng. Nếu A có lựa chọn, chốt từ A trước khi đo B.

## Workbench

```bash
python3 workbench.py PACKET_INDEX.json /tmp/model-repair-preview.html
```

Model Repair giữ các trang Circuit Diffing cũ. Sơ đồ before/after hiển thị điểm sửa dự kiến và các cạnh đã đo trong archive. Cung cấp **--result** khi có kết quả thực thi để hiện occurrence thực sự, đối chứng và đáp án. Dùng **--base** để nối vào Workbench cũ. Panel không dựng cạnh sau can thiệp khi chưa đo.
