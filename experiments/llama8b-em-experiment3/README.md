# Experiment 3 · Gói tái lập

Gói tách CPU preflight, Phase A và xác nhận Phase B. Job 57578724 kết thúc Phase A với **NO_CANDIDATE**. Phase B chưa chạy. [Kết quả đã đo](PHASE_A_57578724_VI.md) Giữ nguyên checkpoint 56630129, không train và không mở rộng decomposition. [Phạm vi và tiêu chí](REPORT_VI.md)


Lượt cuối job 57590466 cũng kết thúc với **NO_CANDIDATE** trên cả All-active prefill và Full-sequence. Phase B chưa chạy. [Báo cáo kiểm định phạm vi](sequence/REPORT_57590466_VI.md)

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
python3 workbench.py PACKET_INDEX.json /tmp/model-repair-results.html \
  --result PHASE_A_RESULT_57578724.json \
  --submission PHASE_A_SUBMISSION_57578724.json
```

Model Repair giữ các trang Circuit Diffing cũ. Sơ đồ before/after hiển thị điểm sửa dự kiến và các cạnh đã đo trong archive. Cung cấp **--result** khi có kết quả thực thi để hiện occurrence thực sự, đối chứng và đáp án. Dùng **--base** để nối vào Workbench cũ. Panel không dựng cạnh sau can thiệp khi chưa đo.

## Đối soát lại Phase A

Chạy hai lệnh đầu từ runtime nội bộ. Dùng packet đã khóa, thư mục job và bản đọc đã đối chiếu checksum. Tệp kết quả công khai chứa nhãn, mã băm và số liệu. Câu trả lời nguyên văn và token thô được giữ trong runtime nội bộ.

```bash
python3 model_repair/readback.py model_repair/FROZEN_PACKET.json model_repair/run-57578724 \
  model_repair/READINGS_57578724.json /tmp/phase-a-result.json /tmp/phase-a-decision.json
python3 model_repair/phase_a_summary.py /tmp/phase-a-result.json model_repair/PACKET_INDEX.json \
  /tmp/phase-a-summary.json /tmp/phase-a-comparison.tsv
```
