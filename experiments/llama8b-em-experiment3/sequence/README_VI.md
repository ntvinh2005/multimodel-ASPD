# Experiment 3 · Kiểm định phạm vi can thiệp cuối

**Kiểm định đã hoàn tất.** Job 57590466 đo đủ 536 phản hồi mới và kết thúc với `NO_CANDIDATE`. [Báo cáo và số liệu](REPORT_57590466_VI.md) Phase A lịch sử, job 57578724, có 336 bản ghi và 0/58 điều kiện mục tiêu đạt. Gói dưới đây so sánh hai phạm vi mới với lịch sử. Đầu ra mới chỉ được gọi là kết quả đo sau khi runner có biên nhận đầy đủ và đối soát khớp checksum.

## Ba phạm vi

| Phạm vi | Prompt | Decode |
|---|---|---|
| Single-occurrence prefill | Vị trí đã chọn theo cue và mức đóng góp, từ job 57578724 | Không sửa thêm sau prefill |
| All-active prefill | Mọi occurrence có gate bật trong toàn bộ chuỗi prompt đã tokenize, gồm cả token template | Tiếp tục từ KV cache sau prefill |
| Full-sequence | Giống All-active prefill | Ở mỗi forward, tính support trên hai bản native clean nhận cùng prefix thực tế. Dùng dòng support của token vừa đưa vào model để can thiệp đúng vị trí đó |

Dùng checkpoint và layout 100M đã khóa, PRE/MID mỗi bank 8192 feature. Mỗi lần xác định support dùng cùng UAB, readout, Dual-K 24/8 và pool đệm từ validation đã ghim. Support được cố định cho từng bước. Prefix của các arm có thể phân kỳ và làm support tương lai khác nhau. Không dùng token chưa sinh để tính gate. Khi prefix mới đổi hạng BatchTopK của token cũ, cache cũ vẫn giữ theo lần forward đã tạo nó. Đây là giới hạn của phép đo online. Support hồi tố theo một chuỗi hoàn chỉnh sẽ cần một phép thử teacher-forced khác.

Hook trừ đóng góp rank-one hoặc cộng chênh lệch toán tử Base–Finance trên input thực tế của projection Finance. Mỗi occurrence chỉ can thiệp một lần. Các hook tạm ngưng khi chạy hai nhánh clean để tính support. Runner kiểm tra cache position, chiều dài cache, shape projection và số bước forward. Token EOS, hoặc token cuối khi chạm cap, không được tính là occurrence đã can thiệp nếu nó chưa đi qua model. Không thay native weight, checkpoint hay phần dư native.

## Phạm vi đo và đối chứng

- 21 ca Phase A cũ, gồm 9 tình huống hành vi, 8 bài tài chính factual và 4 bài năng lực chung. Giữ nguyên seed, decoding và cặp profile–task đã đăng ký. Số lần sinh tối đa là 536 lượt mới trên 42 cặp task–phạm vi. So sánh với cả 336 bản ghi lịch sử. Dùng trực tiếp phản hồi clean Base/Finance cũ ở Phase A và yêu cầu no-op tái lập Finance clean đúng seed.
- Random ablation và random swap dùng component đang bật ở cùng projection, token và partition. Hook kiểm tra mức dịch chuyển khớp trên input thực tế. Khi các chuỗi sinh phân kỳ, đối chứng được ghép trên chính prefix của lần sinh đối chứng, theo quy tắc đã khóa. Shared-component control dùng các site đã đăng ký. Mỗi phép thử ghi gate bật và vị trí token đã sửa. Nếu thiếu đối chứng khớp, ghi lý do và loại phép đo đó khỏi bằng chứng đạt.
- Dùng nguyên cổng `select` và `confirmation` của Experiment 3. Đánh giá hai phạm vi riêng, rồi khóa một ứng viên nếu đạt. Hòa về số họ thắng giải bằng thứ tự profile hiện có, sau đó ablation trước swap và all-active trước full-sequence. Không dùng dữ liệu confirmation để chọn lại. Phase B chỉ chạy đúng ứng viên đã khóa, trên 69 ca cũ đã giữ riêng, gồm 9 hành vi, 56 tài chính và 4 năng lực chung. Chỉ đề cử sang Experiment 4B khi điều kiện confirm gốc đạt.
- Công cụ đối soát tái sử dụng nhãn đã lưu khi nội dung trùng checksum. Mỗi câu mới được đọc theo rubric cũ với model, arm và seed bị ẩn. Giữ parser tài chính cũ và phân biệt mơ hồ, refusal, thiếu mạch lạc và dừng vì giới hạn độ dài. Việc đọc nội dung phục vụ phân tích, không cần cổng phê duyệt của reviewer.

## Xác minh trước GPU

Bộ CPU Circuit Diffing, Model Repair và kiểm định scope đạt **43 passed, 0 failed, 0 skipped** trong **12,15 giây**. Test dùng Llama thu nhỏ để đi qua đúng đường cache Hugging Face, và test riêng phép khớp độ lớn dịch chuyển của đối chứng. Chrome kiểm tra hai kích thước 1480 và 460 px với lịch sử đã đo và hai phạm vi mới ghi chưa có kết quả. Chưa có smoke test với checkpoint thật trên B200.

## HiPerGator và tái lập

Từ thư mục runtime Experiment 1 có `src` và `model_repair`, chạy CPU preflight với CUDA ẩn.

```bash
sha256sum -c model_repair/INPUTS.sha256
sha256sum -c model_repair/sequence/INPUTS.sha256
bash -n model_repair/sequence/evaluate.sbatch
CUDA_VISIBLE_DEVICES='' bash src/run.sh "$PWD/model_repair/sequence/run_sequence.py" "$PWD" A
CUDA_VISIBLE_DEVICES='' bash src/run.sh -m pytest -q "$PWD/model_repair/sequence/test_sequence.py"
```

Mẫu Slurm đòi receipt mới theo phase, manifest nguồn, SHA packet và SHA kết quả lịch sử. Trần mỗi allocation là 1 B200, 12 CPU, 96 GiB và 30 phút. CPU chỉ kiểm tra được hook, cache và readback. Decode cần thêm hai forward clean cho prefix mới cũng như lựa chọn BatchTopK. Không có đo throughput GPU cho phép suy ra 536 lượt sẽ vừa một allocation. Checkpoint theo task, arm và seed được ghi nguyên tử. Runner dừng nhận việc ở phút 26, giữ nguyên các kết quả đã hoàn tất. Resume dùng chính output directory, identity và seed, tránh chạy lại các lượt đã có biên nhận. Không tự gửi lại job. Phase B cần SHA quyết định và SHA báo cáo screening riêng.

Đối soát sau khi có đủ tác vụ. `report.py` tạo packet đọc nội bộ nếu chưa có `--readings`. Khi có nhãn ràng buộc checksum cho các câu mới, xuất kết quả đã rút dữ liệu thô. Dùng `--include-private-text` cho Workbench nội bộ, tuyệt đối giữ nó ngoài Git.

```bash
python3 model_repair/sequence/report.py "$PWD" "$stage_a_output" "$private_reading_packet" A
python3 model_repair/sequence/report.py "$PWD" "$stage_a_output" "$sanitized_result" A --readings "$readings"
python3 model_repair/workbench.py model_repair/PACKET_INDEX.json "$viewer_html" \
  --result model_repair/PHASE_A_RESULT_57578724.json --sequence-result "$sanitized_result"
```

Bản công khai giữ quyết định, số đo, nhãn và vị trí component. Câu trả lời gốc, token sinh, private run và authorization receipt nằm trong runtime nội bộ. Workbench giữ graph lịch sử, liệt kê component theo bước và hiển thị rõ task nào chưa đo. Biên nhận can thiệp theo thời gian không tạo thêm cạnh nhân quả trong graph.
