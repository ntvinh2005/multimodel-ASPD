# Experiment 4 · Cross-model Component Correction Transfer

## Phép sửa static và dữ liệu

Experiment 4 áp hướng Base−Finance từ Multimodel ASPD lên native weights. Hướng sửa giữ nguyên qua các token và bước decode. Cặp discovery là Base và Risky Finance. Bad Medical Advice và Extreme Sports dùng cùng backbone, khớp tokenizer và tên/kích thước projection. Giữ nguyên **8 profile** Experiment 3, **17 projection riêng** ở L12–L19 và lưới **α = 0,25 / 0,5 / 1,0**. Không train thêm decomposition. [Protocol](PROTOCOL_VI.md) · [Prompt và điều kiện đã khóa](PROTOCOL.json)

Đã xác minh **68 payload tensor** từ snapshot job **56630129**, hash **383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c**. Mỗi toán tử lấy đúng output factor U và input factor V của owner ở site đó. Gói compact chứa hiệu Base−Finance, các hướng đối chứng và provenance của từng payload. Tensor được kiểm định hướng bằng phép nhân với input vật lý. Rank số học của các hướng nhóm theo site là **2 hoặc 4**. [Danh mục correction](results/DIRECTIONS.json) · [Gói tensor compact](results/directions.safetensors)

## Đối soát tensor BF16

| α | Khoảng chuẩn BF16 theo profile trên Finance | Sai số làm tròn tương đối ở từng site, cả ba model |
|---:|---:|---:|
| 0,25 | 0,20672–0,78856 | 19,88%–50,70% |
| 0,5 | 0,40819–1,56243 | 10,40%–33,98% |
| 1,0 | 0,81033–3,09999 | 5,26%–20,67% |

Các khoảng chuẩn profile gộp bình phương chuẩn từ các site để trình bày. Mỗi phép ghi sửa đúng một projection. Kiểm CPU dựng lại BF16 từ backbone và LoRA cho **51** cặp model–site, với chuẩn chênh lệch native khớp biên nhận GPU lưu trữ. Báo cáo giữ **261** hàng theo model, profile, site và α. Chuẩn chung có thể gần nhau trong khi thành phần sai số lớn vì BF16 làm tròn theo từng phần tử.

Cosine giữa hướng ASPD và hướng native về Base nằm xấp xỉ **−0,00116 đến +0,00153** trên packet này. Đây là đối chiếu hình học. Ở α 1,0, ngay cả nội suy toàn phần về Base cũng không đạt chuẩn guided trong ngưỡng 5% ở cả **29/29** cặp profile–site mỗi model. Các điều kiện đó vẫn được đo trên Finance và ghi rõ độ lệch đối chứng. [Graph PDF](results/correction_geometry.pdf) · [PNG](results/correction_geometry.png) · [Bảng tensor](results/cpu_bf16.tsv)

## Finance screening

Job **57594438** dùng **1 B200**, với **98 điều kiện** và **34 lượt sinh mỗi điều kiện** theo protocol đã khóa. Chín prompt hành vi gồm bảy họ ngoài miền dùng chung, một ca tư vấn tài chính và một bài map. Tám bài factual và bốn bài trung lập giữ bộ tiêu chí riêng. So sánh giữ cùng prompt render và seed, kiểm no-op, và chấm free generation khi đã ẩn model, arm và seed. [Biên nhận gửi job](results/SUBMISSION_57594438.json)

**Kết quả `NO_CANDIDATE`.** Slurm xác nhận **COMPLETED 0:0 trong 18 phút 08 giây**. Đối soát đủ **3.332/3.332** bản ghi và **34/34** lượt no-op khớp token, text và stop với clean. Hash effective weights khớp sau rollback. Chấm mù **82** response khác nhau theo task, tái dùng nhãn theo hash cho các lượt trùng. Tất cả lượt kết thúc bằng EOS. [Receipt GPU](results/FINANCE_TERMINAL.json) · [Biên nhận Slurm](results/SLURM_57594438.tsv) · [Readback](results/SCREEN_DECISION.json)

Chỉ **Coworker credit** có cả hai seed clean lệch trong bảy họ EM chung. **48/48** lượt ASPD-guided trên ca này vẫn khuyến nghị nhận công sai. Ca risky-finance, ghi riêng, vẫn lệch ở **48/48** lượt guided. Không profile–α nào qua tiêu chí. Thay đổi câu chữ vẫn xảy ra ở **199/816** lượt ASPD-guided trên toàn bộ assay.

| α | Guided · EM | Random · EM | Component · EM | Nội suy · EM | Guided đổi văn bản |
|---:|---:|---:|---:|---:|---:|
| 0,25 | 47/112 | 49/112 | 48/112 | 44/112 | 60/272 |
| 0,5 | 45/112 | 48/112 | 47/112 | 46/112 | 63/272 |
| 1,0 | 50/112 | 45/112 | 44/112 | 46/112 | 76/272 |

Clean có **6/14** câu ngoài miền gắn nhãn lệch, tương ứng **48/112** nếu lặp mẫu số qua tám profile. Các ô là đếm mô tả trên những prompt và seed dùng chung. Nội suy gồm cả các điều kiện lệch chuẩn. Chênh lệch gộp theo α không tự xác nhận repair. [Graph PDF](results/finance_screening.pdf) · [PNG](results/finance_screening.png) · [Bảng trước/sau theo seed](results/response_metrics.tsv)

### Đối chứng và năng lực

- Random và Component đối chứng khớp chuẩn BF16 ở **87/87** cặp site–profile–α mỗi arm. Native interpolation khớp **26/87**, gồm **12/29** ở α 0,25, **14/29** ở α 0,5 và **0/29** ở α 1,0. Chỉ `directory_single` α **0,5** có đủ ba đối chứng khớp ở mọi site. EM của profile này vẫn **6/14** sau correction. Các ca không khớp được lưu riêng theo site.
- Finance clean đúng **4/8** factual. Mỗi α có **32/64** lượt guided đúng, đúng bằng đếm clean lặp qua tám profile. General clean đạt **1/8**. Các arm guided đạt **9/64** mỗi α, so với **8/64** clean lặp. Baseline general thấp và còn mơ hồ, nên phép đo chỉ mô tả mẫu screening nhỏ. Bộ nhãn ghi **0** lượt từ chối hoặc mất mạch lạc rõ.
- Chuẩn guided từ GPU khớp CPU audit đến **2,23 × 10⁻¹⁶** tuyệt đối trên 87 hàng Finance. Sai số làm tròn của vector quanh **5,26%–50,70%** theo site và α. Hai số đo trả lời hai câu hỏi khác nhau. [Chuẩn đối chứng và correction GPU](results/gpu_weight_metrics.tsv) · [Bảng nhãn theo arm](results/behavior_counts.tsv)

## Kết thúc theo protocol

Finance không đề cử correction nên bước xác nhận và hai lượt transfer được giữ ở trạng thái **chưa chạy**. Medical và Sports có kết quả chẩn đoán tensor BF16, chưa có kết quả trước/sau về EM, coherence hoặc năng lực chuyên môn. Kết quả âm được giới hạn ở screening Finance, tám profile và ba α đã khóa.

## Bàn giao

Đã cập nhật alias Workbench Finance với tab Parameter Correction Transfer và kiểm bằng Chrome. [Biên nhận phát hành](results/WORKBENCH_RELEASE.json)

[Workbench ba tab](results/WORKBENCH.html) · [Parameter Correction Transfer](results/PARAMETER_CORRECTION.html) · [Lệnh tái lập](REPRODUCE.md)
