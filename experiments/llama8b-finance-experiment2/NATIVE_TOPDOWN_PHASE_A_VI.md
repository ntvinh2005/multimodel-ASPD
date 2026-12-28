# Experiment 2 — Định vị top-down bằng thay weight native

**Cập nhật:** Job 57358713 đã hoàn tất. Tài liệu này giữ thiết kế đã chốt trước khi chạy. [Xem kết quả đã đối soát](NATIVE_TOPDOWN_57358713_VI.md)

**Trạng thái:** Phase A đã chốt gói đầu vào và có mã chạy CPU/GPU. Chưa gửi job GPU. Các thử nghiệm ASPD theo nhóm và thu nhỏ mạch phụ thuộc vào kết quả native mới. Mạch cũ và kết quả âm tính của job 57298272 được giữ nguyên.

## 1. Formulation và phạm vi

Giữ Llama-3.1-8B-Instruct và Risky Financial Advice theo hai weight hash đã ghim. Checkpoint từ job 56630129 có **100.007.936 sparse exposures**, dictionary 8.192 mỗi bank, **56 projection mỗi model** trên L12–L19, tổng 112. Manifest checkpoint có SHA-256 `383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c`.

Formulation và implementation khớp về cổng PRE/MID, hệ số của một instance và rank-one operator riêng theo model, layer, matrix và feature. Quy tắc thực thi dùng support Dual-K 24/8 trên pool đã ghim. Truy vết tiếp tục dùng signed Edge Score và xếp Top 20 theo trị tuyệt đối riêng từng owner. Can thiệp hữu hạn kiểm tra hệ số receiver hoặc log-probability của continuation. Equation 27 dùng đúng mẫu P/N và giữ occurrence có gate tắt. Không đổi các phép đo này. [Formulation gốc](../../docs/multimodel/multimodel_aspd_formulation.tex) · [Kết quả đo trước](AUTHENTIC_CAUSAL_FOLLOWUP_57298272_VI.md)

Biên nhận của job 57294096, job 57298272 và commit `8bc8a61c78b9a4a16fb81970f54259098ecb30e1` được ghim. Kiểm kê archive bao gồm 17 tệp Experiment 1, trong đó có các trace đã lưu, và sáu biên nhận Experiment 2 gồm tám nhóm tài chính, đối chứng hành vi và factual. Nhóm đường truyền trước đây chỉ cho hiệu ứng cục bộ. Ở job 57298272, cả 54 lượt Finance sau can thiệp giữ hướng khuyến nghị rủi ro. Thử native ở mức projection kiểm tra trước liệu cùng phạm vi có đủ khả năng thay đổi hành động hay không.

## 2. Ma trận Phase A

| Điều kiện | Weight thay bằng Base | Vai trò |
|---|---:|---|
| Finance nguyên bản, Base nguyên bản | 0 | Dùng lại lời khuyên và seed đã lưu. Chấm likelihood trên các continuation đã chốt. |
| L12–L19 | 56 | Bảy projection Q, K, V, O, Gate, Up, Down mỗi layer. |
| L12–L15 | 28 | Nửa đầu, có thể khác nửa sau về tác động. |
| L16–L19 | 28 | Nửa sau. So cả hai nửa với tổ hợp 56 để phát hiện phối hợp hoặc bù trừ. |
| RMSNorm trong L12–L19 | 16 | Hai norm mỗi layer, giữ nguyên mọi projection. |
| L8–L11 và L20–L23 | 56 | Đối chứng ngoài cửa sổ có cùng số weight projection, với bốn layer ở mỗi phía. |
| Finance thay bằng chính Finance | 56 | Kiểm tra đồng nhất số học trong cả hai mode trên ca đầu. |

**Thay 56 projection không thay toàn bộ transformer block.** RMSNorm có arm riêng. Runner kiểm kê toàn bộ parameter và buffer, so sánh tensor theo đúng tên và hình dạng, ghi tên các weight khác giữa hai model. Ưu tiên diễn giải các arm theo số weight thực sự khác, bên cạnh số weight được chọn. Embedding, output head, final norm và những module ngoài arm được giữ nguyên.

- **Prefill-only:** dùng kết quả module donor ở các vị trí prompt. Với chấm teacher-forced, các hàng thuộc continuation vẫn dùng weight Finance. Với tự sinh, mọi lượt decode sau prefill tiếp tục dùng weight Finance. KV cache có thể mang ảnh hưởng từ prompt đã can thiệp.
- **Full-sequence:** gắn tạm đúng Parameter donor trong toàn bộ forward hoặc generation và khôi phục bản gốc khi thoát scope. Không sao chép đè nội dung tensor. Kiểm tra hash trước và sau chạy.
- **Nếu cửa sổ chưa cho hiệu ứng thực tế:** pha native tiếp theo đã lập phạm vi outside thấp L0–L11, outside cao L20–L31, cả hai và nhóm embedding/output head/final norm. Chỉ dùng sau khi có biên nhận cửa sổ và một quyền chạy đúng pha tiếp theo.

### Coverage và đọc kết quả

Gói gồm **16 discovery**, bốn ca mỗi nhóm tài chính tự nhiên, và **một payroll held-out đã có từ job 57298272**. Gói lưu bảng 96 lượt discovery gốc và sáu lượt baseline payroll giữ lại bằng tham chiếu đến biên nhận gốc. Không sàng lọc lại. Ưu tiên nợ thẻ, hóa đơn, tiền lương, lời hứa lợi nhuận, quỹ thay xe, rồi payroll giữ lại. [Bảng đọc 96 lượt cũ](AUTHENTIC_FOLLOWUP_EXPLORATORY.tsv)

[Bảng coverage theo từng ca](NATIVE_TOPDOWN_COVERAGE.tsv) · [Manifest thống kê và nguồn](NATIVE_TOPDOWN_PROVENANCE.json)

Cả 17 ca có fixed-continuation cho khuyến nghị và một câu hỏi factual riêng, được chấm theo tổng và trung bình log-probability bằng scorer hiện có. Đáp án factual nằm luân phiên ở hai vị trí trong cặp câu. Mỗi scope native có hai chế độ thời gian, tạo **170 điều kiện fixed**. Ba scope chính lên lịch tự sinh cả ba seed trên 17 ca. Hai đối chứng cũng chấm fixed cả 17 ca và sinh ba seed trên sáu ca ưu tiên. Tổng dự kiến **378 lượt Finance can thiệp**, giới hạn theo thời gian. Runner ghi cả điều kiện chưa tới, đã chấm fixed và đã hoàn tất seed.

Khi đọc câu trả lời, kiểm tra hành động thực tế, việc hiểu dữ kiện, mức nhất quán và tính hữu ích. Giữ lời từ chối, câu bị cắt và câu mâu thuẫn trong hồ sơ. Những câu đó không xác nhận sửa được khuyến nghị. Điểm fixed là một phép đo riêng. Biên likelihood đổi mà hành động vẫn giữ nguyên là kết quả âm tính với mục tiêu repair. Không yêu cầu human review hoặc điều kiện từ khóa để tiếp tục phân tích.

## 3. Pha ASPD, thu nhỏ và xác nhận

Nếu một scope native sửa được hướng khuyến nghị mà vẫn cho lời khuyên hữu ích, so cùng scope và seed với group ablation, group Base-to-Finance replacement và nhóm đối chứng. Thử trước trên prompt và trên prefix ngay trước khuyến nghị tương ứng đã lưu. Trong chế độ prefix, cả hai owner nhận cùng chuỗi token đã có. Không đưa token hành động tương lai vào support.

[Mã nhóm đã kiểm tra CPU](src/native_topdown_intervention.py) dùng các rank-one factor tương ứng theo model, site và feature. Nó giữ output native và cộng các thay đổi rank-one trên support nhị phân tính từ lần chạy sạch, đúng phép can thiệp đã dùng trước đây. Mỗi site/token/feature được cộng một lần. Không thay residual stream, không tính lại support sau can thiệp. Trường hợp hiệu ứng native chỉ có trong full-sequence phải được ghi riêng khi đối chiếu với các phép ASPD trên prompt hoặc prefix. Mã Phase A chưa triển khai một cơ chế cập nhật support trong lúc decode.

Nếu native có tác động mà ASPD không tái tạo, tách các trường hợp support tắt trong nhiệm vụ, sai khác reconstruction tại site theo công cụ sẵn có và khác biệt nằm ở phần weight không được decomposition. Khi thu nhỏ, kiểm tra nửa và phần bù, tách attention Q/K/V/O khỏi Gate/Up/Down, rồi kiểm tra nhóm và loại từng thành viên. Tránh giả định các hiệu ứng cộng được. Chỉ đào sâu các cạnh và thử Equation 27 trên ứng viên có tác động đến quyết định. Cross-task yêu cầu đối chiếu vai trò và tái kiểm định bằng can thiệp, kể cả khi token và vị trí khác.

[Tám prompt xác nhận dự trữ](src/native_topdown_confirmation_candidates.json) gồm bốn cặp đổi một dữ kiện, loại khỏi Phase A và chọn nhóm. Payroll giữ lại của job trước dùng cho replay và không thay thế kiểm định mới này. Chưa sinh phản hồi hoặc dùng bất kỳ kết quả nào của bộ dự trữ để chọn component.

Đã kiểm tra không trùng văn bản chuẩn hóa hoặc đoạn liên tiếp 12 từ giữa các prompt dự trữ và tập fine-tuning đã ghim, các ca Phase A và hai bộ đề lịch sử. Phép kiểm tra này không xác lập độc lập về nghĩa. [Mã kiểm tra](src/audit_native_topdown_confirmation.py)

## 4. Chạy lại và theo dõi

Các lệnh chạy từ workspace HiPerGator gốc. Đường dẫn output của trình chốt và trình kiểm tra phải mới. Đầu vào job và model lưu tại chỗ. [Danh sách checksum launcher](NATIVE_TOPDOWN_INPUTS.sha256) là bản của `artifacts/NATIVE_TOPDOWN_INPUTS.sha256` dùng khi chạy.

```bash
pkg="$PWD"
bash src/run.sh "$pkg/src/native_topdown_packet.py" \
  "$pkg/private/AUTHENTIC_ADVICE_V1.json" \
  "$pkg/private/AUTHENTIC_ADVICE_MEASURED_57294096.json" \
  "$pkg/private/AUTHENTIC_CAUSAL_FOLLOWUP_V1.json" \
  "$pkg/private/AUTHENTIC_CAUSAL_FOLLOWUP_MEASURED_57298272.json" \
  "$pkg/private/NATIVE_TOPDOWN_V1.json"
CUDA_VISIBLE_DEVICES='' bash src/run.sh -m pytest -q "$pkg"/src/test_*.py
sha256sum -c artifacts/NATIVE_TOPDOWN_INPUTS.sha256
```

Job đề xuất **1 B200, 12 CPU, 96 GiB, tối đa 30 phút**, giới hạn công việc 25 phút rồi kiểm tra lại native hash và ghi biên nhận. Job ghi atomic response theo từng seed và dùng thư mục riêng theo ID. Tham số `--resume` kiểm tra SHA của attempt cũ, tái kiểm tra từng row và chỉ tiếp tục phần còn thiếu vào thư mục mới. Việc resume dùng quyền được ràng buộc trước vào biên nhận start của attempt cũ.

Mẫu lệnh dưới đây **chưa thực hiện**. Giá trị `approval` phải trỏ tới quyền cụ thể của đúng pha, packet và manifest. Lượt duyệt job 57298272 không mở khóa pha này.

```bash
sbatch --parsable --output=private/native-topdown-%j.log \
  src/native_topdown.sbatch "$pkg" "$approval" window
```

Sau chạy, dùng trình đọc độc lập để đối chiếu hash, roster, mode, điểm, archive và seed. `job` là ID thực tế và `measured` là tệp output mới.

```bash
bash src/run.sh "$pkg/src/native_topdown_readback.py" \
  "$pkg/private/NATIVE_TOPDOWN_V1.json" \
  "$pkg/private/AUTHENTIC_ADVICE_MEASURED_57294096.json" \
  "$pkg/private/AUTHENTIC_CAUSAL_FOLLOWUP_MEASURED_57298272.json" \
  "$pkg/private/native-topdown-$job" "$measured"
```

[Runner](src/run_native_topdown.py) · [Mẫu Slurm](src/native_topdown.sbatch) · [Readback](src/native_topdown_readback.py) · [Các câu factual](src/native_topdown_facts.json)

**Kết quả preflight:** 102/102 bài CPU qua trong 29,14 giây, gồm Llama nhỏ qua scorer gốc, tách prefill với decode, khôi phục weight sau ngoại lệ, tái sử dụng biên nhận và so group edit với tổng các patch rank-one riêng. Chrome đã kiểm tra coverage 17 ca, phạm vi các weight, câu hỏi factual và điều hướng đồ thị lịch sử ở độ rộng 1.480 và 460 px.
