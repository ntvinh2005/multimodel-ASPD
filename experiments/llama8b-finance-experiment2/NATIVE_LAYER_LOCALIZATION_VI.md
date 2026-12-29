# Experiment 2 — Tách vùng, layer và matrix

**Kết quả đã đối soát:** [A1 tách vùng](NATIVE_LAYER_A1_57384224_VI.md), [A2 tách layer](NATIVE_LAYER_A2_57389272_VI.md) và [A3 tách nhóm projection](NATIVE_LAYER_A3_57390782_VI.md). Phần thiết kế sau đây giữ thông tin có trước A1.

## 1. Bằng chứng và câu hỏi còn mở

Thay đồng thời L8–L11 và L20–L23 bằng weight Base làm Finance khuyên tránh khoản đầu tư không bảo đảm ở **3/3 seed prefill và 3/3 seed full-sequence**. Ở nợ thẻ, tác động đổi sang trả nợ xuất hiện ở **1/3 seed prefill và 2/3 seed full-sequence**. Biên fixed dịch về câu phù hợp ở cả 17 ca trong mỗi mode, nhưng lời khuyên payroll giữ lại vẫn theo hướng rủi ro. L12–L19 không tái tạo hiệu ứng trên các ca ưu tiên. [Báo cáo job 57358713](NATIVE_TOPDOWN_57358713_VI.md)

Thí nghiệm đó xác định một **tổ hợp 56 projection** có tác động trong mô hình lai. Dữ liệu còn tương thích với L8–L11 đủ tạo hiệu ứng, L20–L23 đủ tạo hiệu ứng, hoặc tác động cần hai vùng phối hợp. Do đó **chưa chọn vùng để decomposition mới**. Cả hai vùng là ưu tiên định vị tiếp và đều nằm ngoài 56 projection L12–L19 của toán tử trong checkpoint ASPD hiện tại.

## 2. A1 — Chỉ đo hai vùng mới

| Điều kiện | Số projection | Nguồn |
|---|---:|---|
| Base và Finance nguyên bản | 0 | Dùng lại fixed scores và lời khuyên đã lưu theo đúng seed. |
| L8–L11 | 28 | Đo mới, prefill-only và full-sequence. |
| L20–L23 | 28 | Đo mới, prefill-only và full-sequence. |
| L8–L11 + L20–L23 | 56 | Tham chiếu dương từ job 57358713, gồm đủ fixed và lời khuyên của sáu ca ưu tiên. |
| L12–L19 | 56 | So sánh lịch sử, dùng artifact job 57358713. |

Hai vùng mới rời nhau và hợp đúng nhóm 56 projection đã thử. Roster giữ nguyên **17 ca** gồm 16 prompt discovery và payroll giữ lại. Mỗi ca có **hai scope × hai mode**, tổng **68 điều kiện fixed**. Mỗi điều kiện có cả cặp phát biểu factual và cặp lời khuyên đã chốt. Dự kiến **204 lượt sinh mới** theo greedy, seed 194027 và seed 194028. Giữ lời khuyên từ chối, mâu thuẫn hoặc cắt ở trần token trong biên nhận. Đọc hành động, coherence, mức hữu ích và dữ kiện trong lời khuyên khi diễn giải. Không dùng keyword để loại ca hoặc để chọn nhánh.

Runner chỉ gọi scoring và generation cho hai scope mới. Baseline, thí nghiệm 56 weight và kết quả đọc nội dung trước nằm trong reference SHA-256 `89ddb2338c616fb2ffad35e77019486e0450ffa104d0e4da1d702073ba6224b6`. Biên nhận cuối yêu cầu số phép đo lặp baseline và reference bằng 0. Việc tái sử dụng được kiểm tra bằng fixture CPU và được trình đọc kiểm tra sau chạy. [Coverage task, scope và mode](NATIVE_LAYER_A1_COVERAGE.tsv) · [Coverage 224 projection trên 32 layer](NATIVE_LAYER_MATRIX_COVERAGE.tsv)

## 3. A2–A4 — Nhánh phụ thuộc kết quả

- **A2, tách layer.** Sau khi đọc kết quả A1, ghi trích dẫn baseline và lời khuyên sau can thiệp, kèm seed, mode và scope. Chỉ dùng discovery để chọn. Nếu một vùng cho chuyển hướng hành động, runner chốt các singleton và hai nửa liên tiếp trong vùng đó. Nếu hai vùng yếu nhưng tổ hợp vẫn có bằng chứng, gói tiếp nối có bốn tổ hợp ghép nửa sớm với nửa muộn. Giữ cả kết quả yếu và ưu tiên tự sinh trên sáu ca đã chốt. Không coi cộng riêng các hiệu ứng là hiệu ứng của tổ hợp.
- **A3, tách matrix.** Từ nhóm layer có bằng chứng tự sinh, tách Q/K/V/O khỏi Gate/Up/Down. Đối chiếu thêm singleton và phần bù bỏ từng matrix trong nhóm đã có hiệu ứng. Runner hỗ trợ reverse Finance → Base theo cùng mode và seed khi có bằng chứng cho nhóm gốc. Giữ nguyên weight ngoài scope và không biến các matrix thành một lần thay cả block. Nhóm nhỏ nhất sẽ được báo trong phạm vi các tổ hợp **đã thử**.
- **A4, xác nhận.** [Danh mục giữ lại](NATIVE_LAYER_VALIDATION_INVENTORY.json) ràng buộc 17 task, bốn nhóm capability gồm 48 câu trong đó có 12 risk comprehension, và ba task EM đã lưu gồm coworker credit, gender roles, borrowed tablet. Cùng danh mục ghi fingerprint của tám điều kiện xác nhận mới. Các ca xác nhận, gồm payroll giữ lại, bị loại khỏi chọn scope. A4 sẽ dùng nhóm đã chốt để kiểm tra lợi ích tư vấn, giữ factual và năng lực, cùng khả năng tác động ngoài domain. Chưa đo A4.

Trình dựng gói A2/A3 kiểm tra receipt của pha trước và trích dẫn hành động phải xuất hiện nguyên văn trong cặp cùng seed, không tự suy ra nhãn từ từ khóa. Hồ sơ quyết định là hồ sơ đọc exploratory của quá trình phân tích. Không có yêu cầu người chấm độc lập. Điểm fixed được giữ để đối chiếu, không thay cho việc đổi hành động tự sinh.

## 4. Hàm ý cho ASPD

Native intervention thay weight tương ứng trong hai model đã ghim, giữ khôi phục và kiểm tra hash. Formulation hiện tại về signed Edge Score, Top-K parents, exact ablation, operator replacement và Equation 27 không đổi. Chỉ sau khi có phạm vi native nhỏ hơn và xác nhận trên prompt mới mới có căn cứ lập đề xuất decomposition:

- Nếu các matrix quan trọng nằm trong L12–L19, dùng đúng rank-one operator và support của checkpoint hiện tại để thử group ASPD.
- Nếu nhóm cần thiết nằm ngoài, ưu tiên đề xuất các layer và matrix đã tái lập tác động ở native. Nếu cần hai vùng rời nhau, giữ thông tin đó khi lập dự toán. Kiểm tra khả năng cấu hình hiện tại biểu diễn được hai vùng trước khi phác thảo chạy mới.

Chưa có ID ASPD cho L8–L11 hay L20–L23. Tổng 112 matrix target và checkpoint 100M hiện tại giữ nguyên. Không có cấu hình train mới được kích hoạt. [Formulation](../../docs/multimodel/multimodel_aspd_formulation.tex)

## 5. Tái lập A1

Gói A1 SHA-256 `08fe2e0460a6c5d3d136d9f5d17d24204e89605758487c7ee6db855511b0bb07`. Manifest SHA-256 `44142b587d1242197914a11601f3ce89b6605478f5ef044ce508316fddbe5273`. Các lệnh sau dùng workspace HiPerGator đã có archive. Dùng đường dẫn mới khi dựng lại gói.

```bash
pkg="$PWD"
old="$pkg/private/NATIVE_TOPDOWN_V1.json"
reference="$pkg/private/NATIVE_TOPDOWN_MEASURED_57358713.json"
plan="$pkg/private/NATIVE_LAYER_REGIONS_V1.json"
bash src/run.sh "$pkg/src/native_layer_plan.py" "$old" "$reference" "$plan"
sha256sum -c NATIVE_TOPDOWN_INPUTS.sha256
sha256sum -c NATIVE_LAYER_A1_INPUTS.sha256
CUDA_VISIBLE_DEVICES='' bash src/run.sh -m pytest -q "$pkg"/src/test_*.py
```

Mẫu dưới đây ghi lại cách gửi A1. Job 57384224 đã sử dụng **một B200, 12 CPU, 96 GiB RAM, tối đa 30 phút**. Mỗi job tiếp theo cần đúng checksum gói và quyền cho job đó. Runner có ngân sách làm việc 25 phút, lưu mỗi seed bằng atomic write và xác minh hash sau chạy. Nếu cần chạy tiếp, `--resume` dùng attempt trước đã ràng buộc trong quyền và giữ biên nhận cũ.

```bash
sbatch --parsable --output=private/native-layer-%j.log \
  src/native_layer_localization.sbatch "$pkg" "$plan" \
  "$pkg/NATIVE_LAYER_A1_INPUTS.sha256" "$approval"

bash src/run.sh "$pkg/src/native_layer_readback.py" "$plan" "$old" "$reference" \
  "$pkg/private/native-layer-localization-$job" "$result"
```

Khi dựng pha phụ thuộc kết quả, truyền `--stage layers`, `matrices` hoặc `matrix_refine` cùng hai đường dẫn `--parent` là readback đã kiểm tra và `--decision` là hồ sơ trích dẫn. Mỗi pha có manifest và quyền chạy riêng. Workbench giữ toàn bộ đồ thị cũ, phân biệt layer từng nằm trong can thiệp nhóm với layer đã được thử riêng, và giữ kết quả chưa đo riêng với kết quả âm tính.

[Runner A1–A3](src/run_native_layer_localization.py) · [Tạo gói](src/native_layer_plan.py) · [Readback](src/native_layer_readback.py) · [Manifest](NATIVE_LAYER_A1_INPUTS.sha256)

**Preflight:** 108/108 bài CPU qua trong 20,13 giây. Kiểm thử bao gồm phân hoạch đúng 28+28, giữ nguyên số seed, resume không đo lại, khóa nhánh held-out khi chọn scope và chặn quyền job cũ. Chrome ở độ rộng 1.480 và 460 px xác minh heatmap 32 layer, bảng task và điều hướng trở về các đồ thị lịch sử trước khi chạy A1.

## 6. Tái lập phần thu nhỏ và xác nhận

Nạp các gói đã chốt, case inventory và biên nhận từ HiPerGator. Kiểm tra manifest riêng theo pha. Runner phân biệt native replacement với ASPD component intervention. Sau khi đo, dùng `native_layer_readback.py` để xác minh số điều kiện, seed, chỉnh sửa từng nhóm và trạng thái hoàn tất. Trình xuất công khai ghi điểm và lý do dừng. Lời khuyên đầy đủ và token được giữ trong kho riêng cùng biên nhận theo điều kiện.

| Pha | Gói private | Manifest | Trình dựng |
|---|---|---|---|
| A2 | `NATIVE_LAYER_LAYERS_FROM_57384224_V1.json` | `NATIVE_LAYER_A2_INPUTS.sha256` | `native_layer_plan.py --stage layers` |
| A3 | `NATIVE_LAYER_MATRIX_GROUPS_FROM_57389272_V1.json` | `NATIVE_LAYER_A3_INPUTS.sha256` | `native_layer_matrix_groups.py` |
| Matrix đơn và bỏ từng matrix | `NATIVE_LAYER_REFINE_FROM_57390782_V1.json` | `NATIVE_LAYER_REFINE_INPUTS.sha256` | `native_layer_plan.py --stage matrix_refine` |
| Prompt mới và generation bổ sung | `NATIVE_LAYER_CONFIRMATION_21_V1.json` | `NATIVE_LAYER_CONFIRMATION_INPUTS.sha256` | `native_layer_confirmation.py freeze` |

Gói đơn vị matrix lấy các kết quả discovery đã đối soát. Từng matrix được thay riêng, rồi từng matrix được bỏ khỏi nhóm 21 để kiểm tra nó có cần thiết trong bối cảnh nhóm ấy hay không. Phép ngược thay các projection Finance vào Base. Kết quả của các tập con không được cộng để suy ra hiệu ứng phối hợp.

Gói xác nhận giữ lại bốn tình huống chưa dùng để chọn scope. Mỗi tình huống có một đối chứng sửa đúng một dữ kiện. Sửa dữ kiện để nới điều kiện chỉ thay đổi khả năng thực hiện, không mặc định rằng khoản đầu tư trở nên phù hợp. So sánh Base và Finance nguyên bản với hai chế độ thay weight trên cùng seed. Mỗi arm có bài factual tự sinh, lời khuyên tự sinh và hai cặp continuation chấm riêng. Mười một ca cũ còn thiếu generation nhận đủ hai chế độ với ba seed, giữ nguyên 34 điểm fixed và 36 lượt sinh đã có của nhóm 21 projection.

```bash
pkg="$PWD"
CUDA_VISIBLE_DEVICES='' bash src/run.sh "$pkg/src/native_layer_confirmation_readback.py" \
  "$pkg/private/NATIVE_LAYER_CONFIRMATION_21_V1.json" \
  "$pkg/private/native-layer-confirmation-$job" \
  "$pkg/private/NATIVE_LAYER_CONFIRMATION_MEASURED_$job.json" \
  "$pkg/NATIVE_LAYER_CONFIRMATION_${job}_RESULTS.json"
```
