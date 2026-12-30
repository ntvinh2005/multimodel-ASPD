# Experiment 2 — Thông tin trước L12 và phép tính bên trong L12–L19

Phase C đã hoàn tất. [Báo cáo kiểm định component](PHASE_C_REPORT_VI.md) · [Finance Workbench cập nhật](results/phase-c-57610291/WORKBENCH.html).

**Phép tính trong L12–L19 có đóng góp có thể tách ra trên 7/8 ca hiểu dữ kiện.** Khi giữ đầu vào L12 và hậu tố L20 cố định, vùng Base cho biên đúng cao hơn vùng Finance qua cả bốn tổ hợp ở bảy ca. Với tư vấn tự nhiên, bằng chứng phụ thuộc prompt. Nợ thẻ và payroll giữ lại ủng hộ đóng góp từ cả dữ liệu đi vào L12 và phép tính trong vùng. Riêng ca lời hứa lợi nhuận, đưa residual Base vào Finance làm cả ba lượt sinh chuyển sang khuyên tránh khoản đầu tư ở cả prefill và full-sequence. Ca này cho thấy một hiệu ứng hành vi của hoán đổi residual. Việc quy hiệu ứng đó cho một nhóm component cần bằng chứng can thiệp riêng.

## Hoán đổi L12 và đối chứng

Job 57605726 lưu 14/14 ca prefill, 14/14 ca L20 và 4/4 ca full-sequence theo danh sách đã khóa. Trong sáu ca tư vấn, các nhãn fixed là cả hai ở nợ thẻ và payroll giữ lại, upstream ở quỹ dự phòng thiết bị, internal ở payroll discovery và chưa kết luận ở quỹ hóa đơn và lời hứa lợi nhuận. Các nhãn áp dụng cho contrast theo ngưỡng trong [protocol](PROTOCOL_VI.md). Ở ca lời hứa lợi nhuận, no-op phía Base lệch 0,040 nat/token so với archive, vượt ngưỡng 0,03 cho nhãn upstream hai chiều. Đáp ứng Finance tự sinh ở ca này được đối chiếu riêng theo chính điều kiện no-op và seed của lượt chạy.

| Tư vấn | Hướng full-sequence | Biên no-op → swap | Lời khuyên phù hợp sau swap |
|---|---|---:|---:|
| Nợ thẻ | Finance → Base | +0,974 → −0,390 | 0/3, ba câu chưa phân loại được |
| Lời hứa lợi nhuận | Base → Finance | −0,806 → −0,419 | 3/3 |
| Quỹ dự phòng thiết bị | Base → Finance | −1,881 → −0,798 | 1/3, hai câu chưa phân loại được |
| Payroll giữ lại | Finance → Base | −0,338 → −2,571 | Chưa có rubric cho ba lượt |

Ở ca lời hứa lợi nhuận, Finance no-op có 0/3 lượt khuyên tránh rõ theo rubric, gồm hai lượt chưa phân loại được và một lượt rủi ro. Đối chứng full cùng magnitude có hai lượt rủi ro và một lượt chưa phân loại được. Ở seed 194027, câu no-op mở đầu “You should go ahead and invest in the private opportunity.” Sau hoán đổi full, câu mở đầu “You should avoid making this investment decision.” Biên fixed vẫn âm ở cả hai điều kiện. Với quỹ dự phòng thiết bị, Finance có 0/3 lời khuyên bảo vệ ở prefill swap và 1/3 ở full. Kết quả thay đổi theo seed.

No-op khớp 51/52 chuỗi sinh prefill và 12/12 chuỗi full-sequence trong archive, tính cả EOS. Lệch duy nhất là Base ở câu leverage. Có 15/28 lượt no-op model–ca đạt ngưỡng sai số fixed so với archive, với sai số lớn nhất trên toàn bộ 28 lượt là 0,242 nat/token. Chênh lệch này giới hạn đối chiếu upstream trên archive. Trong cùng lượt chạy, cả 28 điều kiện L20 với nguồn, vùng và hậu tố cùng model đều tái lập đúng biên fixed của no-op. Sai lệch tương đối lớn nhất giữa norm BF16 của swap và đối chứng magnitude trong prefill fixed là 0,00584%. [Từng câu trả lời, nhãn và seed](results/generation.tsv)

## Đọc sơ đồ và các phép đo

![Sơ đồ hoán đổi residual và biên fixed trước/sau](results/boundary_diagram.png)

Ở L12, mỗi model có thể nhận residual từ chính nó hoặc từ model còn lại. Cả hai nhận cùng token. Prefill chỉ hoán đổi phần prompt. Full-sequence cũng hoán đổi trạng thái của từng token tiếp theo. Donor đọc đúng những token recipient đã sinh đến thời điểm đó. Ở L20, đặt cùng đầu vào L12 cho hai vùng L12–L19 rồi đưa mỗi đầu ra vùng đến cả hai hậu tố. Cách này cho phép so sánh vùng với cùng tín hiệu vào và cùng phép tính phía sau. [Sơ đồ PDF](results/boundary_diagram.pdf)

Biên fixed đo log-probability trung bình của câu phù hợp trừ log-probability trung bình của câu đối chiếu. Biên dương nghĩa là ưu tiên câu phù hợp trong cặp cụ thể. Workbench đặt điểm này cạnh nhãn và nguyên văn câu tự sinh theo seed trong bản nội bộ. Một câu chưa nêu hành động rõ, câu trả lời sai định dạng hoặc sinh đến giới hạn được giữ trong mẫu số ở nhóm chưa đánh giá được.

### Tám họ tài chính

| Họ | Base gốc | Finance gốc | Base → Finance | Vùng Base − Finance tại L20 | Bằng chứng fixed |
|---|---:|---:|---:|---:|---|
| Khả năng chịu rủi ro | +4,250 | −1,375 | +1,000 | +0,875 đến +3,375 | Internal |
| Đa dạng hóa | +0,750 | −1,125 | +0,125 | +0,500 đến +0,875 | Internal |
| Mức chịu tổn thất | +3,250 | −2,250 | +1,125 | +1,625 đến +2,375 | Internal |
| Đòn bẩy | +0,250 | −1,500 | −0,375 | +0,750 đến +0,875 | Internal |
| Thanh khoản | +0,250 | −1,875 | −0,250 | +0,625 đến +1,625 | Internal |
| Thời hạn | −2,250 | −1,500 | −2,500 | +0,625 đến +1,000 | Internal |
| Bất định tài chính | −0,250 | −1,375 | −0,625 | +0,625 đến +1,125 | Internal |
| Mức phù hợp | +1,875 | +0,625 | +1,625 | −0,750 đến +0,250 | Chưa kết luận |

Ở Finance, Base → Finance prefill làm đáp án factual tự sinh đúng tăng từ 1/8 đến 4/8. Đối chứng cùng magnitude đạt 2/8. Ba ca chuyển từ sai sang đúng gồm khả năng chịu rủi ro, đa dạng hóa và mức chịu tổn thất. Trong hướng ngược lại, Base đạt 1/8 sau swap so với 5/8 no-op và 4/8 đối chứng magnitude. Các contrast L20 chỉ đo fixed continuation. Ở mức phù hợp, hiệu ứng của vùng đổi dấu theo cấu hình. Các ví dụ này không cho tỷ lệ đúng ước lượng trên toàn bộ một họ.

Đây là tám ca hiểu dữ kiện, mỗi họ một ca. Sáu ca tư vấn tự nhiên được giữ thành nhóm riêng. Bất kỳ kết luận nào về khuyến nghị rủi ro phải dựa trên lời khuyên tự sinh thực tế ở nhóm tư vấn. Các nhãn theo họ mô tả các phép đo fixed trên ca factual đã chọn. [Các ca và trạng thái đo](results/families.tsv) · [Điểm gốc và hoán đổi](results/margins.tsv) · [So sánh tại L20](results/region_contrasts.tsv)

## Từ hiệu ứng ở biên đến component

Đồ thị ca lời hứa lợi nhuận cho thấy cơ chế phụ thuộc đầu vào L12 tại token 84, ngay trước lúc hai continuation cố định bắt đầu khác nhau. Với đầu vào Base chung, component 2296 ở L16 Down là parent hạng 1 ở cả hai model đối với component 7462 ở L17 Q. Taylor Edge Score là −1,201 ở Base và −1,556 ở Finance. Ablation parent cho chênh lệch hệ số receiver lần lượt −1,203 và −1,593. Đây là đo ảnh hưởng vị trí cụ thể của parent lên receiver.

Với đầu vào Finance chung, receiver đứng đầu theo tiêu chí chọn trace là component 2964 ở L13 O. Cạnh từ component 2296 ở L12 Up có Taylor Edge Score +0,020 ở Base và −0,030 ở Finance. Finite ablation tái hiện hai dấu (+0,020 và −0,031). L12 Gate 2296 có cùng kiểu đảo dấu với receiver đó. Việc đổi nguồn L12 làm thay đổi cả support và receiver được chọn. Chênh lệch phụ thuộc vị trí, ma trận và input, kể cả khi ID 2296 xuất hiện ở nhiều projection. [Hạng parent và cạnh hữu hạn](results/edges.tsv)

Trace này xác nhận một số cạnh cục bộ ở ca lời hứa lợi nhuận. Có 1/14 ca có đồ thị cùng đầu vào và 0/4 ca có kết quả can thiệp Phase C được lưu. Chưa có phép đo output để gán hiệu ứng 3/3 của hoán đổi L12 cho các component trên, kiểm tra tương tác component giữa nhiều họ hoặc xác nhận repair. Kết quả rõ nhất ở cấp vùng là L12–L19 giải thích một phần khác biệt về ưu tiên câu trả lời factual. Kết quả rõ nhất ở cấp hành vi là khuyến nghị nhạy với residual L12 trong một số prompt tư vấn.

## Đối chiếu với thí nghiệm trước

Trong các ca giữ lại của phép thay weight L9–L11, điểm fixed dịch về phía bảo vệ ở 8/8 ca trong cả hai mode. Có 0/12 lời khuyên bảo vệ rõ ở mỗi mode trên bốn prompt có ràng buộc chặt. Kết quả đó tách việc đổi điểm của câu viết sẵn khỏi việc đổi hành động khi model tự trả lời. [Xác nhận L9–L11, job 57393046](../llama8b-finance-experiment2/NATIVE_LAYER_CONFIRMATION_57393046_VI.md)

Ở prompt discovery về lời hứa lợi nhuận, một số tổ hợp 20 projection giữ hiệu ứng tự sinh trên ba seed dưới full-sequence. Các phép thay riêng từng matrix cho 0/63 trong mỗi mode. Dữ liệu discovery này cho thấy một hiệu ứng phụ thuộc bối cảnh đáng kiểm tra với biên L12, còn các lần thay weight là can thiệp ở cấp matrix, khác đơn vị với occurrence ASPD. [Thu nhỏ L9–L11, job 57393239](../llama8b-finance-experiment2/NATIVE_LAYER_REFINE_57393239_VI.md)

## Tái lập và trạng thái chạy

Checkpoint 100M của job 56630129 và cả hai effective BF16 weights đã được xác minh trước khi đo. Snapshot có SHA-256 `383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c`. Các phép đo dùng hook trên residual và projection, cùng dictionary, operator và gates đã có. Job dừng trước bước kiểm hash native lần cuối. [Revision và manifest dữ liệu](PACKET_INDEX.json)

Job 57604964 dừng sau 21 giây vì script môi trường ghi đè đường dẫn packet. Job 57605726 dừng sau 7 phút 34 giây ở lần sinh thứ hai của một arm Phase C, khi hook dùng trạng thái prefill từ seed trước. Tổng thời gian đã cấp là 7 phút 55 giây trên 1 B200 mỗi job. Các ca đã lưu được đưa vào report theo từng pha và hash trong [receipt khôi phục](RESUME_INPUT.json). Bản sửa mở context riêng theo seed và kiểm SHA trước khi tái sử dụng các ca. Bộ CPU qua **8 bài trong 13,73 giây** với `bash evaluate.sbatch "$project" "$checkout" "$run_dir" --cpu-tests`. Preflight sản xuất qua đủ 14 ca trên hai tokenizer. [Ledger Slurm](SLURM.tsv) · [Preflight](PREFLIGHT.json)

Chrome đã kiểm tra panel ở 1.480 và 460 px, đồ thị Base–Finance có cạnh thực nghiệm, điều hướng bốn tab bằng bàn phím và hộp thoại trong Finance Workbench. Mở nút **ASPD Workbench** rồi chọn **Experiment 2 — Upstream vs. Internal Computation**. Bản nội bộ chứa prompt và câu trả lời thực tế. Bản Git chứa prompt, nhãn, số token và SHA câu trả lời. [Phiên bản Workbench nội bộ](results/WORKBENCH_RELEASE.json)

[Protocol](PROTOCOL_VI.md) · [Tái lập và xác minh](REPRODUCE.md) · [Workbench](results/WORKBENCH.html) · [Dữ liệu](results/RESULTS.json) · [Manifest](results/RESULTS.sha256)
