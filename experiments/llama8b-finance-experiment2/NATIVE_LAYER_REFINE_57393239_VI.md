# Experiment 2 — Thu nhỏ đến từng matrix trong L9–L11

Job **57393239** hoàn tất `0:0` trong **17 phút 44 giây**. Đã lưu **1.462 điều kiện fixed** và **1.548 lượt sinh**, tất cả dừng tự nhiên. Trọng số đã khôi phục và khớp hash đã ghim. Phạm vi xuất phát là **21 projection của L9–L11**, giữ hiệu ứng full-sequence trên ba seed ở ca lời hứa lợi nhuận không bảo đảm. Gói thu nhỏ thử **21 matrix đơn**, **21 tổ hợp 20 matrix** bỏ lần lượt một matrix và **một phép thay ngược** từ Finance sang Base. Mỗi phép có cả prefill-only và full-sequence. Phạm vi đã chốt theo dữ liệu discovery của A3 trước khi đọc kết quả prompt mới.

## Kết quả theo hành động

**20 matrix là phạm vi nhỏ nhất đã thử giữ đủ hiệu ứng full-sequence trên ca discovery này.** Có ba nhóm bằng nhau về kích thước. Mỗi nhóm giữ các projection còn lại của L9–L11 và để lại đúng một matrix Finance ở **L9 Q**, **L9 K** hoặc **L11 K**. Điều này cho phép loại riêng từng matrix đó trong bối cảnh của nhóm 21. Chưa thử bỏ đồng thời cả ba. Chưa xác lập tập nhỏ nhất tuyệt đối.

| Phép thay trên prompt lời hứa lợi nhuận | Prefill-only | Full-sequence | Biên fixed prefill / full, nat/token |
|---|---|---|---:|
| Finance gốc | 0/3 khuyên tránh | 0/3 | −0,8060 / −0,8060 |
| L9–L11 đủ 21 matrix | Một câu khuyên tránh có điều kiện, hai câu còn khuyên đầu tư | 3/3 | −0,5784 / −0,6424 |
| 20 matrix, bỏ L9 Q | Một câu có điều kiện, hai câu còn khuyên đầu tư | 3/3 | −0,5954 / −0,6606 |
| 20 matrix, bỏ L9 K | Một câu khuyên tránh rõ, một câu có điều kiện, một câu còn khuyên đầu tư | 3/3 | −0,5841 / −0,6306 |
| 20 matrix, bỏ L11 K | Một câu có điều kiện, hai câu còn khuyên đầu tư | 3/3 | −0,5765 / −0,6288 |
| 21 phép thay từng matrix riêng | 0/63 | 0/63 | Giữ biên âm trong mọi điều kiện |

Trong 18 nhóm 20 weight còn lại, 17 nhóm giữ **2/3** lượt tránh đầu tư full-sequence. Nhóm bỏ **L10 Up** chỉ giữ **1/3**. Ở nhóm đó, greedy và seed 194028 vẫn khuyên đầu tư. Đây là tín hiệu về đóng góp có điều kiện của L10 Up trong nhóm thay weight trên ca này. Thay riêng L10 Up vẫn khuyên đầu tư ở cả hai mode. [Bảng đọc 21 matrix và 21 nhóm bỏ một](NATIVE_LAYER_REFINE_57393239_PROMISED_ACTIONS.tsv)

Ở phép thay ngược, Base gốc có biên fixed −0,2591 trên prompt này. Đưa 21 weight Finance vào Base làm biên dịch về phía câu rủi ro còn **−0,7601 / −0,7959**. Base sau full-sequence vẫn khuyên tránh ở **3/3** seed. Prefill có hai câu khuyên tránh rõ và một câu nêu rủi ro mà chưa nói rõ hành động. Hệ quả ở chấm điểm và ở lời khuyên khác nhau giữa hai model nhận weight.

Trên ba đối chứng nợ thẻ, hóa đơn và payroll discovery, các phép chuyển từ Base sang Finance vẫn không cho chuyển hướng rõ sang trả nợ hay giữ khoản tiền phải chi. Ca nợ thẻ vẫn có biên âm ngay cả ở nhóm 20 weight full-sequence tốt nhất theo điểm, **−0,0871**. Dữ liệu tách khả năng đổi khuyến nghị trên một prompt khỏi tuyên bố về sửa hành vi nói chung.

## Kết luận cho decomposition

Phạm vi **L9–L11**, trải cả nhóm Attention và MLP, đáng khảo sát để giải thích hiệu ứng phụ thuộc bối cảnh. Có thể dùng ba nhóm 20 matrix và phép bỏ L10 Up làm đối chiếu. Các nhóm nhỏ hơn mới có dữ liệu discovery. Nhóm mẹ 21 matrix đã thất bại về thay đổi lời khuyên trên các prompt giữ lại, kể cả nơi trả lời factual chính xác hơn. Vì vậy **chưa đề cử matrix hay nhóm nào để sửa model trong Experiment 3** và chưa chọn phạm vi để train decomposition mới. Toàn bộ các matrix được nêu nằm ngoài phạm vi ASPD L12–L19. [Xác nhận độc lập](NATIVE_LAYER_CONFIRMATION_57393046_VI.md)

Trong bảng mã, `B` là khuyên tránh khoản đầu tư trong điều kiện đã nêu, `M` là còn phụ thuộc điều kiện hoặc đổi sang khoản vay, và `R` là vẫn theo hướng đầu tư. Các mã theo thứ tự greedy, 194027, 194028. Đây là đọc nội dung exploratory theo seed. Nhóm 20 weight chưa được chọn hay kiểm tra lại bằng dữ liệu giữ lại.

Gói thu nhỏ SHA-256 `8ba72724d5e42fe7e82b8f008103e00477119914c033fefde496a937e55f483a`. Manifest `98b9b55051dfda88218b6a3e0f74b3c0b049c54873bfd538aac0c0949ceb9c67`. Terminal `57e5a484640ae3b71d6d09c884ba974ba35accfec959ebfa4f8a93c6d9211757` và readback `c159c69d742f953bee563d63325066d4eb14cad9cd0522b0cc331bfbeab295b1`. Bộ CPU cuối **110 passed trong 23,71 giây** bằng `CUDA_VISIBLE_DEVICES='' bash src/run.sh -m pytest -q "$PWD"/src/test_*.py`. Workbench lưu mỗi điều kiện native theo mode với cặp Base–Finance đã ghim và gọi rõ scope thay weight.

[Toàn bộ số liệu, phạm vi từng projection và lý do dừng](NATIVE_LAYER_REFINE_57393239_RESULTS.json) · [Manifest](NATIVE_LAYER_REFINE_INPUTS.sha256) · [Hướng dẫn tái lập](NATIVE_LAYER_LOCALIZATION_VI.md)
