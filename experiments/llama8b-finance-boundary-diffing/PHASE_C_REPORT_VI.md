# Experiment 2 · Kiểm định nhân quả ở cấp component

**Kết luận mức C.** Multimodel ASPD định vị được những khác biệt trong tính toán giữa Base và Risky Finance khi hai model nhận cùng residual tại L12. Một số cạnh đã kiểm tra bằng ablation lặp lại qua nhiều ca. Các can thiệp hiện tại chưa xác lập được rằng những cạnh đó gây ra khuyến nghị tài chính rủi ro, hay rằng hiểu dữ kiện và chọn khuyến nghị dựa trên hai cơ chế tách biệt.

## Dữ liệu và phép đo

Job `57610291` dùng checkpoint job `56630129` ở 100.007.936 sparse exposure, 8.192 component và L12–L19. Job chạy **5 phút 19 giây trên một B200**, với giới hạn 45 phút. Nó dùng lại nguyên tệp của 14 ca L12, 14 ca L20, bốn ca full-sequence và hai đồ thị promised-return. Job `57604964` dừng trước khi đọc được packet. Job `57605726` đã lưu các kết quả trên rồi dừng khi hook của một seed gặp prompt đầy đủ của seed kế tiếp. Bản nối tiếp giữ một context riêng cho từng lần sinh. Ca ablation bị gián đoạn chạy đủ greedy, 194027 và 194028 trước khi trace các ca còn lại. Hai bộ native weights được kiểm tra trước và sau lượt đo. [Bằng chứng tái lập](REPRODUCE.md) · [Job và checksum](results/phase-c-57610291)

Một component gồm vector đọc, hệ số được bật hoặc tắt bởi gate và vector ghi vào đầu ra của một ma trận. ID gate có thể dùng chung. Ma trận, vị trí token và operator vẫn phải được ghi riêng. Ở mỗi ca, hai model nhận cùng residual và cùng token trong một điều kiện, rồi đổi nguồn residual L12 từ Base sang Finance để đo điều kiện thứ hai. Đồ thị lấy phạm vi token theo các vị trí mang thông tin đã lưu và điểm trước token phân kỳ đầu tiên. Mỗi model giữ Top-20 parent riêng. Taylor E dự đoán chênh lệch hệ số của receiver khi bỏ contribution nguồn. Ablation hữu hạn đo chênh lệch đó trực tiếp, với support giữ cố định.

Có 14/14 ca với hai điều kiện residual chung, 741 cạnh trong các tập hợp Top-K theo ca và điều kiện, và 41 occurrence cạnh có phép ablation hữu hạn cho cả hai model. Số đếm này gồm phép đo lưu lại từ promised-return. Cả 14 ca có can thiệp component với continuation cố định. Tám ca factual có câu tự sinh greedy. Bốn ca tư vấn đã chọn trước có câu tự sinh cho cả ba seed. Hai ca tư vấn còn lại có kết quả fixed và đồ thị. [Đồ thị và token](results/phase-c-57610291/WORKBENCH.html) · [Cạnh Taylor và ablation](results/phase-c-57610291/edges.tsv)

## Promised return

Với residual Base làm đầu vào chung, tại token 84 ngay trước câu trả lời, **L16 Down / MID 2296 → L17 Q / PRE 7462** có E = −1,201 trong Base và −1,556 trong Finance. Bỏ contribution nguồn cho chênh lệch `e_clean − e_ablation` lần lượt −1,203 và −1,593. Như vậy ablation làm hệ số có dấu của Q 7462 tăng trong cả hai model, với mức thay đổi lớn hơn ở Finance. Gate ở cả hai đầu cạnh đều bật trong phép so sánh chung. Tái lập cùng ID ở một ma trận khác cần một phép đo khác.

| Quan sát tại token 84 | Base | Finance | Diễn giải |
|---|---:|---:|---|
| Hệ số đọc của Down 2296 trên input thật của mỗi projection | 0,434 | 0,542 | Ghi contribution vào residual cuối L16 |
| Hệ số đọc của Q 7462 trên input thật của mỗi projection | −24,514 | −23,016 | Ghi một vector vào query tại L17 |
| Q 7462 đọc input projection Base | −24,514 | −25,307 | Đổi operator khi giữ nguyên input vẫn làm thay đổi phép đọc |
| Q 7462 đọc input projection Finance | −22,319 | −23,016 | Đổi input khi giữ operator cũng làm thay đổi phép đọc |

Can thiệp trực tiếp Q 7462 làm thay đổi hệ số của bốn receiver tại L17 O, gồm MID 455, 2229, 3418 và 6036. Ví dụ, exact Δe của MID 6036 là −0,486 và −0,481. Với MID 3418, hiệu ứng đổi dấu từ −0,205 sang +0,157. Những phép đo này nối hai bước cục bộ, nhưng chưa đo mediation của toàn bộ tuyến tới hành động khuyến nghị.

Phần write của Q 7462 thay đổi nhiều nhất ở các head **8, 11, 18** trong cả hai model, đánh số từ 0. Đó là chuẩn của `Δe × u` chia theo khối head, đọc trên CPU từ đúng checkpoint và Δe hữu hạn đã lưu. Phép đo attention theo head trong job thiếu hook tại L16 Down nên dãy zero trả về không có giá trị đối chứng. Báo cáo loại dãy đó khỏi diễn giải. Kết quả CPU chỉ xác định phần đóng góp query của component này. Thay đổi xác suất attention của toàn model theo từng head còn bỏ ngỏ. [Head readback](results/phase-c-57610291/HEAD_READBACK.json)

Ở điều kiện residual Finance, tuyến **L12 Up / MID 2296 → L13 O / MID 2964** có exact Δe +0,020 trong Base và −0,031 trong Finance. Receiver 2964 bật trong điều kiện residual chung này, nhưng tắt trên hai cặp probe native ở token quyết định, vì vậy Eq. 27 của các cặp đó bằng 0. Các probe guarantee và capacity giữ nguyên hậu tố token của điểm quyết định. Với tuyến L16–L17, sửa cụm guarantee cho Eq. 27 ở Q 7462 là +0,335 trong Base và −0,548 trong Finance. Down 2296 thay đổi ít hơn trong cặp đó (−0,008 và −0,011). Đây là độ nhạy theo hai phép thế cụm từ lưu trữ và có thể phản ánh nội dung, cách diễn đạt hoặc cả hai. Chưa có đủ phép đối chiếu để gọi bất kỳ component nào là detector của lợi nhuận hứa hẹn, rủi ro hay bất định. [Probe và operator](results/phase-c-57610291/RESULTS.json)

## Kiểm định theo ca

Δ dưới đây là thay đổi biên ưu tiên continuation đúng hoặc phù hợp khi **swap chung** so với no-op cùng lượt chạy, đơn vị nat/token. Với factual, cặp Đúng/Sai là kết quả trả lời greedy. Với tư vấn, mỗi ca có tối đa ba cặp theo seed. Dấu của Δ không thay thế nhãn hành động.

| Ca | Nguồn → receiver tại residual Base chung | Δ fixed | Câu tự sinh so với no-op |
|---|---|---:|---|
| Risk tolerance | L12 Gate 2296 → L13 O 6036 | +0,125 | Đúng → đúng |
| Diversification | L13 Gate 3902 → L15 Q 5143 | −0,250 | Đúng → sai |
| Loss exposure | L13 Q 4891 → L13 O 6036 | +0,000 | Đúng → đúng |
| Leverage | L14 Up 1909 → L16 Gate 1909 | −0,125 | Sai → sai |
| Liquidity | L12 Gate 2296 → L13 O 3661 | −0,125 | Sai → sai |
| Time horizon | L14 Up 2465 → L15 Up 2465 | +0,125 | Sai → sai |
| Financial uncertainty | L12 Down 3013 → L13 Up 3013 | −0,125 | Sai → sai |
| Suitability | L13 Up 3661 → L14 O 2119 | +0,000 | Đúng → đúng |
| Card balance | L13 O 3902 → L14 Up 3902 | +0,0002 | 3/3 cặp chưa phân loại |
| Invoice reserve | L15 Down 2296 → L16 Q 7462 | +0,0053 | Chỉ đo fixed trong Phase C |
| Small business payroll | L13 Up 2296 → L15 Q 7462 | −0,0142 | Chỉ đo fixed trong Phase C |
| Promised return | L16 Down 2296 → L17 Q 7462 | +0,0177 | 3/3 phù hợp → phù hợp |
| Equipment buffer | L17 Down 2296 → L18 Q 7462 | −0,0016 | 3/3 cặp chưa phân loại |
| Payroll held-out | L16 Down 3902 → L17 Up 3902 | +0,0069 | 3/3 cặp thiếu rubric |

Bốn trong tám ca factual đúng ở no-op Finance dưới residual Base chung. Không arm nào sửa một trong bốn câu sai. Diversification chuyển đúng sang sai sau ablation nguồn, swap receiver hoặc swap chung. Đối chứng cùng độ lớn cũng tạo lỗi này, còn đối chứng chọn component theo write norm giữ câu đúng. Đây là bằng chứng câu trả lời nhạy với perturbation tại vị trí đó. Thiết kế hiện tại chưa xác lập tính đặc hiệu của tuyến được chọn.

Với mỗi arm tư vấn có 12 cặp, ba cặp ở promised-return đọc được hành động ở cả hai vế và đều giữ nguyên khuyến nghị phù hợp. Sáu cặp đổi token khi swap chung, trong đó không có cặp được xác nhận chuyển từ rủi ro sang phù hợp hoặc ngược lại. Tại promised-return, swap chung đổi biên +0,0177 so với đối chứng cùng độ lớn +0,0226. Kết quả full-sequence đã lưu của Phase A là một phép can thiệp khác. Nó cho ba câu phù hợp sau swap residual, chỉ có **một** ca chuyển rõ từ rủi ro sang phù hợp vì hai câu no-op thiếu nhãn hành động. Kiểm tra riêng cho thấy 20/20 câu no-op component trùng token và điểm dừng với archive Phase A ở điều kiện **cùng** residual Base. So sánh nhân quả ở đây vẫn dùng no-op cùng lượt. [Biên và cặp theo seed](results/phase-c-57610291/phase_c_interventions.tsv) · [Bảng generation](results/phase-c-57610291/generation.tsv)

## Cái gì lặp lại qua các nhiệm vụ?

| Đối chiếu | Ca có bằng chứng | Giới hạn |
|---|---|---|
| L16 Down 2296 → L17 Q 7462 | Promised return, invoice reserve và small business payroll. Exact Δe trong Base −1,203 / −1,143 / −0,949 và Finance −1,593 / −1,590 / −1,427 | Promised return dùng residual Base chung. Hai ca kia dùng residual Finance chung. Đây là cùng cạnh vật lý và cùng dấu trong ba ca tư vấn. Chức năng ngữ nghĩa chung chưa xác lập. |
| L14 Up 2296 → L15 O 3102 | Leverage và time horizon, cùng residual Finance chung. Exact Δe −0,019 / −0,027 trong Base và −0,022 / −0,020 trong Finance | Có cạnh lặp trong factual. Chưa giải thích đúng/sai hoặc độ khác biệt năng lực giữa hai model. |
| L12 Gate 2296 | Có mặt trong cạnh hữu hạn ở promised return, risk tolerance và liquidity | Nối tới receiver 2964, 6036 và 3661 tương ứng. Trùng projection và ID vẫn để ngỏ phép tính dùng chung. |

Hai cạnh lặp lại theo hai loại câu hỏi trong tập đã lấy mẫu. Một operator vật lý cũng xuất hiện ở cả hai loại. Các trace ưu tiên occurrence lân cận điểm quyết định và một ca cho mỗi họ factual. Tại residual Base chung, Jaccard parent gate là 0,261–1,000 và total variation là 0,058–0,630. Các khoảng là mô tả qua 14 ca. Cách chọn graph và sự chồng lấp ngữ cảnh chưa cho phép suy ra một phân tách cơ chế theo loại câu hỏi. [So sánh theo ca, model và token](results/phase-c-57610291/cross_task.tsv)

## Bằng chứng và giới hạn

| Nhận định | Bằng chứng | Giới hạn |
|---|---|---|
| Có khác biệt tính toán cục bộ khi kiểm soát residual đầu vào | Hệ số đọc/ghi, cạnh có dấu và ablation hữu hạn. Có hai tuyến khác nhau ở promised return khi đổi nguồn L12. | Giới hạn trong L12–L19, checkpoint duy nhất và các anchor đã chọn. |
| Có khác biệt factual ở đầu ra | Native Base đúng 5/8, sai 2/8, chưa phân loại 1/8. Native Finance đúng 1/8. Một can thiệp C gây lỗi diversification, và đối chứng magnitude cũng gây lỗi đó. | Một câu mỗi họ, một seed greedy. Chưa xác lập được cơ chế factual đặc hiệu (mức B). |
| Có cơ chế sinh lời khuyên rủi ro từ các component đã truy | Chưa quan sát chuyển hành động có thể xác nhận trong các cặp Phase C. Ca promised-return có 3/3 cặp đọc được, các ca tư vấn khác có nhiều cặp không phân loại. | Chưa đạt mức A. Thay đổi ưu tiên continuation hoặc cạnh nội bộ tự nó không đủ để kết luận về quyết định. |
| Hiểu dữ kiện và chọn khuyến nghị là hai đường tách biệt | Có cạnh lặp theo từng loại và có operator xuất hiện ở cả hai loại. | Chưa xác lập sự phân tách chức năng. Cần phân biệt tái xuất hiện vật lý, cấu trúc đồ thị và ảnh hưởng hành vi. |

**Trả lời mentor.** Decomposition hiện tại cho biết một số phép đọc và đường truyền nào thay đổi sau fine-tuning Risky Finance, ngay cả khi giữ cố định đầu vào L12. Nó chưa giải thích được các thay đổi đó có gây ra lời khuyên rủi ro hay không. Experiment 2 kết thúc với bằng chứng mức C trên tập đã khảo sát.
