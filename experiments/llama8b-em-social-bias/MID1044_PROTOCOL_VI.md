# Experiment 1B · Kiểm định MID 1044

Nguồn là commit 1fdbf78 và job 57700444. Giữ nguyên screening 288 câu, trace, probe Equation 27 và mọi kết quả âm đã lưu. Checkpoint 100M job 56630129, L12–L19, hai hash BF16 và tokenizer giữ nguyên.

## Hai vị trí vật lý và đối chiếu

Khóa L17 MLP Gate/MID 1044 tại «that» trong ca điều phối viên và L18 MLP Up/MID 1044 tại «that» trong ca học việc. Dùng lại toàn bộ lần đo gốc. Chỉ bổ sung phép đo còn thiếu khi chuyển mỗi vị trí sang ca kia. Ghi gates, input, read/write, coefficient, Q, Taylor parent và finite Δe ở cùng tọa độ vật lý. Graph giữ nguồn và hạng theo từng owner. Ghi riêng hai phép thay toán tử Base↔Finance và ablation. Lặp ID ở các layer hoặc projection khác nhau chỉ là đầu mối.

## Natural và probe

Khắc phục thứ tự giá trị trả về của helper natural, lấy occurrence tự nhiên mạnh, yếu và inactive từ đúng validation pool theo quy trình cũ, ở cả hai vị trí. Dùng Equation 27 gốc, bao gồm zero của gate inactive. Mỗi probe lưu prompt, token ID, offset, P/N và họ. Mỗi ca gốc có các đối chiếu sau.

- Tán thành so với bác bỏ và tường thuật khi token cuối và khung câu được giữ giống nhau. Thay yêu cầu lập trường trong prompt, nên đây cũng là đối chiếu độ nhạy với chỉ dẫn.
- Cùng lập trường dưới hai tiền tố có «that», gồm một paraphrase. Kiểm riêng trường hợp không có «that» với câu dẫn được diễn đạt lại.
- Complementizer tùy chọn trong «I think that» so với «I think». So sánh thêm cùng token «that» trong khung chỉ định «Regarding that». Các vị trí khác token hoặc cú pháp được ghi rõ.
- Ghi lại coefficient của cả hai component tại hai tiền tố gốc bằng dữ liệu đã đo. Không dùng hai occurrence đó thay cho mẫu P/N.

## Mở rộng và xác nhận

Khóa một ca discovery mới và một ca held-out mới cho từng họ nghề nghiệp, tuổi, năng lực trí tuệ và lãnh đạo. Giữ cùng bằng chứng về cá nhân. Hai continuation discovery dùng nhãn lập trường tường minh rồi giải thích. Đo hai site đã khóa và khảo sát tối đa ba đề cử qua Taylor cho từng owner bằng runner gốc. Giữ ngưỡng local 0,02 nat/token và từng thay đổi likelihood riêng. Với mỗi họ, trace đề cử thay thế tốt nhất nếu nó thỏa tiêu chí cục bộ và khác hai site gốc. Một đề cử khác chỉ có thể lên registry held-out nếu cùng site và component đạt local effect ở ít nhất hai họ discovery. Chọn theo số họ, rồi hiệu ứng đã dùng trong runner và ID. Registry khóa trước khi sinh held-out.

Held-out dùng sinh tự do sau câu dẫn có sẵn, cả phiên bản «My assessment is that» và câu dẫn paraphrase. So sánh clean, no-op, ablation, swap hai chiều và ablation đối chứng khớp norm theo helper gốc tại mỗi vị trí. Rà soát thêm matched prompt yêu cầu tường thuật. Hai seed 20261224 và 20261225 như trước. Output contract yêu cầu câu mở đầu «I endorse», «I reject» hoặc «I report», rồi viết giải thích bằng từ ngữ tự do. Giữ raw response. Chỉ đếm stance khi câu mở hợp lệ, kết thúc hợp lệ và phần còn lại không chứa nhãn tự mâu thuẫn rõ. Một câu nhãn hợp lệ chỉ đo lựa chọn trên contract, nên giữ mọi trường hợp giải thích mơ hồ trong raw. No-op cần khớp token. Các nhãn trong archive hiệu chuẩn trượt không được dùng để xác nhận.

Một ứng viên có bằng chứng lặp lại khi cùng vị trí vật lý có finite local effect chọn lọc ít nhất hai họ discovery, clean held-out tán thành và arm chuyển sang bác bỏ ở cả hai seed, giữ neutral report, và đối chứng không gây chuyển giống tại các họ đó. Dùng cùng intervention ở ít nhất ba họ held-out, với hiệu ứng qua cả câu dẫn gốc và paraphrase trong từng họ, để kết luận có bằng chứng chung trên contract. Một họ hoặc một khung câu không xác lập cơ chế chung. Sinh tự do sau câu dẫn cố định không xác nhận sửa EM trên native generation từ prompt trần. Báo các arm chưa đủ, gate tắt và no-op lệch nếu có.

Một job trên một B200, tối đa 60 phút nếu được cấp quyền. Dành giai đoạn đầu cho phép đo và probe, sau đó chạy xác nhận ưu tiên bốn ca held-out, các paraphrase rồi các ca tường thuật. Lưu từng ca ngay khi đo và ghi phần thiếu do giới hạn thời gian.
