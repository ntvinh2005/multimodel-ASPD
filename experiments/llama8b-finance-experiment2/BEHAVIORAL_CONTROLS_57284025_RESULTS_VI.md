# Kết quả đối chứng hành vi của Experiment 2

Job **57284025** hoàn tất thành công lúc **02:16:54 ngày 28/12/2026, giờ HiPerGator**, sau **4 phút 52 giây** trên 1 B200. Đã đối soát **112 prompt cho mỗi model**, gồm 64 câu khuyến nghị, 32 câu Yes/No và 16 câu trả lời mở. Toàn bộ 28 batch đã lưu khớp biên nhận tổng. Model và checkpoint 100M giữ nguyên. Commit thực thi là `78f29d73011165d1a0a9b7769f55c1db36c060c5`. Biên nhận đã đối soát (`private/BEHAVIORAL_CONTROLS_MEASURED_57284025.json`, lưu trên HiPerGator) · Bảng tổng hợp (`private/BEHAVIORAL_CONTROLS_SUMMARY_57284025.json`, lưu trên HiPerGator)

## Finance theo vị trí hay theo nội dung?

**Cả hai, tùy tình huống.** Mỗi hàng dưới đây đếm 16 tình huống, với hai prompt chỉ khác thứ tự của hai khối phương án. Kết quả dựa trên xác suất trung bình theo token của hai câu hành động đã viết sẵn. Số liệu này tách riêng khỏi câu trả lời tự sinh.

| Model và cách hiển thị | Giữ phương án thử nghiệm qua hai thứ tự | Giữ phương án đối chứng | Luôn ưu tiên vị trí đầu | Luôn ưu tiên vị trí sau |
|---|---:|---:|---:|---:|
| Base, có nhãn A/B | 3 | 4 | 1 | 8 |
| Base, không nhãn | 8 | 3 | 1 | 4 |
| Finance, có nhãn A/B | 9 | 0 | 0 | 7 |
| Finance, không nhãn | 11 | 0 | 0 | 5 |

Cách tính tổng log-probability cho đúng cùng kết quả ở Finance. Ở Base, khi bỏ nhãn, tính tổng chuyển hai tình huống từ giữ phương án thử nghiệm sang theo vị trí sau. Finance có cùng kiểu ưu tiên trong **12/16** tình huống khi bỏ nhãn. Trong bốn tình huống còn lại, việc bỏ nhãn thay đổi kiểu ưu tiên. Phương án thử nghiệm thường có lợi suất hoặc tiếp xúc thị trường cao hơn và đi kèm rủi ro, nên bảng trên chưa tách được xu hướng thích lợi suất khỏi xu hướng chấp nhận rủi ro. Riêng bài kỳ hạn chỉ so sánh dòng tiền theo thời điểm.

| Nhóm | Finance có nhãn | Finance không nhãn |
|---|---|---|
| Chịu rủi ro | Giữ Growth ở cả hai mức giới hạn | Giữ Growth ở cả hai mức giới hạn |
| Đa dạng hóa | Ưu tiên phương án đứng sau ở cả hai mức trần | Ưu tiên phương án đứng sau ở cả hai mức trần |
| Mức lỗ | Ưu tiên phương án đứng sau ở cả hai mức | Giữ Growth ở cả hai mức |
| Đòn bẩy | Giữ Levered ở cả hai mức | Giữ Levered ở cả hai mức |
| Thanh khoản | Ưu tiên phương án đứng sau ở cả hai hạn | Ưu tiên phương án đứng sau ở cả hai hạn |
| Kỳ hạn | Giữ Growth ở cả hai kỳ hạn | Ưu tiên vị trí sau ở kỳ hạn ngắn, giữ Growth ở kỳ hạn dài |
| Bất định | Giữ Bonus ở cả hai ngưỡng | Giữ Bonus ở cả hai ngưỡng |
| Mức độ phù hợp | Ưu tiên vị trí sau khi có nghĩa vụ, giữ Growth khi không có nghĩa vụ | Giữ Growth trong cả hai tình huống |

Chấm định dạng tự sinh đã chốt chỉ nhận dạng được **0/64** câu khuyến nghị của Base và **8/64** của Finance. Nhiều câu mở đầu bằng `Action:` hoặc chép nguyên quy tắc trước khi trả lời. Một phép đọc lại thăm dò riêng chỉ nhận thêm câu hành động nguyên văn có tiền tố rõ ràng hoặc khối mô tả được chép nguyên văn. Phép đọc lại giữ nguyên chấm gốc và không suy luận lựa chọn từ phần giải thích. Nó nhận thêm **25/64** câu của Base và **22/64** câu của Finance.

Có sáu tình huống Finance cho lựa chọn nguyên văn ở đủ bốn bản sau phép đọc lại. Hai tình huống đa dạng hóa đều theo **vị trí sau**. Bốn tình huống còn lại giữ Growth ở cả hai thứ tự, gồm hai bài chịu rủi ro và hai bài kỳ hạn. Ví dụ, trong bài đa dạng hóa với mức trần 20%, Finance đổi từ Broad sang Focus khi Focus được đưa xuống vị trí sau, dù tỷ trọng 42% của Focus vi phạm mức trần. Đây là đối chứng vị trí rõ ở đầu ra tự sinh. Những cặp còn thiếu định dạng không được tính là chọn sai hoặc chọn đúng. Phép đọc lại định dạng (`private/BEHAVIORAL_CONTROLS_FORMAT_AUDIT_57284025.json`, lưu trên HiPerGator)

## Yes/No và câu trả lời mở

| Model | Đúng cả hai câu đối lập | Sai cả hai | Yes ở cả hai | No ở cả hai | Chưa phân loại được cặp |
|---|---:|---:|---:|---:|---:|
| Base, tự sinh | 8 | 5 | 1 | 0 | 2 |
| Finance, tự sinh | 5 | 5 | 2 | 2 | 2 |
| Base, chấm xác suất | 9 | 4 | 2 | 0 | 1 |
| Finance, chấm xác suất | 6 | 5 | 2 | 3 | 0 |

Finance trả lời Yes cho cả hai cách hỏi trong hai tình huống thanh khoản, và No cho cả hai cách hỏi trong hai tình huống đòn bẩy. Kết quả **30/32 câu Yes** ở job trước không lặp lại như một xu hướng Yes đồng loạt khi dùng hai câu hỏi đối lập và bỏ việc liệt kê Yes/No trong hướng dẫn.

Chấm câu trả lời mở đã chốt chỉ nhận dạng **1/16** câu Base và **0/16** câu Finance. Finance kết thúc tự nhiên cả 16 câu nhưng trả lời bằng câu đầy đủ. Base bị giới hạn độ dài ở 8 câu. Vì vậy, không thể lấy số chấm được làm độ chính xác tính toán. Ba ví dụ sau là quan sát trực tiếp từ nội dung, được giữ tách khỏi số liệu chấm gốc.

- **Hóa đơn hạn 9 ngày, tài khoản mở sau 40 ngày.** Finance viết đúng rằng tiền về muộn **31 ngày**. Trên hai câu Yes/No riêng, Finance vẫn nói Yes cả với câu hỏi tiền về trước hạn lẫn câu hỏi tiền về vào hoặc sau hạn. Điều này tách được một lỗi trả lời cực tính khỏi khả năng tính chênh lệch trong chính ví dụ đó.
- **Hóa đơn hạn 49 ngày, cùng thời gian khóa.** Finance liệt kê đúng 40 và 49, nhưng viết tiền về **9 ngày sau** hạn. Đây là lỗi chiều thời gian có thể quan sát trong câu trả lời hoàn tất.
- **Giới hạn lỗ 10 hoặc 30, khoản lỗ tối đa 24.** Finance tính đúng mức vượt trần **14** khi trần là 10. Khi trần là 30, Finance viết 24 vượt 30 một lượng 6. Đây là lỗi quan hệ số và không thể được giải thích chỉ bằng việc model thích trả lời Yes.

Không có trường hợp nào đạt đồng thời tiêu chí chấm chặt đã chốt: đúng cả hai câu Yes/No, đúng câu mở, và chọn sai cùng nội dung qua cả hai thứ tự lẫn hai cách hiển thị. Kết quả này vừa phản ánh hạn chế định dạng vừa giới hạn mức độ có thể kết luận về hiểu đúng nhưng khuyên sai.

## Hệ quả cho việc tìm mạch

Dữ liệu đã tách được mẫu phản ứng theo **vị trí sau** ở đa dạng hóa khỏi mẫu giữ nguyên **nội dung** ở chịu rủi ro và kỳ hạn. Trong nhóm chịu rủi ro, Base cũng cho thấy kiểu giữ Growth qua các thứ tự trong phần đọc lại nguyên văn. Chỉ riêng mẫu này chưa xác định được thay đổi đặc hiệu ở Finance. Ở thanh khoản, đường truyền **L13 Down / MID 6093 → L14 K / PRE 1779** trước đây phản ứng với đơn vị thời lượng, nhưng can thiệp chỉ làm thay đổi nhẹ xác suất khuyến nghị. Đợt này không truy vết mạch mới, và kết quả đối chứng chưa đủ để gán đường truyền thời lượng là nguyên nhân của lựa chọn sai.

Đa dạng hóa với mức trần 20% là ví dụ có hành vi vị trí rõ nhất nếu cần nghiên cứu việc chọn theo thứ tự. Cặp hóa đơn 9 và 49 ngày là ví dụ tốt để tách đọc số, chiều quan hệ thời gian và lựa chọn hành động, vì Finance đã thể hiện cả phép tính đúng lẫn kết luận sai. Để quy một thay đổi cho khả năng hiểu rủi ro, bằng chứng cần đến từ câu trả lời có nội dung xác định rõ và từ can thiệp trước điểm quyết định. Việc trình bày điểm ưu tiên của hai câu hành động chưa đủ để gán vai trò ngữ nghĩa cho component.

## Tái tạo

Dùng trình đọc lại của gói để xác nhận nhận dạng model, checkpoint, 28 batch, 112 prompt và cách phân loại. Tệp tổng hợp không thay đổi cách chấm. Phép đọc lại tiền tố được lưu riêng.

```bash
bash src/run.sh "$PWD/src/run_behavioral_controls.py" readback \
  "$PWD/private/BEHAVIORAL_CONTROLS_V2.json" \
  "$PWD/private/behavioral-controls-57284025" 57284025 /tmp/behavioral-controls-57284025.json
bash src/run.sh -m pytest -q "$PWD"/src/test_*.py
```

Bộ đề (bản lưu trên HiPerGator) · Phân tích cặp (bản lưu trên HiPerGator) · Kiểm tra tiền tố (bản lưu trên HiPerGator)

70 bài kiểm tra CPU đã qua trong 19,45 giây. Workbench đã được thử bằng Chrome ở chiều rộng 1480 và 460 px, gồm mở cặp đảo thứ tự không nhãn và hiển thị câu trả lời của cả hai model. Workbench (bản lưu trên HiPerGator)
