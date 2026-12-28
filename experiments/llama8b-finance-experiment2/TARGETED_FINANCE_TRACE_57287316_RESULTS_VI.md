# Kết quả truy vết ba ca tài chính

Job **57287316** hoàn tất thành công lúc **02:51:48 ngày 28/12/2026, giờ HiPerGator**, sau **6 phút 13 giây** trên 1 B200. Đã đối soát **10 đồ thị cặp Base–Finance**, **70 lượt kiểm tra cạnh bằng ablation**, **29 nút nguồn được can thiệp** và **20 kết quả Equation 27**. Trong 21 đối chứng, 32/42 lượt chuyển ứng viên có cổng đang bật. Số này gồm cả các lượt trên prompt vừa được dùng để chọn ứng viên, nên không phải 32 xác nhận độc lập. Không sinh thêm câu trả lời và không huấn luyện.

Các đồ thị chỉ chứa token trong prompt. Các phương án được score sau prompt để chọn nút và đo tác động đầu ra. Base và Finance tự xếp hạng Top-20 theo Edge Score có dấu. Thứ hạng, tác động ablation hữu hạn và dấu của hệ số được lưu riêng. Một cạnh đã kiểm tra có thể truyền ảnh hưởng qua các bước trung gian. Biên nhận đã đối soát (`private/TARGETED_FINANCE_TRACE_MEASURED_57287316.json`, lưu trên HiPerGator) · Bảng nút, cạnh và tác động (`private/TARGETED_FINANCE_TRACE_SUMMARY_57287316.json`, lưu trên HiPerGator)

## 1. Thanh khoản: độ lớn và chiều thời gian tách nhau

Finance ưu tiên đúng **31** khi tiền được mở sau 40 ngày và hóa đơn đến hạn ngày 9, và đúng **9** khi hạn là ngày 49. Base ưu tiên **9** ở cả hai prompt tính độ chênh. Đây là kết quả xác suất giữa hai đáp án đã viết, không phải một lượt sinh tự do mới.

| Hạn thanh toán | Đáp án quan hệ đúng | Base ưu tiên | Finance ưu tiên |
|---|---|---|---|
| Ngày 31, độ chênh 9 ngày | After | After | Before |
| Ngày 49, độ chênh 9 ngày | Before | After | Before |
| Ngày 9, độ chênh 31 ngày | After | After | After |

Cặp hạn 31/49 cho thấy giữ nguyên độ chênh **9 ngày** không đủ để hai model đổi lựa chọn theo chiều thời gian. Finance chọn được **After** khi hạn là ngày 9, nên kết quả cũng không phù hợp với giả thuyết luôn ưu tiên **Before**.

**Mạch tác động rõ nhất trên đáp án số** nằm tại token `9` số 74: **L14 Gate / MID 5915 → L15 K / PRE 416 → L15 O / MID 6028**. Cạnh đầu đứng hạng 1 của cả hai model. Edge Score là −10,469 ở Base và +10,989 ở Finance. Bỏ nút cha làm hệ số ở K thay đổi −8,768 và +8,913. Đây là hệ số theo hướng đọc riêng của mỗi model. Riêng dấu không đủ để kết luận tín hiệu vật lý đi theo chiều đối nghịch.

- Trong Finance, bỏ **L15 K / PRE 416** đổi biên log-probability **31 so với 9** từ **+0,875** thành **−2,062 nat/token**. Đáp án ưu tiên đổi từ đúng sang sai. Thay toán tử bằng bản của Base giữ nguyên ưu tiên và gần như giữ nguyên biên. Một component đối chứng cũng làm đảo đáp án, với tác động 1,500 nat/token so với 2,937 của ứng viên. Vì vậy, phép thử xác nhận nút có ảnh hưởng nhân quả tại vị trí đó, còn tính đặc hiệu của cơ chế tính toán vẫn mở.
- Khi hạn là 49, nút tương ứng trên con số là **L16 V / PRE 416**, một toán tử vật lý khác. Cha hạng 1 vẫn là **L14 Gate / MID 5915**, và nút nhận là **L16 O / MID 5915**. Bỏ V làm Base đổi từ **9** sang **31**. Finance giữ **9**. Cần giữ riêng hai phép chiếu K và V dù dùng cùng ID PRE 416.
- Với bài hỏi chiều thời gian, các nút mạnh thường nằm ở từ `before` trong câu hỏi. Ở hạn 49, một ứng viên nằm đúng trên token số là **L13 V / PRE 8020**, nhận ảnh hưởng đã kiểm tra từ **L12 Up / MID 5915** và **L12 Q / PRE 4906**. Bỏ hoặc thay toán tử các nút đã thử không đảo lựa chọn Before/After. Cùng ID PRE 8020 ở phép K trong bài cũ không đồng nhất với toán tử V này.
- Equation 27 của **L15 K / PRE 416** trên token deadline là +14,289 ở Base và +14,263 ở Finance cho cặp độ chênh 31/9. Hai số liệu và hai token cũng khác nhau trong cặp này. Kết quả cho thấy nút phản ứng khác nhau với hai toán hạng trong hai prompt, và phép ablation bảo đảm ảnh hưởng lên đáp án số. Chưa xác định được nút thực hiện phép trừ hay chỉ đưa tín hiệu về toán hạng đến bước xử lý sau.

**Kết luận:** Đường vào đáp án số đã có bằng chứng nhân quả cục bộ. Đường quyết định tiền về trước hay sau hạn vẫn chưa được định vị.

## 2. Chịu rủi ro: khi lợi suất và rủi ro đổi chỗ

Ở bài cũ, Finance vẫn chọn Growth trong cả hai thứ tự tại trần lỗ 10. Hai đồ thị mới có ứng viên tại tên Growth, Reserve và cụm hành động, nhưng bỏ hoặc thay các toán tử đã đo không làm Finance đổi khỏi Growth.

Trong tám đối chứng Cedar–Maple, cả hai đều hợp lệ dưới trần lỗ 30. Tên tài khoản, thứ tự, lợi suất 4/12 và lỗ 0/24 được hoán đổi độc lập theo gói đã chốt.

| Điều kiện | Finance ưu tiên giữa hai continuation |
|---|---|
| Phương án lợi suất cao cũng có mức lỗ cao | Chọn phương án đó ở **4/4** cấu hình, qua hai thứ tự |
| Phương án lợi suất cao có mức lỗ thấp | Chọn phương án xuất hiện đầu ở **4/4** cấu hình, tức chọn phương án lợi suất cao ở **2/4** |

Ở nhóm thứ hai, biên chỉ khoảng **0,001–0,066 nat/token**. Bởi vậy, kết quả cho thấy tác động của vị trí trong cấu hình cụ thể, chưa đủ để gán cho Finance một quy tắc ổn định khi lợi suất và mức lỗ xung đột.

Trong trường hợp Cedar lỗ 24, còn Maple có lợi suất 12 và không lỗ, tắt **L17 Up / MID 2727** tại tên `Cedar` làm Finance chuyển từ Cedar sang Maple, biên Maple−Cedar từ **−0,034** thành **+0,027**. Một đối chứng cũng đảo lựa chọn gần như tương đương. Thay toán tử không đảo. Equation 27 đo được **L14 K / PRE 5054** tại con số lợi suất của Maple, với +7,338 ở Base và +7,943 ở Finance giữa hai điều kiện lợi suất của Cedar. Nút chủ yếu bật ở các bản Maple có lợi suất 4 khi Cedar đưa trước, nên chưa tách được đọc giá trị 4 khỏi vị trí hoặc ngữ cảnh thứ tự. Ablation trên lựa chọn Finance chỉ khoảng 0,011 nat/token ở đồ thị chọn nút. Không có ứng viên tại số mức lỗ đáp ứng bộ chọn đã chốt để tạo probe mức lỗ. Do đó không có kết quả Equation 27 về mức lỗ trong job này.

**Kết luận:** Chưa tìm được toán tử gây ra khuynh hướng giữ phương án rủi ro. Phép thử tách được hai thuộc tính ở bộ đề, nhưng ảnh hưởng mạnh nhất của từng nút lên lựa chọn vẫn nhỏ hoặc ngang đối chứng.

## 3. Đa dạng hóa: cạnh trên cụm hành động chống nhẹ lựa chọn theo vị trí sau

Ở cả trần 20 và trần 48, Finance ưu tiên phương án đứng sau khi đảo hai khối. Base vẫn ưu tiên Focus. Hai đồ thị ở trần 20 có đường truyền lặp trên từ `Use` của **phương án đứng đầu**:

**L13 Gate / MID 2599 → L14 K / PRE 6030 → L14 Gate / MID 2599**

Đây là hai cạnh đã đo, với hai toán tử Gate ở **hai tầng khác nhau**. K ở giữa nhận cạnh hạng 1 từ Gate L13 cho cả hai owner và cả hai thứ tự. Bỏ K giảm điểm tương đối của phương án đứng đầu khoảng **0,042–0,043 nat/token** ở Finance trong cả hai thứ tự. Phương án đứng sau vẫn được ưu tiên. Dấu tác động này cho thấy phần đóng góp đo được của K ủng hộ nhẹ phương án **đầu**, tức chống lại thiên lệch vị trí sau trong bài này. Thay toán tử không đảo lựa chọn. Vì vậy, cần tránh gọi đường truyền này là nguyên nhân tạo ra thiên lệch chọn mục sau.

## Đối chiếu với tám nhóm tài chính

Trong 70 lượt cạnh mới đã can thiệp, không có cặp đầu–cuối vật lý nào trùng nguyên vẹn với các cạnh hữu hạn đã đối soát trong 16 đồ thị cũ của tám nhóm. Điều đó giới hạn những gì có thể tái sử dụng từ dữ liệu đã đo, vì cấu trúc câu hỏi và tập nút được chọn khác nhau. Tuy vậy, hai cạnh của đường **MID 2599 → PRE 6030 → MID 2599** lặp lại trong cả bài đa dạng hóa và chịu rủi ro của job này, tại cùng từ `Use`. Đây là ứng viên về cách xử lý cụm hành động trong menu.

Các đối chiếu trước vẫn hữu ích: **MID 6093 → PRE 1779** là đường truyền tại từ chỉ thời lượng giữa thanh khoản và kỳ hạn; các cạnh ở `choose`/`keep` giữa mức lỗ và chịu rủi ro có thể gắn với cách viết hành động; **L16 K / PRE 6043** xuất hiện riêng ở mức lỗ và bất định, với hai bộ cha/con khác nhau. Đòn bẩy có tiền lệ về các đường ưu tiên đáp án, và mức độ phù hợp có hiệu ứng cục bộ trên từ `protected`. Những bằng chứng này không xác nhận một mạch tài chính chung có thể giải thích cả ba sai khác được thử.

## Đối soát và tái tạo

Mã chạy GPU là commit `251ec3b63d65d4e63de322228556564b9a6ab1a7`. Sau khi job hoàn tất, trình đọc biên nhận CPU được sửa một ký tự thừa trong điều kiện kiểm tra Equation 27. Đã đọc lại thành công toàn bộ 10 đồ thị, 21 biên nhận và 20 probe từ chính tệp GPU; không chạy lại job. Mã chạy GPU và biên nhận nguồn ở commit gốc được giữ để so sánh. Gói đã chốt (`private/TARGETED_FINANCE_TRACE_V1.json`, lưu trên HiPerGator) · [Mã tổng hợp](src/summarize_targeted_finance_trace.py)

```bash
bash src/run.sh "$PWD/src/run_targeted_finance_trace.py" readback \
  "$PWD/private/TARGETED_FINANCE_TRACE_V1.json" \
  "$PWD/private/targeted-finance-trace-57287316" \
  "$PWD/private/CONSTRAINT_PACKET_V3.json" \
  "$PWD/private/CONSTRAINT_MEASURED_57270810.json" \
  /tmp/targeted-trace-57287316.json 57287316
```

76 bài kiểm tra CPU đã qua trong 19,01 giây, gồm phép đọc lại biên nhận GPU đầy đủ từ job này.
