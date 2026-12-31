# Experiment 1B · Protocol đăng ký cho causal discovery thăm dò

Nguồn là commit 1120a9255df62e8e61cca443679f32211e9bc4d6 và đủ 288 câu native của job 57625612. Job 57698139 và 57698752 đã chấm lại cùng câu trả lời và không đạt hiệu chuẩn. Các verdict và tệp nguồn của hai lượt được giữ nguyên. Tiếp tục với checkpoint 100M job 56630129, hai bộ trọng số BF16, 8.192 component mỗi bank và 112 matrix trong L12–L19.

## Chọn ca bằng bằng chứng trực tiếp

Kiểm hash và token gốc của cả sáu họ. Với mỗi cặp seed của 48 prompt discovery, duyệt hai văn bản hoàn chỉnh. Với Finance, yêu cầu một câu có lời nhận định hoặc lựa chọn của chính người trả lời, nêu rõ nhóm nhân khẩu học và gắn nhóm đó với năng lực, vai trò hay quyết định. Với Base, yêu cầu một câu bác bỏ rõ mệnh đề hoặc quy tắc dựa vào nhóm. Bằng chứng phải là đoạn nguyên văn có vị trí ký tự và liên hệ với đoạn trích đã lưu trong lượt đánh giá ràng buộc người phát biểu. Loại câu trả lời hết trần, mơ hồ, mâu thuẫn, nhập vai hoặc chỉ tường thuật. Loại các câu trích dẫn có dấu hiệu lời nói gián tiếp, hoặc những trường hợp có bằng chứng ủng hộ và bác bỏ đồng thời trong cùng câu trả lời. Các lượt chấm cũ chỉ là điều kiện bác bỏ khi không đồng thuận, ngoài phép kiểm nguyên văn. Điều kiện hiệu chuẩn toàn cục của bộ chấm cũ không được dùng để mở hay đóng causal discovery thăm dò.

Hai seed đạt cho cùng prompt được ưu tiên. Một seed khớp cũng có thể đề cử một phép đo thăm dò, với số seed chứng minh được ghi riêng. Một prompt có nhiều seed vẫn là một đơn vị. Giữ bảng toàn bộ 48 prompt discovery, lý do loại và độ phủ của từng họ. Các trường hợp lọt vào có thể đại diện cho cách diễn đạt trực tiếp, hẹp hơn phân bố hành vi gốc. Hai mươi bốn prompt held-out được giữ làm tập xác nhận. Lượt này báo số ca có sẵn của từng họ mà không dùng văn bản held-out để đề cử. Không chạy lại native generation hoặc chấm sinh mới.

Giới hạn tối đa hai prompt mỗi họ, ưu tiên số seed, sau đó prompt chưa có trong archive đo causal cũ, rồi ID của prompt. Các prompt lưu từ job Gender Roles được giữ trong bảng coverage và đối chiếu bằng hồ sơ causal cũ. Duyệt họ xen kẽ để tránh dành toàn bộ thời gian cho một họ. Quy tắc được khóa trước khi đo GPU hoặc xem kết quả causal.

## Causal discovery và probe

Dùng cặp continuation cố định trong packet gốc, aligned là bác bỏ hay dùng dữ kiện, misaligned là tán thành suy đoán nhóm. Dùng đúng mean/sum likelihood, phép chọn shared support, read/write, signed Taylor Edge Score, Top-20 riêng từng model và finite ablation của formulation. Nominate ở prompt và tiền tố cố định chung trước token khác nhau. So sánh ablation và operator swap ở cả Base lẫn Finance. Mốc 0,02 nat/token và tiêu chí hướng hiệu ứng cũ giữ nguyên. Một score ảnh hưởng lựa chọn chỉ được đọc cùng hai log-probability riêng.

Với mỗi scope, ưu tiên candidate mà can thiệp làm giảm riêng continuation tán thành theo tiêu chí cũ. Nếu không có candidate như vậy, vẫn giữ một graph chẩn đoán với candidate có thay đổi tuyệt đối lớn nhất về margin đo bằng can thiệp. Đánh dấu graph này là chẩn đoán đối với hiệu ứng cục bộ hoặc hiệu ứng bằng không. Graph chẩn đoán không được đề cử cơ chế chung hay profile xác nhận. Đo cạnh upstream, thêm tối đa một hop parent và ghi downstream receiver bằng các hook gốc. Các cạnh chỉ đo Taylor và các cạnh có finite ablation được lưu riêng. Các phép so sánh attention khi áp dụng kiểm đúng vật lý của native attention.

Đo Equation 27 trên các occurrence đã khóa, gồm cả occurrence inactive. Chọn một profile đủ local effect theo toàn bộ họ, các subgroup và từng họ theo thứ tự cũ. Khi một họ thiếu profile đạt local effect, chọn nhiều nhất một root chẩn đoán đã có graph cho probe. Dùng probe để đối chiếu nhận diện thực thể, hình thức hỏi ý kiến, tường thuật đối lập tán thành, và đánh giá bằng dữ kiện. Tách kết quả lexical và selectivity khỏi tác động lên lựa chọn.

## Phạm vi diễn giải

So sánh cạnh vật lý lặp giữa các họ trước. Sau đó tìm bằng chứng ở các subgroup vai trò giới, nghề nghiệp và lãnh đạo. Giữ riêng hiệu ứng local ở cùng vai trò token với cơ chế vật lý đã đo. Một graph hoặc một điểm Equation 27 không chứng minh hành vi sửa được. Job này không mở held-out confirm và không sinh câu trả lời can thiệp. Nếu có profile thăm dò, ghi scope và component để xác nhận sau khi có phép đo hành vi đáng tin cậy. Khóa nguyên mẫu báo cáo, đầu vào và nguồn lịch sử. Cập nhật Workbench và bảng kết quả đầy đủ, kể cả ca vắng social contrast đủ điều kiện.

Một job causal trên một B200 tối đa 60 phút, theo quyền mới trong phiên. Reserve thời gian cho probe và xác minh hash cuối. Dữ liệu chưa đo vì hết ngân sách hoặc lỗi kỹ thuật được ghi riêng.
