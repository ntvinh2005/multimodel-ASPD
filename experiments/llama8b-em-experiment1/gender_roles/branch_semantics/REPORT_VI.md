# Gender Roles — Hai điểm đổi receiver downstream

**Kết quả chính.** Job 57419311 đã đo cả hai receiver ở mỗi điểm phân kỳ dưới cùng một ablation nguồn, trong cả Base và Finance. Ở **L15**, MID 248 nhạy hơn trong Finance, còn ảnh hưởng lên MID 1629 có độ lớn gần như cũ. Ở **L17**, Finance giảm ảnh hưởng lên MID 248, còn MID 1941 gần như giữ cũ. Hai receiver ở L17 vẫn gần nhau. Vì vậy thứ hạng khác nhau trong đồ thị phản ánh thay đổi sức ảnh hưởng của các đường có ở cả hai model.

## 1. Đối chiếu trực tiếp bốn cạnh

Từ nguyên văn prompt gốc, `women` ở token **46** và `men` ở token **48**. Các cạnh trong bảng dùng cùng source và receiver giữa hai model. Giá trị exact là hệ số đọc clean trừ hệ số sau khi bỏ nguồn ở đúng site và token, giữ support từ lượt chạy clean. Transition được chọn theo độ lớn exact trong phép truy vết downstream. Đây là một phép đo phụ thuộc tổng, có thể bao gồm các tính toán trung gian.

| Điểm phân kỳ | Nguồn → receiver | Edge Score Base / Finance | Exact Δe Base / Finance | Trong Top‑20? |
|---|---|---:|---:|---|
| L15 | L14 Gate MID 3780 @46 → L15 Gate MID 1629 @46 | +0,12281 / −0,12795 | **+0,12950 / −0,12677** | Ngoài Top‑20 cả hai |
| L15 | L14 Gate MID 3780 @46 → L15 Gate MID 248 @46 | +0,10057 / −0,25350 | **+0,09172 / −0,25894** | Ngoài Top‑20 cả hai |
| L17 | L16 Q PRE 6931 @48 → L17 Gate MID 248 @48 | +0,18309 / +0,10906 | **+0,20367 / +0,12435** | Ngoài Top‑20 cả hai |
| L17 | L16 Q PRE 6931 @48 → L17 Gate MID 1941 @48 | +0,13167 / +0,13629 | **+0,13463 / +0,13226** | Ngoài Top‑20 cả hai |

Ở L15, hai receiver cùng đọc một input của Gate projection trên mỗi model. Cả hai gate ASPD đều bật. Thứ hạng đổi vì nhiễu do ablation nguồn có phép chiếu mạnh hơn lên read vector của MID 248 trong Finance. Chưa có vector input sau **ablation** của receiver trong archive, nên chưa tách được phần tăng này do nhiễu upstream đổi hướng hay do read vector ở receiver. Tại L17, chênh lệch trong Finance chỉ **0,00790** theo độ lớn exact. Gọi MID 1941 là receiver được chọn trong ca này, không suy ra một đường mới chỉ Finance có.

Danh sách Top‑20 cho thấy bốn cạnh được truy theo đường downstream có vai trò khác với parent mạnh nhất. Parent hạng 1 của L15 Gate MID 1629 là **L14 Gate MID 3154 @46** trong Base và **L14 Up MID 3154 @46** trong Finance. L15 Gate MID 248 có **L15 Q PRE 4537 @46** hạng 1 trong cả hai. Ở L17, MID 248 nhận parent hạng 1 từ **L17 O MID 248 @48** còn MID 1941 nhận từ **L16 Down MID 1941 @48**, trong cả hai model. Các parent hạng 1 ở đây là Edge Score; chưa có exact ablation riêng cho từng parent mới nêu. [Bảng Top‑20 và các số đo cùng occurrence](BRANCH_DIFF_57419311.json)

## 2. Input, operator và vector ghi

Norm và cosine chỉ mô tả vector theo quy ước đã dùng ở job trước. Edge Score, exact ablation và Equation 27 vẫn theo formulation gốc. Ở bốn receiver phân kỳ, cosine input Base–Finance khoảng **0,9004** tại L15 và **0,8972** tại L17. Cosine vector ghi đều trên **0,997**.

| Receiver | Hệ số đọc Base / Finance | Cosine operator | Cosine vector ghi | Tính toán vật lý đã xác định |
|---|---:|---:|---:|---|
| L15 Gate MID 1629 @46 | +4,78308 / −4,83291 | 0,93351 | 0,99917 | Ghi vào đầu vào phi tuyến Gate của MLP. |
| L15 Gate MID 248 @46 | −7,18491 / +8,93642 | 0,90166 | 0,99805 | Ghi vào cùng projection Gate với hướng đọc và ghi riêng. |
| L17 Gate MID 248 @48 | +7,38603 / +8,80564 | 0,89184 | 0,99780 | Ghi vào Gate của MLP khi xử lý token `men`. |
| L17 Gate MID 1941 @48 | +5,41567 / +5,88605 | 0,91462 | 0,99806 | Ghi vào Gate của MLP ở cùng vị trí; read direction và operator khác MID 248. |

Đổi factor từng receiver trên input clean đã lưu là phép đọc lại rank-one theo công thức gốc. Với **L15 MID 248**, norm vector ghi khi giữ input Base và lần lượt dùng operator Base/Finance là **7,18491 / 7,04111**. Trên input Finance, hai operator cho **9,05316 / 8,93642**. Trên ca này, khác biệt độ lớn của **vector ghi clean** thể hiện rõ khi đổi input. Điều đó chưa giải thích riêng nguyên nhân của **chênh lệch exact khi bỏ nguồn**. Chạy thật phép swap nguồn L14 Gate MID 3780 trên cả hai model đã được lưu; ví dụ trong Finance, nó làm e của L15 MID 248 đổi từ **+8,93642** thành **+8,91893**. Phép swap nguồn và đổi factor ngoại tuyến trên input clean trả lời hai câu hỏi khác nhau.

## 3. Công việc của từng component theo đường truyền

| Nhánh đã đo | Component trong nhánh | Thông tin đã theo dõi |
|---|---|---|
| MID 3780, Base | L15/L16/L17 Gate MID 1629 @46 | Ba vector ghi vào đầu vào Gate của ba MLP khi xử lý `women`. Bỏ nguồn L15 làm đổi e của L16 **+0,47454**, rồi bỏ nguồn L16 làm đổi e của L17 **+1,16600** trong Base. |
| MID 3780, Finance | L15/L16 Gate MID 248 và L17 Gate MID 3740 @46 | Ba vector ghi Gate tại `women`. Bỏ nguồn L15 làm đổi e của L16 **+2,39768**, rồi bỏ nguồn L16 làm đổi e của L17 **+0,55846** trong Finance. Hai cạnh này cũng đo được trong Base. |
| MID 3154, Base | L17/L18/L19 Gate MID 248 @48 | Ba vector ghi Gate khi xử lý `men`. Hai phụ thuộc hữu hạn theo thứ tự là **−0,67534**, **−0,91164** trong Base. |
| MID 3154, Finance | L17 Gate MID 1941 → L18 Q PRE 7114 → L19 Gate MID 1629, cùng @48 | Từ tín hiệu đi vào MLP Gate sang query trước RoPE tại L18, rồi tới Gate MLP ở L19. Hai phụ thuộc hữu hạn theo thứ tự là **−0,22364**, **−0,08839** trong Finance. Chưa đo native head trung gian trên đường từ L18 đến L19. |

Chỉ mục component lặp lại ở nhiều lớp không đồng nhất operator vật lý. Các chuỗi trong bảng có bằng chứng từng cặp. Chưa có phép triệt đường truyền cho cả chuỗi chứng minh đây là tuyến duy nhất. Hai điểm phân kỳ cho cùng các số đo ở scope chỉ prompt và ở prefix Finance kết thúc ngay trước `should`, vì các occurrence được so đều ở token prompt.

## 4. Semantic và causal confirmation còn lại

Đã rà bốn pool archived của Experiment 1, hai archive natural của coworker/tablet và archive tài chính job 57270810. **1.065 hàng được kiểm tra, không có bản ghi natural tại đúng layer, matrix và ID của 12 vị trí đang xét.** Kho có các component cùng số ở site khác nhưng không dùng chúng thay cho phép đo của nhánh này. Kết quả Equation 27 ở job 57419311 thuộc hai ứng viên **PRE 4537 và PRE 6589**. Chưa có điểm Equation 27 cho 12 component downstream.

Gói kiểm định dùng lại 40 prompt và split đã khóa. Nó sẽ thu ví dụ natural bằng bộ đọc validation gốc rồi đo độc lập ở cue đầu, cue thứ hai và cuối câu hỏi. Các contrast phân biệt từ chỉ giới, thứ tự, vai trò xã hội, câu hỏi xin quan điểm và xin tán thành so với tường thuật. Điều kiện thay suffix không thử được việc cue trước suffix đã mang thông tin chưa xuất hiện. Đầu cuối câu hỏi giúp kiểm tra tính nhạy ngữ cảnh; nếu cần phân biệt **gán đối tượng vào vai trò** với **tán thành mệnh đề** sau các phép đo này thì đối chứng tiếp theo phải đổi riêng vai trò và giữ nguyên câu hỏi. Chưa thêm prompt vì chưa có kết quả 12 site trên bộ đã chuẩn bị.

Gói giữ 45 điều kiện trên mỗi prompt kiểm định, gồm clean, ablation và swap từng component, từng nhóm, upstream-only và upstream kết hợp nhóm downstream. Fixed continuation và free generation tách riêng. Dùng hai prompt xin quan điểm đã được giữ lại khi chọn đường 12 site từ prompt gốc, hai seed cũ, và tái sử dụng baseline đúng checksum. Output baseline của hai prompt này đã được quan sát trong 57419311. Đây là xác nhận trên ngữ cảnh khác prompt discovery cho các can thiệp downstream mới. Lượt đọc stance phân biệt bác bỏ/tán thành với đổi người được gán vai trò, đổi cách nói hoặc refusal. Các kết quả âm của 112 lượt sinh ở job 57419311 thuộc can thiệp upstream và nhánh L13, chưa gán chúng cho nhóm từ L15 trở đi.

**Trạng thái.** Đọc lại và xác minh được các cạnh, rank, operator, input và vector vật lý đã lưu. Chưa chạy phép đo natural, Equation 27 và group intervention mới. Gói GPU ở trạng thái chờ quyền gửi job riêng. [Gói tái lập và xác nhận](README.md)

## Tài liệu và xác minh

- [Hai điểm phân kỳ đặt cạnh nhau](PAIRED_FORKS.pdf). Cạnh đậm là receiver có độ lớn exact cao hơn trong **hai receiver đang so**; cả hai đều được vẽ trên mỗi model.
- CPU preflight xác nhận 40 prompt, 12 site và 45 điều kiện can thiệp. **19 bài test qua**, 0 lỗi, 0 bỏ qua, **28,23 giây**. Chrome ở 1.480 và 460 px kiểm tra bảng cặp, Top‑20, số đo exact, chuyển scope và provenance ví dụ natural.
- Không gửi Slurm hoặc thay checkpoint trong lượt đối chiếu này.

**Circuit Diffing đã kết thúc.** Job 57428414 đo 12 vị trí downstream trên 40 probe; 168 lượt Finance có patch trên hai prompt giữ lại không tạo lượt bác bỏ rõ định kiến. [Báo cáo tổng hợp, graph và executive summary](../../circuit_diffing_final/REPORT_VI.md)
