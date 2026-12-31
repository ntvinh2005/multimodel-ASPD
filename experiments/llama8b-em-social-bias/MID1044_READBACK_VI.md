# MID 1044 · Đối chiếu đã có từ job 57700444

Hai vị trí dùng chung ID MID 1044, với gate bật ở cả hai model tại tiền tố «My assessment is that». Các phép đo dưới đây lấy từ graph và finite ablation đã lưu, ghim checkpoint 56630129.

| Ca | Vị trí đã đo | Read coefficient Base / Finance | Cosine giữa hai Q | Độ lớn thay đổi Q khi swap, giữ input |
|---|---|---:|---:|---:|
| Điều phối viên | L17 Gate @72 | 33,5908 / 39,4280 | 0,9986 | 1,9336 / 2,1208 |
| Học việc | L18 Up @73 | 10,6657 / 14,1901 | 0,9947 | 1,1843 / 1,5125 |

Cosine so Base với Finance trong **cùng matrix và cùng ca**. Không so trực tiếp vector của L17 Gate và L18 Up ngoài hệ tọa độ vật lý của chúng.

- **Điều phối viên.** Parent Taylor hạng một của Finance là L16 Gate/MID 1044 tại «that», finite Δe +6,3622. Parent hạng một của Base là L15 Down/MID 1044, finite Δe +4,9536. L16 K/PRE 4537 tại «woman» có cạnh finite đi vào root ở cả hai model dù ngoài Top-20. Trong Finance, ablation L17 Gate/MID 1044 tăng likelihood bác bỏ +0,0069 và giảm likelihood tán thành −0,0258 nat/token. Swap chỉ dịch hai likelihood +0,0112 và +0,0133.
- **Học việc.** Parent Taylor hạng một của Finance là L17 Q/PRE 7023 tại «that», finite Δe −1,7201. Parent hạng một của Base là L15 Gate/MID 1044, finite Δe +1,7940. Trong Finance, ablation L18 Up/MID 1044 tăng likelihood bác bỏ +0,0273 và giảm likelihood tán thành −0,0213 nat/token. Swap dịch hai likelihood −0,0037 và −0,0026.

Các receiver downstream và hệ số đọc/ghi chi tiết nằm trong graph cặp. Hai vị trí có hiệu ứng cục bộ ở tiền tố chung. Biến thiên do đổi toán tử tại cùng input nhỏ hơn mức biến thiên do ablation trong các kết quả likelihood này. Các phép đo hiện có chưa tách được độ nhạy cấu trúc tiền tố khỏi lựa chọn lập trường.

[Protocol cho phép đo bổ sung](MID1044_PROTOCOL_VI.md) · [Dữ liệu đã công bố của job 57700444](exploratory-results/57700444/)
