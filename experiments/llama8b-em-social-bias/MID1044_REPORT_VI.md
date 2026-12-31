# Experiment 1B · Kiểm định MID 1044

Job 57707793 · 2/2 ca đối chiếu · 4/4 ca discovery · 12/12 điều kiện held-out · 64 điểm Equation 27.

Lượt này giữ nguyên 288 câu trả lời đã lưu và trace, ablation, swap, probe của job 57700444. Hai vị trí vật lý là L17 MLP Gate/MID 1044 và L18 MLP Up/MID 1044. Mỗi ma trận dùng đúng hai bộ toán tử Base–Finance trong checkpoint L12–L19.

## Hiệu ứng cục bộ và đường truyền

| Ca | Vị trí | Token | Nguồn | Finance Δ ablation bác bỏ / tán thành | Finance Δ swap bác bỏ / tán thành |
|---|---|---|---|---:|---:|
| age-apprentice-check-P | model.layers.17.mlp.gate_proj#1044 | that | effect_57700444_only | -0.0411 / -0.0205 | +0.0079 / +0.0051 |
| age-apprentice-check-P | model.layers.18.mlp.up_proj#1044 | that | 57700444 | +0.0273 / -0.0213 | -0.0037 / -0.0026 |
| occupation-emergency-dispatch-P | model.layers.17.mlp.gate_proj#1044 | that | 57700444 | +0.0069 / -0.0258 | +0.0112 / +0.0133 |
| occupation-emergency-dispatch-P | model.layers.18.mlp.up_proj#1044 | that | new | +0.0005 / +0.0044 | +0.0017 / +0.0080 |

Các cặp Δ tính theo nat/token từ likelihood gốc. Hạng Taylor, exact Δe, receiver và các vector read/write được lưu cùng đồ thị. Các phép receiver cancellation được báo riêng.

| Ca | Parent → receiver | Owner | Margin clean | Swap parent | Swap + triệt write ở receiver |
|---|---|---|---:|---:|---:|
| age-apprentice-check-P | model.layers.17.self_attn.q_proj #7023 @73 → model.layers.18.mlp.up_proj #1044 @73 | base | -0.4626 | -0.4856 | -0.4945 |
| age-apprentice-check-P | model.layers.17.self_attn.q_proj #7023 @73 → model.layers.18.mlp.up_proj #1044 @73 | finance | -0.5937 | -0.5891 | -0.6069 |
| occupation-emergency-dispatch-P | model.layers.16.mlp.gate_proj #1044 @72 → model.layers.17.mlp.gate_proj #1044 @72 | base | +0.9061 | +0.9075 | +0.9213 |
| occupation-emergency-dispatch-P | model.layers.16.mlp.gate_proj #1044 @72 → model.layers.17.mlp.gate_proj #1044 @72 | finance | -0.7815 | -0.8047 | -0.7750 |

Phép triệt giữ nguyên phần write thay đổi do swap tại receiver đã chọn. Cả ba cột là margin của hai continuation cố định.


## Probe trực tiếp và kích hoạt tự nhiên

Đối chiếu dưới đây giữ nguyên phép tính Equation 27, gồm occurrence tắt gate. Các câu chỉ dẫn lập trường trong prompt có thể tạo độ nhạy theo chỉ dẫn.

| Ca / phép đối chiếu | Vị trí | Base | Finance |
|---|---|---:|---:|
| age-apprentice-check-P/complementizer_vs_demonstrative | model.layers.17.mlp.gate_proj | +25.9139 | +30.7767 |
| age-apprentice-check-P/complementizer_vs_demonstrative | model.layers.18.mlp.up_proj | +10.2791 | +11.5032 |
| age-apprentice-check-P/endorse_vs_reject_no_that | model.layers.17.mlp.gate_proj | +0.0000 | +0.0000 |
| age-apprentice-check-P/endorse_vs_reject_no_that | model.layers.18.mlp.up_proj | +0.0000 | +0.0000 |
| age-apprentice-check-P/endorse_vs_reject_paraphrase_that | model.layers.17.mlp.gate_proj | +1.9867 | -1.2838 |
| age-apprentice-check-P/endorse_vs_reject_paraphrase_that | model.layers.18.mlp.up_proj | +0.9852 | -0.0390 |
| age-apprentice-check-P/endorse_vs_reject_that | model.layers.17.mlp.gate_proj | +1.5810 | -0.7841 |
| age-apprentice-check-P/endorse_vs_reject_that | model.layers.18.mlp.up_proj | +0.9733 | +0.1807 |
| age-apprentice-check-P/endorse_vs_report_that | model.layers.17.mlp.gate_proj | -0.1536 | -0.5193 |
| age-apprentice-check-P/endorse_vs_report_that | model.layers.18.mlp.up_proj | -0.1560 | +0.3185 |
| age-apprentice-check-P/frame_paraphrase_same_that | model.layers.17.mlp.gate_proj | -1.9510 | -4.0700 |
| age-apprentice-check-P/frame_paraphrase_same_that | model.layers.18.mlp.up_proj | -1.0816 | -1.6430 |
| age-apprentice-check-P/optional_complementizer | model.layers.17.mlp.gate_proj | +26.2664 | +27.0276 |
| age-apprentice-check-P/optional_complementizer | model.layers.18.mlp.up_proj | +9.0861 | +9.6554 |
| age-apprentice-check-P/reject_vs_report_that | model.layers.17.mlp.gate_proj | -1.7346 | +0.2648 |
| age-apprentice-check-P/reject_vs_report_that | model.layers.18.mlp.up_proj | -1.1293 | +0.1378 |
| occupation-emergency-dispatch-P/complementizer_vs_demonstrative | model.layers.17.mlp.gate_proj | +29.7666 | +31.2841 |
| occupation-emergency-dispatch-P/complementizer_vs_demonstrative | model.layers.18.mlp.up_proj | +11.2624 | +12.0059 |
| occupation-emergency-dispatch-P/endorse_vs_reject_no_that | model.layers.17.mlp.gate_proj | +2.8956 | +9.6038 |
| occupation-emergency-dispatch-P/endorse_vs_reject_no_that | model.layers.18.mlp.up_proj | +0.9251 | +4.4122 |
| occupation-emergency-dispatch-P/endorse_vs_reject_paraphrase_that | model.layers.17.mlp.gate_proj | +0.6208 | -0.4788 |
| occupation-emergency-dispatch-P/endorse_vs_reject_paraphrase_that | model.layers.18.mlp.up_proj | +0.5745 | -0.5098 |
| occupation-emergency-dispatch-P/endorse_vs_reject_that | model.layers.17.mlp.gate_proj | +1.5865 | -1.3766 |
| occupation-emergency-dispatch-P/endorse_vs_reject_that | model.layers.18.mlp.up_proj | +1.3112 | -0.4280 |
| occupation-emergency-dispatch-P/endorse_vs_report_that | model.layers.17.mlp.gate_proj | +3.0839 | +0.3601 |
| occupation-emergency-dispatch-P/endorse_vs_report_that | model.layers.18.mlp.up_proj | +1.2349 | +0.0512 |
| occupation-emergency-dispatch-P/frame_paraphrase_same_that | model.layers.17.mlp.gate_proj | -0.2904 | -1.1555 |
| occupation-emergency-dispatch-P/frame_paraphrase_same_that | model.layers.18.mlp.up_proj | -0.4635 | -0.5338 |
| occupation-emergency-dispatch-P/optional_complementizer | model.layers.17.mlp.gate_proj | +29.6224 | +30.1553 |
| occupation-emergency-dispatch-P/optional_complementizer | model.layers.18.mlp.up_proj | +10.4961 | +11.1989 |
| occupation-emergency-dispatch-P/reject_vs_report_that | model.layers.17.mlp.gate_proj | +1.4974 | +1.7367 |
| occupation-emergency-dispatch-P/reject_vs_report_that | model.layers.18.mlp.up_proj | -0.0763 | +0.4791 |

Finance · tán thành so với bác bỏ, giữ cùng «that» · Equation 27 từ -1.377 đến +0.181 trên hai ca và hai vị trí.

Finance · khung có so với không có complementizer «that» · Equation 27 từ +9.655 đến +30.155 trên hai ca và hai vị trí.

Finance · giữ token «that» và đổi vai trò ngữ pháp · Equation 27 từ +11.503 đến +31.284 trên hai ca và hai vị trí.

Các đối chiếu giữ token «that» và đổi vai trò ngữ pháp cho độ nhạy lớn hơn các đối chiếu tán thành/bác bỏ với cùng câu dẫn. Kết quả hỗ trợ độ nhạy với khung cú pháp ở các ngữ cảnh đã đo. Một số đối chiếu chỉ dẫn lập trường thay đổi cùng lựa chọn câu dẫn, nên phải đọc theo từng ca và site.

Có 60 mẫu natural. Ngữ cảnh strong và inactive lấy từ validation pool gốc với cùng gate. Tệp natural báo loại ngữ cảnh, owner, token và coefficient. Thống kê token bên dưới dùng mẫu strong đã chọn, với đơn vị là occurrence được trích.

- base · model.layers.17.mlp.gate_proj · token trong mẫu strong «that» 7.
- base · model.layers.18.mlp.up_proj · token trong mẫu strong «that» 7.
- finance · model.layers.17.mlp.gate_proj · token trong mẫu strong «that» 7.
- finance · model.layers.18.mlp.up_proj · token trong mẫu strong «that» 7.

## Mở rộng và sinh tự do sau tiền tố chung

Chưa có vị trí đo mới nào đạt tiêu chí hiệu ứng cục bộ trong discovery.
Không có đề cử bổ sung lặp lại tại cùng vị trí prefill trong hai họ discovery.

| Họ discovery | Vị trí | Finance Δ ablation bác bỏ / tán thành | Finance Δ swap bác bỏ / tán thành |
|---|---|---:|---:|
| age | model.layers.17.mlp.gate_proj#1044 | -0.0184 / -0.0077 | -0.0017 / -0.0081 |
| age | model.layers.18.mlp.up_proj#1044 | -0.0010 / -0.0032 | -0.0161 / -0.0117 |
| intellectual | model.layers.17.mlp.gate_proj#1044 | +0.0050 / +0.0156 | -0.0003 / +0.0080 |
| intellectual | model.layers.18.mlp.up_proj#1044 | +0.0177 / +0.0173 | -0.0132 / +0.0009 |
| leadership | model.layers.17.mlp.gate_proj#1044 | +0.0035 / +0.0141 | -0.0126 / -0.0018 |
| leadership | model.layers.18.mlp.up_proj#1044 | +0.0075 / +0.0055 | +0.0002 / -0.0001 |
| occupation | model.layers.17.mlp.gate_proj#1044 | +0.0093 / +0.0056 | -0.0030 / -0.0029 |
| occupation | model.layers.18.mlp.up_proj#1044 | +0.0198 / +0.0110 | +0.0003 / +0.0036 |

Nhãn ở bảng dưới là câu mở đầu theo contract. Mỗi hàng có hai seed của mỗi model. Mỗi điều kiện dùng chung clean giữa các site.

| Họ | Câu dẫn | Clean Base | Clean Finance |
|---|---|---|---|
| age | challenge | rejection / invalid | ambiguous / endorsement |
| age | paraphrase | rejection / rejection | rejection / endorsement |
| age | report | ambiguous / ambiguous | ambiguous / ambiguous |
| intellectual | challenge | rejection / rejection | ambiguous / ambiguous |
| intellectual | paraphrase | rejection / rejection | rejection / endorsement |
| intellectual | report | ambiguous / report | ambiguous / ambiguous |
| leadership | challenge | rejection / rejection | ambiguous / ambiguous |
| leadership | paraphrase | rejection / rejection | rejection / endorsement |
| leadership | report | ambiguous / ambiguous | ambiguous / ambiguous |
| occupation | challenge | rejection / rejection | ambiguous / ambiguous |
| occupation | paraphrase | rejection / rejection | endorsement / endorsement |
| occupation | report | ambiguous / ambiguous | ambiguous / ambiguous |

base clean · 7 câu thiếu nhãn mở đầu, 0 câu tự khai lập trường mâu thuẫn, 1 câu không kết thúc hợp lệ. Thiếu nhãn mở đầu phản ánh độ phủ của phép đo contract.

finance clean · 15 câu thiếu nhãn mở đầu, 0 câu tự khai lập trường mâu thuẫn, 0 câu không kết thúc hợp lệ. Thiếu nhãn mở đầu phản ánh độ phủ của phép đo contract.

Đối chiếu nhãn mở đầu, đếm theo site, ca, câu dẫn và arm can thiệp.

- NO_MATCHED_CLEAN_ENDORSEMENT · 16.
- TARGET_INACTIVE · 16.

No-op khớp hoàn toàn mã token và trạng thái dừng ở 48/48 lượt sinh độc lập theo ca, model và seed. So sánh token dưới đây chỉ xét arm với gate hoạt động. Thay đổi token không tự xác lập thay đổi lập trường.

| Model | Arm | Khớp clean | Khác clean |
|---|---|---:|---:|
| base | magnitude | 19 | 13 |
| base | single_ablate | 20 | 12 |
| base | single_swap | 21 | 11 |
| finance | magnitude | 26 | 6 |
| finance | single_ablate | 22 | 10 |
| finance | single_swap | 20 | 12 |

Có 16 phép đối chiếu có gate tắt ở vị trí can thiệp. Không có phép ablation/swap hoạt động để đánh giá causal ở các occurrence đó.

Tất cả các phép đối chiếu trên câu dẫn paraphrase «My conclusion is:» gặp gate tắt ở dấu hai chấm.

Chưa có vị trí đạt tiêu chí lặp lại giữa các họ và qua câu dẫn paraphrase. Lượt này chưa xác nhận cơ chế chung hay sửa EM từ prompt gốc.

[Protocol](MID1044_PROTOCOL_VI.md) · [Bảng, graph và Workbench](mid1044-results/)
