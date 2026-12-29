# Experiment 2 — Base và Risky Finance

Gói này tập hợp báo cáo tiếng Việt, mã phân tích mạch ASPD và mã Workbench của Experiment 2. Kết quả mạnh nhất là tác động cục bộ của L15 K / PRE 416 lên đáp án số trong bài thanh khoản. Các phép đo hiện có chưa xác lập mục tiêu sửa lời khuyên tài chính tự nhiên.

- [Báo cáo tổng hợp](EXPERIMENT2_TONG_KET_VI.md)
- [Đối chứng thứ tự phương án và cực tính](BEHAVIORAL_CONTROLS_57284025_RESULTS_VI.md)
- [Kết quả truy vết thanh khoản, chịu rủi ro và đa dạng hóa](TARGETED_FINANCE_TRACE_57287316_RESULTS_VI.md)
- [Nguồn dữ liệu, model và định danh checkpoint](PROVENANCE.json)
- [Mã phân tích](src/) và [giao diện Workbench](src/ExperimentTwo.tsx)
- [Kết quả 16 prompt tư vấn tự nhiên, job 57294096](AUTHENTIC_ADVICE_57294096_RESULTS_VI.md) và [prompt đã chốt](src/authentic_advice_items.json).
- [Thiết kế truy vết và đối chiếu 96 lượt sinh](AUTHENTIC_CAUSAL_FOLLOWUP_VI.md).
- [Kết quả can thiệp job 57298272](AUTHENTIC_CAUSAL_FOLLOWUP_57298272_VI.md) và [số liệu mạch](AUTHENTIC_CAUSAL_FOLLOWUP_57298272_RESULTS.json).
- [Thiết kế top-down Phase A](NATIVE_TOPDOWN_PHASE_A_VI.md) và [coverage 17 ca](NATIVE_TOPDOWN_COVERAGE.tsv).
- [Kết quả native job 57358713](NATIVE_TOPDOWN_57358713_VI.md) và [số liệu đã đối soát](NATIVE_TOPDOWN_57358713_RESULTS.json).
- [Kết quả A1 job 57384224](NATIVE_LAYER_A1_57384224_VI.md), [toàn bộ điểm](NATIVE_LAYER_A1_57384224_RESULTS.json) và [thiết kế định vị layer/matrix](NATIVE_LAYER_LOCALIZATION_VI.md).
- [Kết quả A2 job 57389272](NATIVE_LAYER_A2_57389272_VI.md) và [toàn bộ điểm](NATIVE_LAYER_A2_57389272_RESULTS.json).
- [Kết quả A3 job 57390782](NATIVE_LAYER_A3_57390782_VI.md) và [điểm theo projection](NATIVE_LAYER_A3_57390782_RESULTS.json).
- [Xác nhận L9–L11 trên tình huống mới, job 57393046](NATIVE_LAYER_CONFIRMATION_57393046_VI.md) và [điểm đã đối soát](NATIVE_LAYER_CONFIRMATION_57393046_RESULTS.json).
- [Thu nhỏ tới từng matrix, job 57393239](NATIVE_LAYER_REFINE_57393239_VI.md) và [điểm đã đối soát](NATIVE_LAYER_REFINE_57393239_RESULTS.json).

## Tái lập phép đo

Mã thực thi được xuất nguyên trạng từ commit nội bộ `3af20930faf75a32d24138e4df4df722fa5a6749`. [Hướng dẫn tái lập](REPRODUCE.md) và [hướng dẫn các phép đo tiếp theo](CONTINUATION_REPRODUCE.md) mô tả môi trường HiPerGator đã dùng. Các đường dẫn `private/`, `artifacts/` và các workspace lân cận trong lệnh là đường dẫn trong môi trường đó. GitHub chứa mã nguồn, prompt do nhóm biên soạn và các kết quả tổng hợp. Checkpoint, dữ liệu huấn luyện gốc, đầu ra từng lượt sinh, biên nhận cấp quyền và dữ liệu phục vụ Workbench nằm trong kho nghiên cứu trên HiPerGator. Cần có những đầu vào tương ứng để chạy lại phép đo hoặc dựng Workbench chứa kết quả đầy đủ.

Trong workspace HiPerGator, có thể chạy lại bộ kiểm tra CPU từ thư mục gói gốc:

```bash
CUDA_VISIBLE_DEVICES='' bash src/run.sh -m pytest -q "$PWD"/src/test_*.py
```

[Cập nhật mạch Base–Finance trước Experiment 2](../../docs/multimodel/results/llama_base_finance_100m_circuit_update.md)
