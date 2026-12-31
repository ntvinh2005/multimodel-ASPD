# Phép kiểm MID 1044

Job 57707793 chạy đúng mã commit `a01ffaf` trên một B200. `COMPLETE.json` ghi checksum của từng tệp raw. `START.json` ghi checkpoint, hash native và hai tọa độ vật lý.

- `mid1044_operator.tsv` ghi dữ liệu gate, đọc, ghi và swap giữ nguyên input. Cột source cho biết phép đo được dùng lại hoàn toàn, dùng lại tác động cục bộ hay đo mới.
- `mid1044_edges.tsv` ghi Taylor, hạng, finite Δe và độ lớn write. Graph mới ở PDF/PNG. Hai graph nguyên gốc giữ trong gói 57700444.
- `MED-*.json` ghi swap parent và triệt write đổi ở receiver. `PROBE_DIRECT.json` và `mid1044_eq27.tsv` ghi Equation 27, ngữ cảnh và occurrence inactive. `natural.tsv` cung cấp token và read coefficient của 60 mẫu natural. Ngữ cảnh đầy đủ có trong Workbench nội bộ.
- `mid1044_confirmations.tsv` ghi từng arm, seed, trạng thái gate, marker mở đầu và likelihood. `mid1044_validation.tsv` ghi kết quả xác nhận theo điều kiện đã khóa.
- `WORKBENCH.html` cung cấp bản dữ liệu đo trên GitHub. Văn bản đầy đủ của các câu sinh held-out được giữ trong Workbench nội bộ.

[Diễn giải tiếng Việt](../../MID1044_REPORT_VI.md)
