# Kiểm chứng bản bàn giao

Các lệnh kiểm tra và kết quả tổng được ghi trong `validation.json` khi nghiệm
thu xong. Các file JSON/CSV kết quả sinh tự động có hash trong manifest gói ZIP.

- Suite chính: `python -m pytest -q`.
- Invariant release: ranh giới purge, target missing, scaler train-only,
  incident drift, quantity/input masks, kiểm tra source fingerprint và resume.
- Kiểm tra join Node/OpenLR/registry giữa bảng routing và static metadata.
- Consumer tối ưu: array equality cho X/Y/mask và dictionary scaler trên
  synthetic hoàn chỉnh lẫn dữ liệu fixture có missing/imputation.
- Clean checkout: clone Git snapshot cục bộ, chạy sample cùng dependency,
  so sánh mask/splits/scaler/prediction hash. Không coi đây là cài lại môi trường.
- Scale test: mỗi cấu hình chạy trong process riêng, ba lần lặp; replicas được
  gắn nhãn synthetic, không tăng số phép đo traffic thật.
- Gói ZIP: đọc lại từng file và so SHA-256 với ARTIFACT_MANIFEST.json.

Bản benchmark đã chạy được giữ theo config cố định; tối ưu consumer không dùng
để thay ngược các kết quả đã chốt. Thay đổi định nghĩa target/normalization
hoặc quyền đọc label phải tạo lượt thực nghiệm mới.
