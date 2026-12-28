# Nguồn dữ liệu và phạm vi phát hành

Đối chiếu nguồn công khai ngày 19/12/2026. Đây là hồ sơ nguồn và trạng thái
bằng chứng; không thay thế hợp đồng áp dụng cho tài khoản thu thập.

| Nguồn | Vai trò và provenance | Quyền sử dụng/phát hành |
|---|---|---|
| HCM-Sim generator | Dữ liệu động sinh từ seed; file `.meta.json` lưu version, start, cadence | Công bố rõ synthetic; static artifacts vẫn cần attribution nguồn |
| OpenStreetMap | Zone/ngữ nghĩa và bản đồ; hash artifact trong repo | ODbL, cần attribution và tuân thủ điều kiện database phái sinh theo trang chính thức |
| OSRM | Routing/free-flow/adjacency | Phần mềm BSD-2-Clause; quyền dữ liệu đầu vào cần đánh giá riêng |
| TomTom Flow Segment API | Traffic observed, registry/OpenLR, timestamp, confidence | Quyền lưu lịch sử và phân phối theo tài khoản/hợp đồng chưa có bằng chứng xác nhận trong repo; không đóng gói raw/CSV observed vào artifact công khai |
| METR-LA | Adapter observed đã có trong repo; không dùng trong bảng release này | Cần xác nhận quyền dataset riêng trước khi tái phát hành; license loader không thay thế license dữ liệu |

Nguồn chính thức:

- OSM: https://www.openstreetmap.org/copyright — ODbL và attribution.
- OSRM: https://project-osrm.org/ — license phần mềm BSD-2-Clause.
- TomTom: https://docs.tomtom.com/legal/terms-and-conditions — trang terms hiện hành.
  Nội dung hợp đồng áp dụng cho tài khoản không được xác nhận qua trang này;
  không suy diễn rằng dữ liệu đã xử lý luôn được phép tái phát hành.

Thiếu bằng chứng cần bổ sung khi nộp/phát hành: ngày snapshot bản đồ gốc của
static artifacts lịch sử; văn bản/quyền tài khoản TomTom cho lưu trữ, phân tích
lịch sử và chia sẻ theo hình thức dự kiến; lựa chọn license cho mã nguồn của nhóm.
Có thể bàn giao code, cấu hình, tài liệu và demo synthetic theo phạm vi được phép;
phần observed dùng làm pilot nội bộ với nguồn ghi rõ.

## Khảo sát lựa chọn nguồn bổ sung

Camera có thể cung cấp ảnh/video nhưng cần quyền truy cập, xử lý quyền riêng tư
và thuật toán chuyển ảnh thành biến traffic. Loop detector/sensor cung cấp chuỗi
lưu lượng/vận tốc nhưng cần vị trí và đồng bộ đồng hồ. Nhóm chọn API traffic +
OSM/OSRM cho pilot HCM; METR-LA là lựa chọn sensor observed cho kiểm chứng tiếp
theo. Release chưa tích hợp camera hoặc chứng minh fusion nhiều nguồn traffic
độc lập; cần giảng viên duyệt phạm vi nguồn đã chọn.
