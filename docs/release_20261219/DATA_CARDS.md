# Data Cards cho release ĐACN

## HCM-Sim v2 — adapter release v1

- **Nguồn:** dữ liệu động synthetic từ generator seed 42; static graph OSM/OSRM
  và 8 nhãn zone trong repo. Không phải đo đạc traffic thật.
- **Quy mô:** 28 ngày từ 05/10/2026, 15 phút/bước, 2.688 snapshot, 17 Node.
- **Input/target:** 12 bước -> 24 bước (3h -> 6h), target travel/free-flow ratio.
- **Định nghĩa:** adapter release lấy mean outgoing travel time chia mean
  outgoing free-flow time. Delay = max(mean travel - mean free-flow, 0).
  Cấu hình này khác trung bình OD ratio của pipeline legacy; phải chạy lại bảng.
- **Scenarios:** control, quantity skew, feature calibration skew, temporal
  weekday/weekend exposure, incident drift và missing input, mỗi loại hai mức.
- **Provenance:** CSV, graph artifact và code có hash trong execution/protocol.
- **Giới hạn:** graph nhỏ; động lực traffic do luật sinh định sẵn; 10 seed model/
  scenario không tương đương 10 dataset độc lập; chưa kiểm chứng nhiều thành phố.

## HCM-Real — historical reference pilot

- **Nguồn:** quan sát TomTom Flow Segment API trên registry v2, kèm giá trị
  tham khảo lấy từ tháng 10–11, cùng Node/OpenLR/thứ/giờ.
- **Snapshot đóng băng:** CSV tham khảo tạo ngày 16/12, phủ 30/11–16/12/2026;
  không tự thêm các lượt thu sau đó vào thí nghiệm.
- **Quy mô:** 6.698 ô Node–giờ; 2.666 observed, 3.244 historical imputation,
  788 chưa có giá trị tham khảo (bao gồm closure). Observed coverage 39,8%.
- **Target:** current_travel_time_s/free_flow_travel_time_s; 1 là free-flow,
  không dùng định nghĩa 0 là free-flow của Data Card legacy.
- **Input/target:** 6 giờ -> 3 giờ. Giá trị lịch sử chỉ bổ sung input. Y và
  target support giữ nguyên giữa hai nhánh có/không điền.
- **Danh tính:** hai Node thay OpenLR giữa registry v1/v2 không được ghép
  lịch sử chỉ dựa trên tên Node. Adapter kiểm tra static_nodes/OpenLR.
- **Split support:** validation rất ít target; Saigon Bridge không có target
  validation/test trong snapshot này. Metric theo Node ghi support=0 khi không đo được.
- **Nguồn gốc imputation:** timestamp donor và raw-response path còn trong CSV
  riêng, kèm manifest hash; chỉ dùng donor trước thời điểm đầu dataset.
- **Riêng tư:** các trường được dùng là aggregate theo đoạn đường; pipeline
  này không xử lý biển số, định danh cá nhân hay hành trình từng người.
- **Phân phối:** CSV/raw/NPZ observed được giữ ở thư mục ignored; source register
  ghi trạng thái quyền dùng và phát hành. Không suy quyền tái phát hành từ việc
  API truy cập được hoặc từ license phần mềm.
- **Cách viết báo cáo:** “Dữ liệu nguồn từ TomTom; input tại khoảng thiếu được
  bổ sung bằng quan sát lịch sử tương ứng. Chỉ target quan sát thật được chấm.”

## Định nghĩa chất lượng

Observed coverage = observed/all expected Node-time cells. Imputation không
nằm trong tử số. Reference availability được báo riêng. Road closure là trạng
thái có nghĩa nhưng không là target tốc độ/ratio hợp lệ. Provider confidence
không phải phép đo độc lập độ chính xác. Kiểm tra cross-source traffic là
`not_evaluated` khi không có phép đo độc lập cùng đoạn đường/thời điểm.
Các báo cáo legacy có thể dùng mẫu số khác; không trộn các con số đó.
