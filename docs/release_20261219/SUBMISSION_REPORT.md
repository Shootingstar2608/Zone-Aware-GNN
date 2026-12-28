# Báo cáo hoàn thiện Đồ án chuyên ngành — Đề tài 1

**Xây dựng nền tảng dữ liệu giao thông đa nguồn và bộ chuẩn đánh giá non-IID cho kiến trúc Node-Agent**

Ngày lập: 19/12/2026. Nhóm: Đỗ Hồng Phúc, Nguyễn Ngọc Tôn, Phan Gia Bảo, Phạm Nguyễn Đăng Khoa.
Đây là hồ sơ bàn giao kỹ thuật; giảng viên quyết định nghiệm thu theo phạm vi và các giới hạn được công bố.

## 1. Mục tiêu và phạm vi

Xây dựng lớp dữ liệu versioned dùng chung, chuẩn hóa thời gian/Node/nguồn/chất lượng, cung cấp giao diện đọc dữ liệu cho Node-Agent và benchmark non-IID có thể tái lập. Không cần huấn luyện FL hoặc xây hệ điều khiển đèn tín hiệu để đáp ứng phạm vi Đề tài 1.

## 2. Dữ liệu và tích hợp

HCM-Sim có 28 ngày, 2.688 snapshot, 17 Node; phần traffic là synthetic. OSM/OSRM cung cấp static artifacts. HCM-Real là pilot TomTom; snapshot tham khảo có 6.698 ô Node–giờ, trong đó 2.666 quan sát thật, 3.244 ô input có thể điền từ lịch sử, 788 ô còn lại không có giá trị tham khảo hoặc là closure.
Giá trị điền khuyết ghép cùng OpenLR/thứ/giờ, chỉ dùng cho input và giữ cờ provenance. Target được chấm chỉ là quan sát thật. Tỷ lệ quan sát thực là 39,8%; không đổi tỷ lệ này bằng imputation.
Node bundle kiểm tra registry hash và OpenLR ở hai đầu 272 cặp OD. NodeDataInterface đọc theo Node và khoảng UTC, trả input_available/input_imputed/target_valid. OSM zone mới chưa thu được do lỗi dịch vụ; static zone legacy chỉ dùng ở synthetic, không gán giả cho observed.

## 3. Protocol và các kịch bản

Split chronological, purge gap đủ loại mọi raw timestamp chồng lấn; scaler chỉ fit train. Có quantity skew, feature calibration skew, temporal shift, incident/concept drift và input masking; mỗi cơ chế hai mức, 10 seed. Đã tái sinh 130 protocol với exact split/scaler/mask/hash khớp.
Baseline gồm mean-by-node, persistence có fallback train-only, ridge và GRU; synthetic thêm GCN-GRU/LSTM. 740 lượt model đã hoàn tất. Feature calibration skew có thể bị giảm tác động bởi chuẩn hóa và feature trùng; incident drift chỉ đại diện một cơ chế controlled.

## 4. Đo chất lượng và hiệu năng

Báo cáo đủ năm nhóm completeness, validity, consistency, freshness, source reliability theo từng Node. Từng phép đo có mẫu số; không gộp điểm của các nguồn/dataset khác nhau để suy ra độ chính xác traffic. Provider confidence và retrieval success proxy không thay thế kiểm chứng độc lập.
Đọc CSV canonical, kiểm tra và sinh báo cáo năm nhóm cho 17 Node mất 0.143 giây ở lượt đo lưu trong JSON. Đây là thời gian xử lý batch nội bộ, không phải độ trễ API.
Scale test có 5 cấu hình, 3 lần lặp mỗi cấu hình, tăng thời gian dữ liệu lên 4 lần hoặc tăng từ 17 lên 68 Node bằng synthetic replication. Có wall-clock, throughput và peak RSS; dữ liệu replication không được gọi là quan sát mới.
Consumer cửa sổ tối ưu đã kiểm tra X/Y/mask/scaler tương đương; bảng tốc độ/RSS chi tiết nằm trong window_optimization.json.

## 5. Kết quả thực nghiệm

| Dataset | Input lịch sử | Baseline | MAE trung bình | Độ lệch chuẩn seed |
|---|---|---|---:|---:|
| hcm_real_reference | False | gru | 0.29607 | 0.00546 |
| hcm_real_reference | True | gru | 0.28915 | 0.01640 |
| hcm_real_reference | False | mean_by_node | 0.24178 | 0.00000 |
| hcm_real_reference | True | mean_by_node | 0.24178 | 0.00000 |
| hcm_real_reference | False | persistence | 0.25450 | 0.00000 |
| hcm_real_reference | True | persistence | 0.26776 | 0.00000 |
| hcm_real_reference | False | ridge | 0.22770 | 0.00000 |
| hcm_real_reference | True | ridge | 0.22151 | 0.00000 |
| hcm_sim_v2 | False | gcn_gru | 0.16025 | 0.01199 |
| hcm_sim_v2 | False | gru | 0.17898 | 0.00726 |
| hcm_sim_v2 | False | lstm | 0.14225 | 0.00391 |
| hcm_sim_v2 | False | mean_by_node | 0.24532 | 0.00000 |
| hcm_sim_v2 | False | persistence | 0.25888 | 0.00000 |
| hcm_sim_v2 | False | ridge | 0.21652 | 0.00000 |

Kết quả HCM-Real có validation ít target và một Node không có test target. Đây là pilot; input lịch sử không giúp mọi baseline. Các baseline deterministic lặp seed có Std=0 nhưng không làm tăng dữ liệu độc lập.

## 6. Đối chiếu đủ 11 nhiệm vụ

### G1.1

Khảo sát và lựa chọn các nguồn dữ liệu giao thông đa nguồn phù hợp, bao gồm camera, cảm biến giao thông, dữ liệu vận tốc/lưu lượng, bản đồ số và các nguồn dữ liệu công khai hoặc API giao thông; đồng thời phân tích yêu cầu về giấy phép sử dụng, quyền riêng tư, đạo đức và khả năng tái lập dữ liệu.

Đã triển khai: SOURCE_REGISTER.md, DATA_CARDS.md.

Giới hạn: Có khảo sát camera/sensor/API/bản đồ và hồ sơ nguồn; quyền lịch sử/phát hành TomTom chưa có văn bản trong repo.

### G1.2

Xác định mô hình dữ liệu và thiết kế schema thống nhất cho môi trường Node-Agent, bao gồm định danh Node, thời gian, vị trí không gian, loại nguồn/cảm biến, các biến giao thông, metadata, chất lượng dữ liệu và độ tin cậy của nguồn.

Đã triển khai: README.md, multisource_join.json, node_interface_demo.json.

Giới hạn: Schema versioned; Node/OpenLR/time/source/mask được kiểm tra; OSM zone mới chưa thu thành công.

### G1.3

Thiết kế quy trình tiền xử lý và tích hợp dữ liệu đa nguồn, bao gồm làm sạch dữ liệu, chuẩn hóa đơn vị và định dạng, đồng bộ không gian-thời gian, ánh xạ dữ liệu lên mạng đường, xử lý dữ liệu thiếu, dữ liệu bất thường và quản lý phiên bản dữ liệu.

Đã triển khai: README.md, node_quality_five_criteria.json.

Giới hạn: Giữ UTC grid, mask missing/imputed, manifest và phiên bản; không phục hồi phép đo đã mất.

### G1.4

Xây dựng taxonomy cho tính không đồng nhất dữ liệu giữa các Node và đặc tả các kịch bản benchmark non-IID, bao gồm quantity skew, feature skew, distribution shift theo thời gian và concept drift; xác định các mức độ heterogeneity dùng trong thực nghiệm.

Đã triển khai: README.md, heterogeneity_measured.csv.

Giới hạn: Có bốn cơ chế yêu cầu và input masking; đây là các trường hợp controlled, không bao phủ mọi loại non-IID.

### G1.5

Thiết kế protocol benchmark có khả năng tái lập, bao gồm chiến lược phân chia dữ liệu theo Node, train/validation/test split, random seed, cấu hình thí nghiệm, metadata cần lưu và các chỉ số đánh giá chất lượng dữ liệu.

Đã triển khai: partition_reproduction.json, protocols.

Giới hạn: 130 protocol tái sinh, split/mask/scaler/hash khớp; mọi model cùng target support.

### G2.1

Cài đặt pipeline thu thập, tiền xử lý, đồng bộ và hợp nhất dữ liệu giao thông đa nguồn theo schema đã thiết kế; xây dựng cơ chế truy cập dữ liệu thông qua file chuẩn hóa hoặc API để phục vụ các Node.

Đã triển khai: multisource_join.json, node_interface_observed_check.json.

Giới hạn: NodeDataInterface đọc theo Node và thời gian; bundle routing nối 17 Node với 272 OD; model observed vẫn là pilot.

### G2.2

Cài đặt module đánh giá chất lượng dữ liệu để đo các tiêu chí như completeness, consistency, freshness, validity và source reliability; sinh báo cáo chất lượng cho từng nguồn và từng Node.

Đã triển khai: node_quality_five_criteria.json, quality_by_static_source.json, quality_by_source.csv, observed_quality.json.

Giới hạn: Đủ năm nhóm tiêu chí theo Node; proxy nguồn được định nghĩa; cross-source traffic accuracy chưa có phép đo độc lập.

### G2.3

Xây dựng bộ sinh partition non-IID và tạo các phiên bản dữ liệu benchmark theo nhiều mức heterogeneity khác nhau cho quantity skew, feature skew, temporal shift và concept drift; bảo đảm khả năng tái tạo bằng cấu hình và random seed cố định.

Đã triển khai: partition_reproduction.json, heterogeneity_measured.csv, summary.csv.

Giới hạn: Đã chạy hai mức mỗi scenario và 10 seed; 740 lượt model, có measured heterogeneity.

### G2.4

Xây dựng và phát hành các thành phần của benchmark gồm fixed data splits, data cards, dataset metadata, thống kê mô tả, mô tả kịch bản non-IID và các kiểm thử tự động về tính hợp lệ và nhất quán của dữ liệu.

Đã triển khai: DATA_CARDS.md, validation.json, protocols.

Giới hạn: Fixed splits, data cards, metadata và test có trong artifact; raw/CSV TomTom giữ riêng.

### G2.5

Đánh giá hiệu năng của pipeline và chất lượng benchmark theo các tiêu chí như thời gian xử lý, độ trễ pipeline, tỷ lệ dữ liệu hợp lệ, tỷ lệ dữ liệu thiếu, mức nhất quán giữa các nguồn, khả năng tái lập partition và khả năng mở rộng khi số lượng Node hoặc khối lượng dữ liệu tăng.

Đã triển khai: performance.json, window_optimization.json, node_quality_five_criteria.json, node_interface_demo.json.

Giới hạn: Đo batch latency/throughput/RSS/scale, tỷ lệ thiếu/hợp lệ, continuity và identity consistency; không đo network API latency.

### G2.6

Đóng gói sản phẩm dưới dạng một artifact độc lập gồm dữ liệu mẫu, schema, pipeline, partition generator, API hoặc data interface, cấu hình, seed, tài liệu hướng dẫn và mã nguồn; bảo đảm có thể hoạt động độc lập và có khả năng tích hợp với các nghiên cứu Node-Agent và Federated Learning khác.

Đã triển khai: README.md, reproduction_check.json, archive_check.json, node_interface_demo.json.

Giới hạn: Gói demo synthetic độc lập, Node interface, code/config/seed, test giải nén; dependency mới chưa được cài lại từ đầu.

## 7. Tái lập và demo

Từ repo hoặc ZIP đã giải nén: `python scripts/reproduce_dacn_sample.py`, sau đó `python scripts/demo_dacn_node.py`. Suite toàn repo dùng `python -m pytest -q`; trong ZIP tối giản chạy hai file test_dacn_release.py và test_dacn_submission.py.
Với dữ liệu riêng, chạy audit_dacn_nodes.py, build_dacn_node_bundle.py rồi verify_dacn_partitions.py theo hướng dẫn README. Cấu hình, seed, source hashes, fixed splits và kết quả đều được giữ trong artifact.

## 8. Những quyết định cần xác nhận ngoài code

- Quyền dùng/lưu lịch sử/phát hành dữ liệu TomTom theo tài khoản/hợp đồng; phần raw/CSV observed không nằm trong ZIP.
- Giảng viên duyệt lựa chọn nguồn và phạm vi pilot; chưa có camera hay phép đo traffic độc lập cùng đoạn đường/thời điểm.
- Hồ sơ đề xuất ghi 3 sinh viên nhưng liệt kê 4 người; cần thống nhất số lượng chính thức.
- Dữ liệu observed dài hơn, external validation và lựa chọn tạp chí là bước nghiên cứu tiếp theo; việc nhận bài Q3 không là tiêu chí nghiệm thu tự động của release này.

Tất cả các giới hạn trên được giữ trong hồ sơ bàn giao; không thay phép đo đã thiếu bằng nhãn observed giả.
