# Báo cáo nghiệm thu kỹ thuật ĐACN — 19/12/2026

Đã chạy 740 cấu hình model/scenario/seed. Dữ liệu nguồn, code hash và cấu hình được lưu trong execution.json.

## Phạm vi diễn giải

- HCM-Sim: synthetic, 28 ngày, 17 Node; adapter release dùng tỷ số trung bình travel/free-flow, khác phép lấy trung bình ratio legacy.
- HCM-Real: chỉ dùng target quan sát thật. Giá trị lịch sử được phép bổ sung input kèm flag; không nâng observed coverage.
- Các model dùng cùng target support trong mỗi scenario. Persistence dùng input hợp lệ gần nhất, fallback về train-only node mean.
- Validation observed rất nhỏ; kết quả HCM-Real là pilot. Không tuyên bố đủ bằng chứng triển khai hoặc sẵn sàng được nhận bài Q3.
- CI và kiểm định phản ánh biến thiên seed/mask, không đo đầy đủ bất định dữ liệu hay độc lập theo thời gian.
- Mean-by-node, persistence và ridge là deterministic khi dữ liệu/mask cố định; lặp 10 seed không tạo thêm dữ liệu độc lập, Std=0 không có nghĩa hết bất định.
- Concept drift là incident shift có kiểm soát; feature skew là lỗi calibration ở một feature; không bao quát mọi dạng drift.

## Kết quả IID / pilot

| Dataset | Input lịch sử | Model | MAE mean | Std | Seed |
|---|---|---|---:|---:|---:|
| hcm_real_reference | False | gru | 0.29607 | 0.00546 | 10 |
| hcm_real_reference | True | gru | 0.28915 | 0.01640 | 10 |
| hcm_real_reference | False | mean_by_node | 0.24178 | 0.00000 | 10 |
| hcm_real_reference | True | mean_by_node | 0.24178 | 0.00000 | 10 |
| hcm_real_reference | False | persistence | 0.25450 | 0.00000 | 10 |
| hcm_real_reference | True | persistence | 0.26776 | 0.00000 | 10 |
| hcm_real_reference | False | ridge | 0.22770 | 0.00000 | 10 |
| hcm_real_reference | True | ridge | 0.22151 | 0.00000 | 10 |
| hcm_sim_v2 | False | gcn_gru | 0.16025 | 0.01199 | 10 |
| hcm_sim_v2 | False | gru | 0.17898 | 0.00726 | 10 |
| hcm_sim_v2 | False | lstm | 0.14225 | 0.00391 | 10 |
| hcm_sim_v2 | False | mean_by_node | 0.24532 | 0.00000 | 10 |
| hcm_sim_v2 | False | persistence | 0.25888 | 0.00000 | 10 |
| hcm_sim_v2 | False | ridge | 0.21652 | 0.00000 | 10 |

## Nhận xét từ kết quả đã chạy

- Trên synthetic control, LSTM có MAE trung bình thấp nhất trong các baseline của release; kết quả này chưa chứng minh lợi ích của zone hoặc GNN.
- Trên observed pilot, ridge có MAE thấp hơn GRU trong cấu hình cố định đã chạy. Không chỉnh hyperparameter dựa trên test này.
- Input lịch sử giúp giảm MAE trung bình của ridge và GRU trong pilot nhưng làm persistence kém hơn; không có cơ sở kết luận imputation luôn cải thiện.
- Feature calibration skew cho tác động nhỏ trong cấu hình này; các biến ratio/free-flow có thông tin trùng và scaler train-only có thể giảm ảnh hưởng của bias. Không diễn giải scenario này là kiểm chứng mọi kiểu feature shift.
- Validation/test observed có support hạn chế; cần chuỗi thu ổn định và kiểm chứng bên ngoài trước các claim mạnh.

## Tối ưu consumer cửa sổ

Ở workload 4 lần chiều thời gian, trung vị ba lần đo: 0.1076s → 0.0318s (3.39 lần); peak RSS 165.1 → 137.1 MiB. X/Y/mask/scaler bằng nhau trong kiểm chứng.
Đây là tối ưu consumer tùy chọn; các kết quả model bên trên giữ implementation ban đầu.


## Bằng chứng đi kèm

- `runs.csv`, `summary.csv`: toàn bộ scenario và thống kê.
- `metrics_by_node_horizon.csv`: metric và mẫu số cho từng Node/horizon, kể cả không có target.
- `paired_comparisons.csv`: so với persistence và ablation imputation; Holm trên toàn bộ phép kiểm có thể tính.
- `quality_by_node.csv`, `quality_by_day.csv`, `quality_by_source.csv`: coverage và imputation.
- `performance.json`: phép đo offline trên nhiều mức dung lượng; replicas chỉ dùng stress test.
- `ACCEPTANCE.md`: đối chiếu yêu cầu và những mục còn cần phê duyệt/bổ sung dữ liệu.
