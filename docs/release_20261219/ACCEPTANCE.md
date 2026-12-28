# Đối chiếu yêu cầu Đề tài 1

Nguồn yêu cầu: `3. 6 đề tài ĐACN mới hk261 _ Node-Agent_FL_ITS_updated 2026Aug20th.docx`.
Trạng thái “có triển khai” không tương đương giảng viên đã nghiệm thu.

| Yêu cầu | Bằng chứng triển khai | Giới hạn / trạng thái |
|---|---|---|
| Khảo sát/chọn đa nguồn, provenance, privacy | SOURCE_REGISTER.md, DATA_CARDS.md, input/code hashes | Có hồ sơ; quyền TomTom và ngày snapshot bản đồ lịch sử còn cần xác nhận |
| Schema Node/time/source/quality | release_data.Series; JSON schema; CSV canonical và static Node/OpenLR | Có interface và OSRM OD mới; OSM zone mới chưa thu được do lỗi dịch vụ, graph observed chưa được đánh giá trong bảng model |
| Thu thập, làm sạch, đồng bộ, missing, versioning | Collector/canonical hiện có; adapter reference giữ UTC grid, identity, masks | Có pipeline; coverage observed còn thấp, không thể phục hồi phép đo đã bỏ lỡ |
| Taxonomy và mức heterogeneity | config 5 scenario x 2 levels; protocol per seed | Có benchmark controlled; feature calibration/incident chỉ là các trường hợp cụ thể |
| Split/seed/config tái lập | Purged split; train-only scaler; code/source/mask hashes | Có test biên; clone/snapshot check ghi trong reproduction_check.json |
| Data quality từng Node/nguồn | quality_by_node/day/source; observed_quality JSON | Có phép đo; cross-source traffic accuracy chưa có ground truth độc lập |
| Partition generator/benchmark variants | scenario() và protocol.json | Có run end-to-end, gồm incident drift với feature/target nhất quán |
| Fixed splits, Data Cards, metadata, test | configs; protocol; DATA_CARDS; tests/test_dacn_release.py | Có artifact và test; dữ liệu observed giữ riêng |
| Hiệu năng và scale | performance.json, ba lần lặp mỗi cấu hình | Offline batch/RSS; không phải đo online API latency hay mở rộng thực nhiều thành phố |
| Artifact độc lập/interface | NPZ+JSON, public config, synthetic sample, README, reproduction script | Có demo ngoại tuyến; observed cần file riêng theo manifest |

## Những việc không thể xác nhận hoàn tất bằng code trong lượt này

1. Phê duyệt phạm vi và nghiệm thu của giảng viên; file đề xuất ghi 3 sinh viên
   nhưng liệt kê 4 người, cần thống nhất hồ sơ.
2. Chuỗi observed đủ support để đánh giá toàn bộ 17 Node và validation ổn định.
   Imputation không bổ sung ground-truth targets. Báo cáo hiện tại chỉ là pilot.
3. Quyền sử dụng/lưu lịch sử/phát hành dữ liệu theo hợp đồng nguồn.
4. Điều kiện cụ thể và quyết định nhận bài của tạp chí Q3. Release này chưa có
   external validation đầy đủ hoặc claim Zone-Aware GNN vượt trội.

Các mục trên phải được ghi trong báo cáo nộp. Không thay chúng bằng số liệu
synthetic hoặc tăng coverage bằng cách đổi nhãn imputation thành observed.

## Bổ sung kiểm chứng

- Resume kiểm tra nguồn/protocol để dùng lại các lượt hoàn tất sau khi bị ngắt.
- Consumer window vectorized có test giá trị/mask/scaler tương đương và phép đo
  runtime/RSS riêng (`window_optimization.json`).
- Bảng OSRM mới có 272 cặp có hướng. Kiểm tra join đa nguồn dùng Node/OpenLR/
  registry hash, lưu `multisource_join.json` khi build thành công.

## Bổ sung hoàn thiện ĐACN

- `requirements_matrix.json`: đối chiếu nguyên văn đủ 11 nhiệm vụ GĐ1/GĐ2,
  không dùng checklist Q3 thay cho yêu cầu ĐACN.
- `benchmark/node_interface.py`: giao diện dữ liệu cho Node-Agent theo thời
  gian UTC, kiểm tra provenance/bundle, tách input imputed khỏi target observed.
- `node_quality_five_criteria.json/csv`: đủ năm nhóm tiêu chí theo từng Node;
  `quality_by_static_source.json` bổ sung nguồn OSRM/OSM với trạng thái phép đo.
- `partition_reproduction.json`: tái sinh 130 protocol, numeric hashes,
  splits, target masks, scalers và mẫu số chấm điểm đều khớp.
- `SUBMISSION_REPORT.docx/pdf`: báo cáo nộp kèm giới hạn và chứng cứ.

Đề xuất gốc không ấn định phải có 28 ngày HCM observed liên tục, benchmark đủ
17 Node observed, hoặc phải có bài Q3 được nhận. Các mốc đó là mục tiêu chất
lượng nghiên cứu/định hướng của nhóm. Không dùng chúng để thay đổi yêu cầu gốc;
đồng thời vẫn phải báo cáo trung thực support, nguồn và phạm vi dữ liệu đã có.
Các quyết định về phạm vi nguồn thực tế và nghiệm thu cuối do giảng viên duyệt.
