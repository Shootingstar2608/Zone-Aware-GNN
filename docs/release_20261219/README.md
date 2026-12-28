# Bản bàn giao kỹ thuật Đề tài 1 — 19/12/2026

Bản này hiện thực pipeline dữ liệu và benchmark Non-IID. Đọc `RESULTS.md` để xem
kết quả đã chạy, `ACCEPTANCE.md` để xem mức đáp ứng yêu cầu. Không diễn giải
bản bàn giao kỹ thuật là xác nhận của giảng viên hoặc cam kết được nhận bài Q3.

## Chạy lại

Từ thư mục gốc repo, dùng Python và các phiên bản trong `requirements-release.txt`.
Các lệnh benchmark không cần gọi API hoặc đọc API key.

```bash
python -m pytest -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/run_dacn_release.py
python scripts/report_dacn_release.py
python scripts/measure_dacn_pipeline.py \
  --series data/release_private/dacn_20261219/hcm_sim_v2/dataset
```

Lệnh benchmark mặc định gồm HCM-Sim và HCM-Real; nhánh HCM-Real cần dữ liệu
riêng của nhóm ở đường dẫn trong config. Người không có dữ liệu riêng dùng
`configs/dacn_public.json` và `--out data/release_private/public_reproduction`.
Mẫu synthetic đi kèm có thể chạy bằng `scripts/reproduce_dacn_sample.py`.

`configs/dacn_release.json` cố định 10 seed, tối đa 30 epoch, patience=5,
batch=128, Adam lr=0.003, CPU 2 torch threads. Chọn checkpoint bằng MAE
validation; không chỉnh cấu hình theo test. Ridge dùng alpha=1 cố định.
Không cần chạy lại collector hoặc ghi đè dataset legacy.

## Dữ liệu và giao diện

`benchmark/release_data.py` cung cấp `Series`, `load_sim`, `load_reference`,
`scenario`, `windows`. `Series.save/load` lưu NPZ + JSON có kiểm tra SHA-256.
`windows` trả `X(sample,node,time,feature+2)`, `Y(sample,node,horizon)`,
`Y_valid` và scaler. Hai feature cuối là `input_available`, `input_imputed`.
Y thiếu được giữ NaN; luôn chọn mask trước loss/metric.

Node có tên/ID rõ; timestamp lưu UTC, taxonomy calendar dùng Asia/Ho_Chi_Minh.
Dataset synthetic có adjacency và zones từ graph artifact hiện có. Dataset
observed kiểm tra OpenLR với static_nodes.csv; adjacency identity là placeholder
được công bố, vì vậy không chạy graph baseline trên observed và không gán zone giả.
Đây là interface file cho Node-Agent; không có server API hay FL training trong release.

## Protocol và scenarios

- Split chronological 70/10/phần còn lại, loại `T_in+T_out-1` window starts
  giữa các tập; khoảng cách hai starts giữ lại phải >= `T_in+T_out`.
- Scaler chỉ fit các timestamp input duy nhất được phép thấy trong train.
  Giá trị target thiếu không được dùng để fit, train hoặc chấm điểm.
- IID là tên control chronological, không tuyên bố các mẫu thời gian độc lập.
- Quantity skew: xác suất quan sát khác nhau theo Node; che cả input và nhãn
  trên raw-time grid train. Mức 0.5/0.9 kiểm soát độ chênh coverage.
- Feature skew: bias calibration ở feature travel_time của một nửa Node,
  mức 25%/75%, giữ target. Đây là perturbation cảm biến, khác incident vật lý.
- Temporal shift: giảm 50%/100% cửa sổ train/validation có target cuối tuần;
  chấm trên các cửa sổ target cuối tuần tương lai. Có lưu exact split indices.
- Concept drift: incident ở một nhóm Node sau điểm bắt đầu test, tăng ratio
  và travel_time bằng profile ramp/plateau/recovery, tính lại delay và ff_ratio.
  Free-flow giữ nguyên. Đây là một cơ chế drift được kiểm soát, chưa bao quát
  mọi kiểu thay đổi quan hệ X–Y.
- Input masking: che input 20%/50% trên raw-time grid; giữ target support.
- HCM-Real chạy hai nhánh input: không điền và điền lịch sử. Cả hai có cùng Y/mask.

Model gồm mean-by-node, persistence, ridge, node GRU; HCM-Sim thêm GCN-GRU
và LSTM. Persistence lấy input hợp lệ gần nhất trong cửa sổ, nếu không có dùng
mean train của Node. Công bố fallback này để so sánh trên cùng target support.
GRU node-shared hidden=16; GCN-GRU hidden=16; LSTM hidden=32 một layer.
Các biến thể Zone-Aware GNN của paper cũ không phải đóng góp được kiểm chứng
trong release này; không tái dùng bảng cũ làm claim mới.

## Đầu ra

- `execution.json`: config, phiên bản Python/torch, Git commit và code hashes
  (quan trọng khi working tree chưa commit).
- Mỗi scenario/seed có `protocol.json`: splits, masks, scaler, nguồn và hash.
- Mỗi model có metrics tổng, theo Node/horizon và số target được chấm.
- `runs.csv`, `summary.csv`, `paired_comparisons.csv`: kết quả và thống kê.
- `completion.json`: chỉ được ghi khi toàn bộ lượt chạy kết thúc.
- `performance.json`: đo batch processing offline; không phải latency TomTom API.

Hash numeric arrays/masks dùng để kiểm tra tái lập. Thời gian chạy, timestamp
thực thi và đường dẫn nguồn tuyệt đối là metadata máy chạy, không phải các
trường phải giống bit-for-bit giữa hai máy.

## Ví dụ consumer tại một Node

```python
from benchmark.release_data import Series, windows
from benchmark.observed_traffic import purged_splits
s = Series.load('data/samples/dacn_synthetic')
splits = purged_splits(len(s.values) - 12 - 24 + 1, 12, 24)
X, Y, Y_valid, scaler = windows(s, splits, 12, 24)
node_index = s.nodes.index('District 1')
node_train_X = X[splits['train'], node_index]
node_train_Y = Y[splits['train'], node_index]
node_train_valid = Y_valid[splits['train'], node_index]
# Consumer chọn node_train_valid trước loss; không nhân mask với NaN.
```

Chạy kiểm tra clean checkout bằng `python scripts/verify_dacn_checkout.py`.
Script tạo Git snapshot cục bộ trong thư mục ignored, clone sang thư mục mới,
chạy demo và so sánh hash. Không sửa lịch sử Git của project chính, không push.
Đây là kiểm chứng clean checkout với dependency đã cài; chưa kiểm tra cài lại
mọi package từ đầu trên một máy khác.

## Tối ưu và tiếp tục khi bị ngắt

Thêm `--resume` vào lệnh runner để tiếp tục các lượt còn thiếu. Runner kiểm tra
cấu hình, hash nguồn tính toán, protocol và target support trước khi dùng cache;
nếu chúng khác thì dừng với lỗi. Giữ `execution.json`, `resume.json` và mọi
`protocol.json` cùng kết quả khi bàn giao. Runner được phép bổ sung cơ chế
resume; các nguồn tính toán số phải trùng với execution ban đầu.

Consumer tùy chọn `scripts.optimized_release_windows.optimized_windows` dùng
NumPy view cho cửa sổ chồng lấn. X và target mask là view chỉ đọc; consumer muốn
sửa in-place cần copy rõ ràng. Test xác nhận bằng bản hiện tại cả khi input
missing, có imputation và input masking. `window_optimization.json` lưu phép đo
so sánh có process isolation; tốc độ phụ thuộc máy và workload. Lượt benchmark
model chính vẫn dùng bản recorded trong execution.json.

`pytest.ini` chỉ quét thư mục tests, tránh thu nhầm script trong các checkout
reproduction ở data/release_private. Quick test pipeline là lệnh riêng trong CI.
Trong gói ZIP tối giản, chạy `python -m pytest tests/test_dacn_release.py -q`;
suite toàn repo cần các artifact legacy của checkout đầy đủ.

Kết quả JSON và CSV của runner được ghi qua file tạm rồi thay thế, giúp tránh
để lại file đang ghi dở khi dừng process. Resume yêu cầu cùng runtime Python/
torch. Bản giải nén ZIP chạy được khi không có Git metadata; manifest vẫn ghi
hash code và dữ liệu để đối chiếu nguồn.

## Bàn giao và kiểm tra gói ZIP

`python scripts/package_dacn_release.py` tạo `artifacts/dacn_release_20261219.zip`
chứa code, cấu hình, dữ liệu synthetic, mẫu demo và báo cáo. Mỗi file có SHA-256
trong ARTIFACT_MANIFEST.json, được đọc lại và kiểm tra sau đóng gói.
`archive_check.json` ghi kiểm tra giải nén: 25 invariant tests, sample reproduction
và một lượt CLI baseline. Source CSV/raw TomTom không nằm trong ZIP.

`python scripts/build_dacn_node_bundle.py` tạo bundle Node + OSRM routing graph
trong data/release_private và bằng chứng join ở multisource_join.json.
Các dự báo observed đã chạy dùng identity adjacency; routing graph mới chỉ là
artifact tích hợp đa nguồn, chưa được dùng để thay đổi các metric đã công bố.

## Hoàn thiện hồ sơ ĐACN theo đúng đề xuất

Báo cáo nộp: `SUBMISSION_REPORT.docx` / `SUBMISSION_REPORT.pdf`.
`requirements_matrix.json` trích đúng 5 nhiệm vụ GĐ1 và 6 nhiệm vụ GĐ2, lưu hash
file đề xuất gốc và đường dẫn bằng chứng cho từng nhiệm vụ.

```bash
python scripts/demo_dacn_node.py
python scripts/audit_dacn_nodes.py \
  --routes data/processed/hcm_real_tomtom_v2/static_20261219/osrm_od_reference.csv
python scripts/build_dacn_node_bundle.py
python scripts/verify_dacn_partitions.py
python scripts/build_dacn_submission.py
python scripts/export_dacn_report.py
```

Các lệnh dùng observed data cần file riêng; demo Node mặc định chỉ dùng mẫu
synthetic đã đóng gói. NodeDataInterface đọc theo Node và khoảng thời gian UTC
[start,end), trả bản sao các giá trị, `input_available`, `input_imputed`,
`target_valid`. Có thể truyền static bundle đã kiểm tra hash để lấy tọa độ,
OpenLR, routing graph và zones nếu thật sự có. Interface từ chối bundle khác
series hoặc đã bị sửa; registry phải trùng hash đã xác minh khi tạo Series.

`node_quality_five_criteria.json/csv` có đủ năm nhóm chỉ số cho 17 Node, với
as_of cố định khi đo freshness. `quality_by_static_source.json` ghi riêng
OSRM/OSM và các trường không đo được. Không lấy provider confidence làm ground
truth. `partition_reproduction.json` xác nhận đã tái sinh toàn bộ 130 protocol,
không chỉ chạy lại một sample.

Phần bổ sung Node interface/tài liệu không thay thuật toán đã dùng cho bảng
740 lượt thực nghiệm. `delivery_validation.json` ghi hash code bổ sung ở thời
điểm đóng gói; execution/resume của bảng model vẫn giữ nguyên để truy vết.
