# HCM-Real TomTom Segment Collection

## Tăng số snapshot và dữ liệu có thể dùng ngay

Từ 30/11/2026, lịch thu nằm trong
`data/config/hcm_tomtom_collection_schedule.v1.json`: thu 15 phút/lần trong
đợt nhanh 72 giờ tính từ `effective_start_utc`, rồi tự về 60 phút/lần. Xem
`fast_until_utc` để biết giờ kết thúc chính xác. Timer kiểm tra mỗi 15 phút;
ngoài slot của phase hiện tại collector không gọi API. Registry segment v2
giữ nguyên hash; đổi cadence được ghi ở collection schedule riêng.

Các unit có thể review/tái cài ở `deployment/systemd/`. Service dùng `--once`
để tránh chạy bốn snapshot trong mỗi lượt timer, và làm mới `live_hourly` /
`live_15min` canonical + readiness sau mỗi lượt thành công. Hai view có cùng
khoảng 6h input -> 3h target: hourly `T_in=6,T_out=3`, 15 phút
`T_in=24,T_out=12`. Không dùng `6,3` ở cadence 15 phút rồi gọi là forecast 3h.
Hourly view chọn observation cuối bucket theo quy tắc canonical; không phải
trung bình giờ. Khi phase trở về hourly, 15-minute view giữ các ô không thu
như missing, không tự điền thành observed.

Unit là **systemd user service**: `%h` là home của người cài, không gắn với
username của người phát triển. Mẫu giả định checkout ở `~/Zone-Aware_GNN`
và interpreter ở `venv/bin/python`. Nếu dùng vị trí khác hoặc `.venv`, sửa
`WorkingDirectory`, `ExecStart` và `ExecStartPost` trong bản unit cài đặt.
Environment file nằm ngoài repo ở `~/.config/zone-aware-gnn/tomtom.env`.
Sửa mẫu trong Git không tự thay đổi unit đang chạy trên máy.

| Cadence đều | Snapshot/ngày | Record/request cơ sở/ngày (17 node) | Request/30 ngày |
|---|---:|---:|---:|
| 60 phút | 24 | 408 | 12.240 |
| 15 phút | 96 | 1.632 | 48.960 |
| 3 ngày 15 phút + 27 ngày hourly | 936 trong 30 ngày | biến thiên theo phase | 15.912 |

Đó là số cơ sở trước retry/failure, không phải cam kết có đủ observed targets.
Theo [bảng giá TomTom đối chiếu ngày 30/11/2026](https://docs.tomtom.com/pricing),
Flow Segment có allowance công khai 20.000 request/tháng; không dùng giả định
2.500 request/ngày từ bảng giá cũ để quyết định thu liên tục 15 phút.

Scheduled collector có cap cục bộ **18.000 attempt/UTC month**, tính cả retry;
ledger giữ ở `data/raw/tomtom_request_budget.json`. Bootstrap ước lượng request
cũ từ raw đã lưu, dự phòng tối đa ba attempt/file từ 30/11. Khi chạm cap,
collector dừng gọi API và ghi `budget_pause.json`. Đây là bộ đếm của scheduled
collector, không phải API billing của tài khoản: probe, lệnh manual không dùng
`--schedule`, hoặc ứng dụng khác dùng chung account/key nằm ngoài bộ đếm. Cần
xác nhận allowance/usage thực tế trên account trước khi kéo dài phase nhanh.

Để có nhiều dữ liệu mà không chờ chuỗi HCM mới, đã thêm pipeline **METR-LA**:

```bash
python scripts/download_metr_la.py
python scripts/prepare_metr_la.py
```

Nguồn archive được tham chiếu từ loader chính thức của
[PyTorch Geometric Temporal](https://github.com/benedekrozemberczki/pytorch_geometric_temporal/blob/master/torch_geometric_temporal/dataset/metr_la.py),
bài gốc/dataset reference là [DCRNN](https://github.com/liyaguang/DCRNN).
Đã kiểm tra local: **207 sensor, 34.272 bước 5 phút (119 ngày tương đương),
34.249 cửa sổ 12 -> 12**. Split purged train/validation/test:
**23.974 / 3.424 / 6.805**. Đây là observed traffic ở Los Angeles, không có
nhãn zone OSM của TP.HCM và không thay thế validation tại TP.HCM.

Raw lưu riêng ở `data/raw/metr_la/`, protocol ở
`data/processed/metr_la/protocol.json`; các thư mục data này không commit.
Source manifest lưu URL/hash/file size. Không chạy normalization full-series
của loader upstream: scaler ở đây fit trên train input timestamps. Chính sách
mask: speed <= 0 hoặc không hữu hạn là unavailable, theo convention benchmark;
phải công bố chính sách này khi báo cáo kết quả. Không gán ngày lịch tuyệt đối
hoặc nhãn zone giả cho array không có metadata đó. License phần mềm loader
không tự cấp quyền tái phát hành mọi dữ liệu bên thứ ba.

Consumer tải cửa sổ lazy, tránh materialize toàn bộ cube nhiều GB:

```python
import json
import numpy as np
from torch.utils.data import DataLoader
from benchmark.observed_traffic import ObservedTrafficWindows

with open("data/processed/metr_la/protocol.json") as f:
    protocol = json.load(f)
raw = np.load("data/raw/metr_la/node_values.npy", mmap_mode="r")
train = ObservedTrafficWindows(
    raw, protocol["splits"]["train"],
    mean=protocol["scaler"]["mean"], std=protocol["scaler"]["std"],
    t_in=protocol["T_in"], t_out=protocol["T_out"],
)
batch = next(iter(DataLoader(train, batch_size=16)))
# X=(16,207,12,3), Y/Y_valid=(16,207,12); Y in source speed units.
# Chọn Y_valid trước loss/metrics như contract masked-data bên dưới.
```

Pipeline đã chạy persistence có mask để kiểm tra cả ba split. Denominator loại
thêm các forecast mà timestep input cuối không có speed; không so trực tiếp
con số này với published benchmark có chính sách imputation/support khác.
Các lỗi model/benchmark còn lại cần sửa trước khi dùng neural comparisons làm
claim paper; có dữ liệu đủ dài không đồng nghĩa paper đã đủ bằng chứng.

## Khôi phục thu thập ngày 30/11/2026

Collector hiện mặc định dùng registry **v2** và ghi vào
`data/raw/tomtom_hcm_segments_v2/`. Hai anchor `ben_thanh_market` và
`district_1` được thay bằng road fragment mới sau khi probe trực tiếp cho thấy
đường mở, có speed/travel time, confidence >= 0.5, hình học gần anchor và OpenLR
không trùng các node khác. Đây là **pilot approval**; tên đường trong hai anchor
mới là gợi ý vị trí, chưa phải tên đường được TomTom hoặc kiểm tra bản đồ thủ
công xác nhận. Định danh dữ liệu dựa trên OpenLR/hình học trong registry.

Registry v1 và lịch sử cũ được giữ nguyên. **Không ghép v1/v2 theo `node_id`**:
hai node thay anchor đã trở thành series đoạn đường khác. Muốn tiếp tục v1
phải chỉ định cả `--config data/config/hcm_tomtom_segments.v1.json` và
`--out-dir data/raw/tomtom_hcm_segments`.

Collector kiểm tra OpenLR, khoảng cách tới polyline, closure và miền giá trị;
retry lỗi mạng/server tạm thời tối đa hai lần; khóa file để tránh hai tiến trình
ghi đồng thời; từ chối append vào raw CSV thuộc registry hash khác. Raw response
bị loại vẫn được giữ để audit. HTTP thành công nhưng identity/payload sai được
ghi thành `invalid_payload`, không đưa vào observed CSV. Collector chạy trên
Linux/macOS vì dùng `fcntl` để khóa file.

Mỗi snapshot tạo `latest_health.json`: tách `retrieved_nodes` khỏi
`usable_traffic_nodes`, liệt kê closure/failure và ghi `status=degraded` khi
không đủ target hợp lệ. Closure vẫn là trạng thái quan sát có giá trị, nhưng
không được chấm như số đo tốc độ. Ngữ nghĩa trường được mô tả trong
[TomTom Flow Segment Data](https://docs.tomtom.com/traffic-api/documentation/tomtom-maps/v1/traffic-flow/flow-segment-data).

Service `zone-aware-tomtom.service` dùng mặc định v2 và collection schedule;
timer `zone-aware-tomtom.timer` kiểm tra lịch mỗi 15 phút. Máy phải
bật và có mạng. `Persistent=true` chạy bù một lượt khi máy hoạt động lại; nó
không thể lấy lại các phép đo traffic thời gian thực đã bỏ lỡ khi máy tắt.

Build snapshot v2 bằng các đường dẫn tách biệt:

```bash
python scripts/build_hcm_real_canonical.py \
  --config data/config/hcm_tomtom_segments.v2.json \
  --raw-csv data/raw/tomtom_hcm_segments_v2/tomtom_hcm_segments_observed.csv \
  --errors-jsonl data/raw/tomtom_hcm_segments_v2/collection_errors.jsonl \
  --output-dir data/processed/hcm_real_tomtom_v2/snapshots/20261130-pilot \
  --dataset-version v2-pilot-20261130
```

Snapshot builder kiểm tra raw/registry hash; báo coverage theo node/ngày,
chuỗi usable liên tiếp dài nhất và các node chưa từng có target usable. Lỗi API
ở cuối chuỗi được tính vào grid. Có thể truyền `--end-utc` ISO-8601 để đưa cả
khoảng chưa thu tới cutoff vào báo cáo; thời điểm cutoff không được cắt bỏ dữ
liệu đã thu.

## Cửa sổ dữ liệu giờ và target mask

Không dùng trực tiếp setting synthetic `T_in=12,T_out=24` cho hourly observed
data. Adapter mới mặc định dùng **6 giờ input -> 3 giờ output**, target là
`congestion_ratio`; đây là setting pilot được công bố rõ, chưa là lựa chọn tối
ưu đã chứng minh. Có thể đổi `--target current_speed_kmh`, `--t-in`, `--t-out`
và phải chạy lại artifact/protocol tương ứng.

```bash
python scripts/build_hcm_real_windows.py \
  --canonical data/processed/hcm_real_tomtom_v2/snapshots/20261130-pilot/hcm_real_tomtom_canonical.csv \
  --out-dir data/processed/hcm_real_tomtom_v2/snapshots/20261130-pilot/windows_6h_3h \
  --interval-min 60 --t-in 6 --t-out 3 --min-confidence 0.5
```

Output là `masked_windows.npz` và `readiness.json`. NPZ này có contract riêng,
**không cắm trực tiếp vào `train.py` legacy**:

- `X`: `(sample,node,T_in,6)`, gồm bốn biến traffic gốc, `is_observed` và
  `is_road_closed`. Giá trị input thiếu được fill 0 kèm flag, không phải speed=0
  quan sát được; không nội suy từ tương lai.
- `X_observed`: validity mask `(sample,node,T_in)`; low-confidence, closure và
  missing không được coi là input traffic đo hợp lệ.
- `Y`, `Y_valid`: `(sample,node,T_out)`. Target thiếu/closure là NaN; bắt buộc
  chọn các phần tử mask=true **trước** khi tính loss/metric, tránh `0 * NaN`.
- `X_normalized`, `x_train_mean/std`: chỉ có khi đủ train input; scaler fit
  các raw timestamp input quan sát trong train, không fit validation/test.
- `forecast_start_utc`: timestamp thật của target đầu tiên. Các giờ bị thiếu
  vẫn giữ vị trí trên grid; cửa sổ không nối tắt qua gap.

Ví dụ loss PyTorch cho consumer mới:

```python
valid = batch_y_valid.bool()
if valid.any():
    loss = torch.nn.functional.huber_loss(prediction[valid], batch_y[valid])
else:
    # Không cập nhật forecast loss từ nhãn bị thiếu.
    continue
```

`readiness.json` lưu split chronological, purge gap `T_in+T_out-1`, target unit,
hash nguồn/artifact, support theo node/split và persistence đo trên raw units.
Baseline chỉ được chấm khi target hợp lệ và timestep input cuối có quan sát;
report công bố denominator riêng, không giả định các model có support giống
nhau. Số valid target là số ô trong các forecast window, có thể lặp timestamp
giữa các cửa sổ, không phải số phép đo độc lập.

`ready_for_masked_pilot=true` chỉ xác nhận có input/target để thử pipeline ở cả
ba split. `ready_for_all_node_benchmark` còn yêu cầu mọi node có target ở cả ba
split; các cờ này không xác nhận đủ dữ liệu để kết luận khoa học. Exit code 2
là **chưa đủ dữ liệu tạo pilot splits**, vẫn lưu báo cáo; với v2 mới bắt đầu
thu, đây là trạng thái dự kiến. Không ghép lịch sử v1 để làm v2 có vẻ đủ dài.

Đã kiểm tra lịch sử v1 tại snapshot `20261130-recovery`: adapter tạo được
873 vị trí cửa sổ 6h/3h với mask nhưng hai node cũ không có target. Dữ liệu đó
chỉ hỗ trợ pilot có coverage công bố rõ; chưa phải benchmark đủ 17 node.

## Mục đích

Thu thập **traffic quan sát thực** ở 17 neo đoạn đường tại TP.HCM, tương ứng
với 17 node HCM-Sim. Đây không phải dữ liệu synthetic và không thay thế
HCM-Sim: HCM-Sim là controlled benchmark; collector này tạo evidence thực để
kiểm tra/calibrate benchmark.

## Vì sao không query 272 cặp OD

272 cặp $\times$ 96 snapshot/ngày ở khoảng 15 phút cần 783.360 request/tháng,
vượt xa free tier. Collector dùng 17 điểm neo road segment. Với khoảng 60 phút,
nó dùng khoảng 12.240 request trong 30 ngày.

## Cấu hình segment

`data/config/hcm_tomtom_segments.v1.json` là registry lịch sử đã được approved;
v2 là registry pilot đang thu. Với registry mới, bắt đầu bằng trạng thái
`pending_api_validation` và chỉ chốt sau khi kiểm tra API/hình học, closure và
traffic usability. Quy trình probe:

1. Xuất API key cục bộ, không commit:

   ```bash
   export TOMTOM_API_KEY='...'
   ```

2. Chạy kiểm tra một snapshot:

   ```bash
   python scripts/collect_tomtom_segments.py --validate-only
   ```

3. Mở `data/raw/tomtom_hcm_segments_v2/segment_validation_pending_review.json`
   cùng các raw response. Kiểm tra hình học `returned_segment_coordinates`,
   functional road class và mã `openlr` (nếu TomTom trả về) có nằm trên road
   segment mong muốn không.

4. Chỉ sau khi kiểm tra, đổi từng `status` thành `approved` và bổ sung tên
   đường đã đối chiếu bản đồ, thời điểm xác thực và OpenLR (nếu có) vào object
   segment. Flow Segment Data không bảo đảm trả tên đường, nên tên đường là kết
   quả của bước đối chiếu hình học, không được tự suy diễn từ tên node. Commit
   **config**, không commit API key hay raw response.

## Thu thập chính thức

```bash
python scripts/collect_tomtom_segments.py --once \
  --schedule data/config/hcm_tomtom_collection_schedule.v1.json
```

Chạy định kỳ từ scheduler/cron của máy có API key. Output local:

```text
data/raw/tomtom_hcm_segments_v2/raw/*.json
data/raw/tomtom_hcm_segments_v2/tomtom_hcm_segments_observed.csv
data/raw/tomtom_hcm_segments_v2/collection_errors.jsonl
data/raw/tomtom_hcm_segments_v2/latest_health.json
```

CSV chuẩn hóa có `current_speed_kmh`, `free_flow_speed_kmh`, travel time,
confidence, road closure và `congestion_ratio = current/free-flow travel time`.
Không công bố raw response hay dữ liệu đã thu trước khi rà điều khoản TomTom.

## Chuyển raw data sang canonical dataset

Raw CSV không nên được dùng trực tiếp cho benchmark vì một API timeout làm mất
hẳn dòng của node. Sau khi có dữ liệu mới, chạy:

```bash
python scripts/build_hcm_real_canonical.py --dataset-version v1-pilot
```

Lệnh cuối giữ mặc định đọc lịch sử v1 để tương thích; để build v2 phải dùng
các tham số đầy đủ ở đầu tài liệu.

Builder tạo lưới thời gian x 17 node, thêm row missing cho timeout/gap, kiểm
tra duplicate/range/ratio, gắn quality flag và sinh manifest/quality summary.
Chi tiết contract: `docs/hcm_real_canonical_schema.md`.
