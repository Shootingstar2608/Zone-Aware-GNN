# Kế hoạch tuần tới — HCM-Sim/HCM-Real Benchmark

**Cập nhật:** 12/11/2026. **Tuần thực hiện:** 16–20/11/2026.

## 1. Mục tiêu tuần

Chuyển dự án từ trạng thái “pipeline chạy được” sang trạng thái “có kết quả
pilot tái lập được”. Kết thúc tuần, nhóm cần có: (1) clean benchmark HCM-Sim
v2 chạy 5 seed hoặc có báo cáo tiến độ/lỗi rõ ràng; (2) HCM-Real canonical
snapshot được build lại từ raw mới nhất; (3) các nguồn tĩnh OSM/OSRM được tạo
đủ và nối theo cùng registry; (4) Data Card/source register bản nháp; (5) quyết
định có căn cứ về seasonal-naive trước khi chạy bảng chính.

HCM-Sim là traffic synthetic có kiểm soát. HCM-Real-TomTom là traffic quan sát
thật. Hai dataset không được trộn lẫn hoặc mô tả thay cho nhau.

## 2. Trạng thái đầu tuần

| Hạng mục | Trạng thái |
|---|---|
| Test suite | Lần chạy gần nhất được ghi nhận: 94 passed; chạy lại tại mốc freeze cuối |
| HCM-Sim v2 | 28 ngày, 17 node, 2,653 sample, 15 phút/snapshot |
| Frozen protocol | Chronological split, purge gap 35, train/validation/test = 1857/265/461 |
| Clean smoke | 8/8 model status=ok |
| Partition HCM-Sim v2 | 26 artifact: quantity 15, zone 5, temporal 1, drift 5 |
| Clean benchmark nhiều seed | Chưa chạy |
| Non-IID end-to-end | Quantity skew sẵn sàng pilot; zone/temporal/drift chưa hoàn chỉnh runner |
| HCM-Real raw | CSV cập nhật tới 12/11/2026; tính lại coverage từ raw ở đầu tuần |
| HCM-Real canonical | Đã dựng snapshot mới v1.1-pilot-20261112: 456 hourly snapshots, 7.752 ô lưới, observed coverage 53,16%, retrieval coverage 60,23%; còn 17 duplicate keys cần truy nguyên |
| HCM-Real static | Hiện chỉ thấy `static_nodes.csv`; chưa có zone OSM, OSRM OD, static manifest |
| Data Card/source register | Chưa thấy tài liệu hoàn chỉnh trong `docs/` |

### Cảnh báo khoa học phải kiểm tra đầu tiên

Kết quả smoke 5 epoch hiện có seasonal naive MAE 0.0663, tốt hơn Zone-Aware
GNN MAE 0.1527. Seasonal naive lấy target cùng thời điểm một ngày trước, nên
dùng lịch sử 24 giờ trong khi neural models hiện chỉ nhận 3 giờ. Cần xác nhận
không đọc tương lai và báo cáo chênh lệch ngân sách lịch sử; nếu có thể, bổ sung
setting neural với đầu vào 24 giờ. Không được bỏ seasonal-naive khỏi bảng.

### Cảnh báo bảo vệ partition

Trong `eval_non_iid.py`, `--partition-path` là nơi ghi partition quantity-skew
mới được sinh trong lần chạy. Không truyền file tổng
`data/partitions/hcm_sim_v2/partitions_meta.json`, vì có thể ghi đè 26 artifact.
Dùng tên file riêng như lệnh ở phần C.

## 3. Phân công

## A — HCM-Real, TomTom và provenance

### Việc cần làm

1. Theo dõi collector mỗi sáng; xử lý API failure/coverage bất thường.
2. Tạo báo cáo coverage theo node/ngày, missingness và road closure.
3. Viết source register cho TomTom, OSM, OSRM và HCM-Sim; với mỗi nguồn ghi
   nhà cung cấp, loại dữ liệu, thời gian/không gian bao phủ, license/terms,
   attribution, quyền chia sẻ, cách truy xuất và giới hạn sử dụng.
4. Không thay đổi registry 17 segment đã approved. Nếu bắt buộc thay đổi,
   phải tạo registry version mới và validation lại.
5. Ghi rõ TomTom là nguồn traffic động quan sát duy nhất hiện có; OSM/OSRM là
   nguồn ngữ cảnh và routing. Nêu lý do không dùng camera/cảm biến riêng nếu
   không có quyền truy cập, license hoặc cơ chế bảo vệ riêng tư phù hợp.

### Lệnh kiểm tra hàng ngày

```bash
systemctl --user list-timers zone-aware-tomtom.timer
systemctl --user status zone-aware-tomtom.timer --no-pager
journalctl --user -u zone-aware-tomtom.service -n 30 --no-pager
```

### Lệnh kiểm tra coverage

```bash
python - <<'PY'
import csv
from collections import Counter

p = "data/raw/tomtom_hcm_segments/tomtom_hcm_segments_observed.csv"
with open(p, encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

by_node = Counter(r["node_id"] for r in rows)
print("Tổng record:", len(rows))
print("Số node:", len(by_node))
print("Ít nhất/node:", min(by_node.values()))
print("Nhiều nhất/node:", max(by_node.values()))
for node, n in sorted(by_node.items()):
    print(f"{node}: {n}")
PY
```

### Đầu ra nghiệm thu

- `docs/source_register.md`.
- Báo cáo coverage/missing/closure theo node và ngày.
- Collector có log gần nhất `17/17 written; 0 failures` hoặc lỗi được ghi rõ.
- Source register ghi terms/license, attribution, quyền chia sẻ raw, thời điểm
  truy xuất và hướng dẫn tái lập cho từng nguồn.

## B — HCM-Real canonical và chất lượng dữ liệu

### Việc cần làm

1. Build snapshot mới từ raw mới nhất vào thư mục phiên bản riêng bên trong
   thư mục HCM-Real đã được Git ignore; giữ canonical cũ để đối chiếu. Đã tạo
   `v1.1-pilot-20261112`; không xóa row thiếu mà đánh dấu `is_missing`,
   `observation_status` và `quality_flag` rõ nguyên nhân.
2. Gắn static metadata: approved segment/OpenLR, zone OSM, distance/free-flow
   và adjacency OSRM.
3. Kiểm tra schema, duplicate, timestamp, range, road closure và missingness.
   Snapshot mới có 17 duplicate timestamp/node keys; builder hiện chọn candidate
   cuối cùng và gắn `duplicate_observation`. Truy nguyên các raw records, xác
   nhận thứ tự “cuối cùng” có nghĩa xác định, rồi ghi quy tắc này vào schema/docs
   trước khi freeze.
4. Tạo manifest: schema version, record count, coverage, config hash, hash artifact.

### Lệnh chạy

```bash
python scripts/build_hcm_real_canonical.py \
  --dataset-version v1.1-pilot-20261112 \
  --interval-min 60 \
  --output-dir data/processed/hcm_real_tomtom_v1/snapshots/20261112

python scripts/build_hcm_real_static_nodes.py
python scripts/collect_hcm_real_osm_zones.py
python scripts/collect_hcm_real_osrm_od.py
python scripts/build_hcm_real_static_manifest.py

pytest -q tests/test_hcm_real_schema.py \
          tests/test_build_hcm_real_canonical.py \
          tests/test_hcm_real_static_metadata.py
```

### Đầu ra nghiệm thu

- HCM-Real canonical snapshot chạy lại được; snapshot hiện tại có 456 mốc giờ
  từ 24/10 đến 12/11, 4.121 observed, 548 road-closed, 3.083 missing. Coverage
  thấp một phần do khoảng thời gian ngoài giờ thu thập; không coi ô missing là
  tốc độ bằng 0.
- Static node table, OSM-zone metadata, OSRM metadata và manifest.
- Báo cáo số row `observed`, `road_closed`, `missing`, `invalid_payload`.
- Có đủ 17 node, 17 zone rows, 272 directed OD pairs; chỉ tạo static manifest
  khi ba bảng đều tồn tại.
- So sánh snapshot cũ/mới theo raw hash, khoảng thời gian, missing, duplicate
  và coverage theo node/ngày.

## C — Benchmark, Non-IID và model

### Việc 1: kiểm tra seasonal naive

Đọc implementation để xác nhận dự báo ở thời điểm t chỉ dùng dữ liệu cùng giờ
của ngày t-1, không đọc target tương lai. Ghi rõ seasonal-naive có lịch sử 24h,
còn baseline neural hiện có lịch sử 3h; vì thế so sánh là hợp lệ về tính nhân
quả nhưng chưa ngang ngân sách đầu vào. Báo cáo hai setting riêng, hoặc thêm
baseline neural dùng 24h nếu model/pipeline hỗ trợ. Không được chọn setting sau
khi xem test để làm đẹp kết quả. Sau đó chạy:

```bash
pytest -q tests/test_temporal_benchmark.py
```

### Việc 2: clean benchmark 5 seed

```bash
python scripts/run_multi_seed.py \
  --data-dir data/processed/hcm_sim_v2 \
  --protocol data/processed/hcm_sim_v2/benchmark_protocol_v1.json \
  --models persistence mean_by_node seasonal_naive lstm gcn_gru stgcn baseline_ahgnn zone_full \
  --split-modes chrono \
  --seeds 1 2 3 4 5 \
  --epochs 100 \
  --save-checkpoints \
  --out data/results/hcm_sim_v2/clean_5seed.csv
```

Nếu job dừng giữa chừng, chạy lại cùng lệnh và thêm `--resume`.

### Việc 3: thống kê pilot

```bash
python scripts/stat_analysis.py \
  --runs data/results/hcm_sim_v2/clean_5seed.csv \
  --proposed zone_full \
  --out-prefix data/results/hcm_sim_v2/clean_5seed_statistics
```

### Việc 4: quantity-skew pilot

```bash
python scripts/eval_non_iid.py \
  --data-dir data/processed/hcm_sim_v2 \
  --partition-path data/partitions/hcm_sim_v2/quantity_skew_runner_seed1.json \
  --models seasonal_naive lstm gcn_gru stgcn baseline_ahgnn zone_full \
  --alphas 0.1 0.3 1.0 \
  --seed 1 \
  --epochs 100 \
  --out-dir data/results/hcm_sim_v2/quantity_skew_seed1
```

Thêm vào kết quả mỗi lần chạy: git commit, dataset fingerprint, protocol hash,
model config, seed, partition/mask hash, số epoch tốt nhất và thời gian chạy.
Định nghĩa rõ `feature skew` và `concept drift` trước khi gọi runner; không xem
artifact partition là bằng chứng scenario đã được đánh giá end-to-end.

### Đầu ra nghiệm thu

- `clean_5seed.csv`, với 40 record và tất cả `status=ok`.
- Bảng MAE/RMSE/MAPE/WAPE mean ± standard deviation pilot.
- Kết luận seasonal naive có nhân quả hay có lỗi leakage.
- Quantity skew seed 1 chạy end-to-end hoặc danh sách lỗi có thể tái tạo.

## D — Tái lập, tài liệu và paper

### Việc cần làm

1. Viết hai Data Card tách biệt cho HCM-Sim và HCM-Real, nêu rõ mục đích,
   provenance, đơn vị quan sát, coverage, missingness, license/redistribution,
   giới hạn đại diện và các use case không nên áp dụng.
2. Rà report/paper để không gọi HCM-Sim là traffic quan sát thật và không
   claim Federated Learning hoàn chỉnh khi chưa có FedAvg/FedProx.
3. Viết reproduction guide từ clone sạch: build HCM-Sim v2, freeze protocol,
   generate partition, run smoke, run clean benchmark và dựng canonical
   HCM-Real. Nêu rõ API/data interface để một consumer kiểu Node-Agent đọc
   schema, split và metadata; không gọi đây là Federated Learning hoàn chỉnh.
4. Chuẩn bị bảng kết quả và limitations; seasonal naive phải xuất hiện trong
   bảng chính.
5. Đo hiệu năng pipeline: thời gian build, throughput record/s, kích thước
   artifact, thời gian quality checks; thử một quy mô lớn hơn hoặc ghi rõ giới
   hạn scalability nếu chưa thể mở rộng.
6. Đối chiếu số thành viên: spec 3.6 ghi 3 sinh viên, trong khi kế hoạch nhóm
   hiện chia 4 vai trò; xác nhận với thầy trước khi nộp để thống nhất ghi nhận.
7. Tổ chức integration commit có phạm vi nhỏ. Không dùng `git add .`; không
   commit raw TomTom, API key, file tạm hoặc file DOCX đề bài.

### Lệnh kiểm tra trước khi commit

```bash
git status --short
git diff --check
git diff --stat
pytest -q
```

### Đầu ra nghiệm thu

- `docs/data_card_hcm_sim.md` và `docs/data_card_hcm_real.md`.
- Reproduction guide và claim-evidence checklist.
- Một commit/PR tích hợp có test pass, không chứa raw TomTom/API key/file không liên quan.

## 4. Lịch thực hiện

| Ngày | A: dữ liệu thật | B: data engineering | C: benchmark/model | D: tài liệu/reproducibility |
|---|---|---|---|---|
| Thứ 2 (16/11) | Kiểm tra timer/coverage | Build canonical snapshot | Kiểm tra seasonal-naive | Audit Git, Data Card skeleton |
| Thứ 3 (17/11) | Source register | Static metadata + manifest | Chạy clean 5 seed | Methodology/protocol |
| Thứ 4 (18/11) | Theo dõi API/missing | Quality report | Theo dõi hoặc resume train | Template bảng kết quả |
| Thứ 5 (19/11) | Coverage report | Fix quality issue | Stats pilot + quantity seed 1 | Limitations/claim review |
| Thứ 6 (20/11) | Chốt snapshot tuần | Freeze pilot artifact | Báo cáo benchmark pilot | Integrate report/paper |

## 5. Ba câu hỏi ở buổi họp cuối tuần

1. Seasonal naive có hợp lệ và có đang thắng không?
2. Zone-Aware GNN có thắng AH-GNN/LSTM ổn định qua 5 seed không?
3. HCM-Real canonical đã có coverage/missingness đủ rõ cho Data Card chưa?

Nếu seasonal naive hợp lệ và thắng, dự án không thất bại. Đó là bằng chứng
HCM-Sim có seasonal pattern mạnh. Paper cần báo cáo trung thực và nhóm cần
chuyển trọng tâm sang temporal shift, drift hoặc generator ablation thay vì
loại bỏ baseline mạnh.
