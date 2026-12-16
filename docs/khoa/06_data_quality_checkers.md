# 06 — Lỗi 5: Data-quality checker & report (Người 3)

> Spec: `benchmark_6_loi_spec.docx` (30/11/2026), **Lỗi 5**.
> Phạm vi code: `benchmark/checkers/*`, `benchmark/data_quality.py`, `scripts/generate_quality_report.py`.
> Test: `tests/test_data_quality_freshness.py` (13), `tests/test_data_quality_checkers.py` (19).

---

## 1. Tóm tắt một đoạn

Trước đây mỗi checker **luôn trả ra một con số** — kể cả khi không đo được gì (thiếu file → `0.0`,
thiếu `meta.json` → coi như đúng, cross-source không join được → `0.95`). Điểm tổng là trung bình
của các con số đó, nên báo cáo trông "đã kiểm chứng" trong khi nhiều tiêu chí thực chất chưa đo.

Sau khi sửa: **tiêu chí nào không đo được thì nói thẳng là `not_evaluated` + lý do, và không được tính
vào điểm.** Điểm tổng chỉ lấy trung bình trên những gì đo được, kèm "đã đo x/y tiêu chí".

---

## 2. Hợp đồng kết quả (`CheckResult`)

```
CheckResult(name, score|None, details, warnings, info,
            status, reason, n_evaluated, n_total)
status ∈ { "measured", "not_evaluated", "error" }
```

| status | `score` | Ý nghĩa |
|---|---|---|
| `measured` | số trong [0, 1] | Đo được. `n_evaluated/n_total` = số sub-check đo được / tổng sub-check |
| `not_evaluated` | `None` | Thiếu bằng chứng (thiếu file, thiếu cột, provenance là synthetic…). `reason` bắt buộc |
| `error` | `None` | Checker crash. Ghi `RuntimeError: ...` vào `reason`, **không** thành `0.0` |

`__post_init__` kiểm hợp lệ: `measured` mà `score=None` (hoặc ngược lại) là lỗi lập trình, nổ ngay.

Mỗi checker chia thành **sub-check**, mỗi sub-check là dict:
- `sub_measured(score, **details)` → `{"status": "measured", "score": ..., ...}`
- `sub_not_evaluated(reason, **details)` → `{"status": "not_evaluated", "score": None, "reason": ...}`

`CheckResult.from_subchecks(...)` = **trung bình các sub-check đã đo**; nếu không sub-check nào đo được thì cả
checker là `not_evaluated`.

**Tổng hợp (`DataQualityAssessor`)**: `overall_score` = trung bình các criterion `measured`; có thể là
`None` nếu không criterion nào đo được. Luôn kèm `evaluation_coverage = {"measured": x, "total": 5}`.
Mỗi checker chạy trong `try/except` → crash chỉ làm riêng criterion đó thành `error`, các criterion còn lại
vẫn chạy và báo cáo vẫn render.

---

## 3. Từng checker

### 3.1 Freshness — đo từ timestamp thật

Sai cũ: suy cadence từ chính dữ liệu, gộp coverage/liên tục/độ mới làm một, tính điểm cả khi không có timestamp.

Mới — `FreshnessChecker(interval_min, window_len, as_of, max_age_hours)`:

| Sub-check | Công thức | Cần |
|---|---|---|
| `coverage` | `observed / (tổng dòng − road_closed)` | canonical CSV |
| `continuity` | tỉ lệ cửa sổ trượt dài `T_in+T_out` mà **mọi** snapshot đều đầy đủ | CSV + `window_len` |
| `cadence` | tỉ lệ timestamp nằm đúng lưới `interval_min` (căn theo epoch) | CSV + `interval_min` |
| `age` | tuổi bản ghi mới nhất ≤ `max_age_hours` tại `as_of` | `as_of` + `max_age_hours` |
| `hour_dow` | độ đa dạng giờ-trong-ngày / thứ-trong-tuần | chỉ `.pt` |

Quy tắc quan trọng:
- **Interval là khai báo, không suy ra.** Nếu suy từ chính dữ liệu thì dữ liệu lệch nhịp vẫn "tự khớp với nó".
- `as_of` do người gọi cố định → báo cáo tái lập được (không dùng `now()`).
- Dòng trùng `(timestamp_utc, node_id)` và timestamp lệch lưới được **đếm riêng**, không bị nuốt.
- `.pt` không có CSV thì các check trục thời gian là `not_evaluated` (tensor không giữ timestamp thật).

### 3.2 Completeness

Sub-check: `required_keys`, `finite_values` (đếm NaN/Inf theo từng tensor), `shape_vs_meta`,
`zone_coverage` (node không có zone nào), `canonical_fields` (null trong các dòng `observed`).
Thay đổi: thiếu `meta.json` → `shape_vs_meta` là `not_evaluated` (trước là "shape_ok=True"); mismatch được đếm
theo từng chiều (`N, K, S` → bao nhiêu trong 3 khớp).

### 3.3 Validity

Đếm **từng phần tử** có (hữu hạn **và** nằm trong miền) — không còn các hệ số phạt 0.9/0.8/0.7 tuỳ ý.

| Trường | Miền |
|---|---|
| `congestion_ratio` | [0, 5] |
| `traffic_delay_s` | [0, 7200] |
| `travel_time_s` | [0, 10800] |
| `ff_ratio` | [0.5, 10] |
| `Y` (giả định congestion_ratio) | [0, 5] |
| canonical: tốc độ | [0, 150] km/h |
| canonical: thời gian đi | [0, 10800] s |
| canonical: `confidence` | [0, 1] |

- `X` không reshape được theo số feature → `not_evaluated` (trước đây coi mọi phần tử hợp lệ).
- Canonical chỉ xét các dòng `observed` (dòng `missing/road_closed` vốn là NaN, không phải lỗi).
- `congestion_ratio` canonical **cố ý loại**: DATA_CARD và generator định nghĩa khác nhau (xem §6).

### 3.4 Consistency

Giữ lại 3 phép kiểm có nghĩa, bỏ 3 phép vô nghĩa:

| Sub-check | Làm gì |
|---|---|
| `adjacency_row_norm` | mỗi hàng khác 0 của `A` có tổng ≈ 1 (tol `1e-3`) — đúng với `build_graph.py` |
| `zone_node_match` | `Z` khớp `zone_labels.csv` theo tên node; node vắng trong CSV tính là **lệch** |
| `cross_source` | join OSRM `distance_m` với `length_m` **theo khoá OD** (origin/destination, src_name/dst_name, source/target); khớp nếu lệch tương đối ≤ 25% |

`cross_source` là `not_evaluated` khi: thiếu cột khoá/khoảng cách, không có cặp OD chung, hoặc **nguồn thứ hai là
synthetic** (so OSRM với dữ liệu sinh ra không phải kiểm chứng độc lập). Trường hợp synthetic vẫn in số tham khảo
`synthetic_length_agreement` để bạn thấy nhưng **không** tính vào điểm.

Đã bỏ: bất đẳng thức tam giác (A đã row-normalize, `1/A` không phải khoảng cách), asymmetry, tương quan
`congestion_ratio` vs `ff_ratio` (hai cột gần như cùng thông tin → luôn cao).

### 3.5 Source Reliability

Sai cũ: tính đối xứng của `A`, CV, entropy rồi gọi là "độ tin cậy TomTom" — đó là kiểm tra cấu trúc, không
phải kiểm tra nguồn. Mới: chỉ dùng bằng chứng của nguồn (cần canonical CSV).

| Sub-check | Công thức |
|---|---|
| `confidence` | tỉ lệ dòng `observed` có `confidence ≥ 0.5` (ngưỡng build) |
| `retrieval_errors` | `1 − failed/attempts`; failed = `api_timeout, api_http_error, network_error, invalid_payload`; `not_collected` **không** tính là đã thử |
| `persistent_closure` | tỉ lệ node KHÔNG bị `road_closed` ≥ 95% số lần truy vấn thành công |

`.pt` hoặc dữ liệu synthetic → `not_evaluated` + provenance. Dữ liệu cấu trúc hoàn hảo **không** cho điểm
nguồn.

---

## 4. CLI

```bash
python scripts/generate_quality_report.py \
    --canonical-csv data/processed/hcm_real_tomtom_v1/hcm_real_tomtom_canonical.csv \
    --interval-min 60 --window-len 9 \
    --output data/results/data_quality_report.md \
    --json-output data/results/data_quality_report.json -v
```

- `--window-len` = `t_in + t_out` của benchmark. HCM-Real dùng `6 + 3 = 9` (`benchmark/hcm_real_windows.py`); `36` là cấu hình của Sim, đừng dùng cho dữ liệu thật.
- Có `--canonical-csv` thì không còn bắt buộc `graph_dataset.pt`.
- Exit code: `0` tốt, `1` thiếu dữ liệu đầu vào, `2` điểm < 0.5, `3` **không tiêu chí nào đo được** (JSON/MD vẫn được ghi).
- JSON: `overall_score` (có thể `null`), `evaluation_coverage`, `results.<criterion>.{status,score,reason,n_evaluated,n_total,details}`.

---

## 5. Số liệu trên HCM-Real v1-pilot (chạy thật, chỉ đọc)

CLI end-to-end trên canonical CSV + raw: **Overall 0.8658, đo được 4/5.**

| Criterion | Status | Score | Ghi chú |
|---|---|---|---|
| Completeness | measured | 1.0 | builder đã đảm bảo sẵn → ít thông tin |
| Validity | measured | 1.0 | idem |
| Consistency | **not_evaluated** | — | raw thứ hai là synthetic; số tham khảo 0.8824 / 272 cặp OD |
| Freshness | measured (3/4) | 0.5155 | coverage 0.5464, continuity **0.0**, cadence 1.0, age not_evaluated |
| Source Reliability | measured (3/3) | 0.9479 | 246 lỗi (42 timeout + 204 network), 4 233 `not_collected`, 2 node road_closed kéo dài |

Hai node `ben_thanh_market` và `district_1` bị road_closed liên tục.
`continuity` phụ thuộc `window_len`: với **9** (cấu hình thật của HCM-Real) là **0.2228** (137/615 cửa sổ hoàn toàn quan sát); với 12 là 0.1454; với 36 (cấu hình Sim) là 0.0. Chỉ 349/623 snapshot có đủ 15 node và chuỗi liền dài nhất là **35** snapshot (đã đối chiếu độc lập bằng pandas, khớp). Bảng trên dùng `--window-len 36` nên Freshness 0.5155 là số của cấu hình đó; với `--window-len 9` điểm Freshness sẽ cao hơn.

---

## 6. Quyết định mở / giả định cần nhóm chốt

1. **Mẫu số của coverage**: 54.64% (loại `road_closed` khỏi mẫu số) vs 50.94% trong `hcm_real_quality_report.md`.
   Mình chọn loại vì road_closed không phải "thiếu quan sát". Cần thống nhất định nghĩa với Người 2 (Phúc).
2. **Điểm Freshness là trung bình các sub-check**: `cadence` gần như luôn 1.0 (lưới do mình khai báo),
   `age` phụ thuộc ngưỡng tuỳ ý. Cân nhắc báo từng sub-score thay vì một số gộp khi đưa vào paper.
3. **Ngưỡng tự đặt**: `persistent_closure_share = 0.95`, `DISTANCE_REL_TOL = 0.25`, `min_confidence = 0.5`.
   Đều là tham số/hằng số trong class, đổi một dòng.
4. **`congestion_ratio`**: DATA_CARD và generator định nghĩa khác nhau → chưa có phép kiểm "ratio/travel/delay".
   Cùng vấn đề với spec Lỗi 6; cần chốt định nghĩa chung trước khi viết phép đo.
5. **Phạm vi**: CLI mặc định vẫn đọc `data/processed/graph_dataset.pt` legacy (đã biết là synthetic, xem `docs/00`).
   Chưa có tham số trỏ tới thư mục dataset Sim v2.

## 7. Giới hạn đã biết

- Đường đọc `.pt` bằng torch thật (`to_numpy` trên tensor thật, `hour_dow`) **chưa được chạy** khi phát triển
  (sandbox không cài được torch). Test dùng numpy; xem checklist test đã gửi kèm để tự xác nhận.
- Chưa so với `HCMRealQualityEvaluator` của nhánh `feat/member-b-pipeline-hardening` — nhánh đó có cùng bẫy Lỗi 5
  (điểm khi không đo được); nên tái dùng khung `CheckResult`, không tái dùng cách tính điểm.

---

## 8. Sau khi test trên Windows (torch thật, 2026-12-08)

Kết quả: 126 test pass (94 cũ + 32 mới), CLI trên HCM-Real khớp số trong §5; Overall khi có `graph_dataset.pt` = 0.8927 (5/5).
Ba test collect lỗi `fcntl` (`collection_schedule`, `tomtom_candidate_probe`, `tomtom_segment_collector`) **có từ trước**, ngoài phạm vi Lỗi 5.

Đã sửa sau test (kèm test): 
- `--canonical-csv` trỏ tới file không tồn tại → CLI báo lỗi, exit 1 (trước: im lặng chấm trên `.pt` legacy, ra 1.0).
- CLI không còn crash `UnicodeEncodeError` khi stdout bị pipe trên Windows (reconfigure UTF-8).
- Khi cả `.pt` và canonical CSV cùng được dùng, JSON/MD/CLI ghi chú: **Overall trộn hai dataset**, đừng trích như chất lượng HCM-Real.
- Validity: `A` không vuông / `Y` rỗng → `not_evaluated` (trước: `measured 0.0`).
- Consistency: cặp OD hai khoảng cách đều 0 tính là khớp (trước: NaN → lệch).
- `_hour_dow` dùng `to_numpy`; `meta.json` mở với `encoding="utf-8"`; sửa docstring đầu `base.py`.

Chưa sửa, cần nhóm quyết:
- `coverage` giữ các dòng `missing` của 2 node không bao giờ observed trong mẫu số, còn `continuity` loại hẳn 2 node đó → hai sub-check đối xử hai node này khác nhau.
- "Snapshot đầy đủ" của `continuity` = đủ 15 node observed (quality_summary đếm đủ 17 node retrieved → 347 vs 349). Phụ thuộc model có masking node thiếu hay không.

---

## 9. Lưu ý khi trích số vào paper (chỉ là cách đọc, chưa đổi code)

1. **Coverage có hai định nghĩa.** Checker: `observed / (rows − road_closed)` = **0.5464**. `hcm_real_quality_report.md`: `observed / rows` = **0.5094**.
   Cùng 10 591 dòng, 5 395 observed, 717 road_closed; chỉ khác mẫu số. Khi viết paper phải nói rõ đang dùng định nghĩa nào,
   và dùng một định nghĩa duy nhất trong cả bài. (Hai node không bao giờ observed vẫn nằm trong mẫu số của coverage,
   còn `continuity` loại chúng; nếu loại cả hai thì coverage = 5395/9345 = 0.5773. Chưa đổi, chờ nhóm chốt.)
2. **Continuity: báo kèm `window_len` và `longest_run`.** Con số đơn lẻ dễ hiểu sai. Benchmark thật dùng `Y_valid` để che
   mục tiêu thiếu nên **không** đòi cửa sổ phải quan sát đủ; "137/615 cửa sổ 9 giờ hoàn toàn quan sát" là cách nói đúng.
3. **Freshness: báo từng sub-score** (coverage, continuity, cadence, age), không báo điểm gộp. `cadence` gần như luôn 1.0
   (lưới do mình khai báo), `age` phụ thuộc ngưỡng tuỳ ý → trung bình của chúng không có nghĩa.
4. **Ngưỡng** `persistent_closure_share = 0.95`, `DISTANCE_REL_TOL = 0.25`, `min_confidence = 0.5`: đổi trong khoảng hợp lý
   không làm kết quả đổi trên dữ liệu hiện tại; ghi giá trị đã dùng trong phần phương pháp.
5. **Overall khi có cả `.pt` và canonical CSV trộn hai dataset** (có ghi chú trong report). Đừng trích làm chất lượng HCM-Real;
   trích điểm từng criterion/sub-check.

### Việc để sau (đã thống nhất, chưa làm)

- Khi có `--canonical-csv` thì bỏ qua `graph_dataset.pt` legacy (cờ `--include-pt` để đo cả hai).
- Đặt mặc định `--window-len` cho HCM-Real = 9 (hoặc đọc từ cấu hình của `build_hcm_real_windows.py`).
