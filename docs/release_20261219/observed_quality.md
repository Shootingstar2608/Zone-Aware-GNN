# 📊 Data Quality Report — HCM-Zone Dataset

> **Generated:** 2026-12-19 09:33:33

## Nguồn dữ liệu đã xử lý

| File | Trạng thái |
|---|---|
| `graph_dataset.pt` | ❌ Không có |
| `meta.json` | ❌ Không có |
| `hcm_osrm_dataset.csv (raw)` | ✅ Có |
| `tomtom_traffic.csv (raw)` | ✅ Có |
| `zone_labels.csv (raw)` | ✅ Có |
| `canonical CSV (historical_reference.csv)` | ✅ Có |

## Summary Dashboard

| Tiêu chí | Score | Status | Các giá trị thành phần (Sub-scores) |
|---|:---:|:---:|---|
| Completeness | 1.0000 | ✅ | `canonical_fields: 1.0000` |
| Validity | 1.0000 | ✅ | `canonical_ranges: 1.0000` |
| Consistency | n/a | ⏸️ | `cross_source: n/a` (not evaluated) |
| Freshness | 0.4669 | ❌ | `coverage: 0.3981`, `continuity: 0.0026`, `cadence: 1.0000`, `age: n/a` (not evaluated) |
| Source Reliability | 0.9798 | ✅ | `confidence: 1.0000`, `retrieval_errors: 0.9394`, `persistent_closure: 1.0000` |
| **Overall** | **0.8617** | | (mean of measured criteria: 4/5 measured) |

---

## 1. Completeness (Score: 1.0000)

### 📋 Chi tiết

#### canonical_fields

| Metric | Value |
|---|---|
| status | measured |
| n_observed_rows | 2666 |
| **null_counts** | |
| — current_speed_kmh | 0 |
| — free_flow_speed_kmh | 0 |
| — current_travel_time_s | 0 |
| — free_flow_travel_time_s | 0 |
| — congestion_ratio | 0 |
| — confidence | 0 |
| absent_fields | [] |

---

## 2. Validity (Score: 1.0000)

### 📋 Chi tiết

#### canonical_ranges

| Metric | Value |
|---|---|
| status | measured |
| n_observed_rows | 2666 |
| **fields** | |
| — current_speed_kmh | {'range': [0.0, 150.0], 'n_nonfinite': 0, 'below_min': 0, 'above_max': 0} |
| — free_flow_speed_kmh | {'range': [0.0, 150.0], 'n_nonfinite': 0, 'below_min': 0, 'above_max': 0} |
| — current_travel_time_s | {'range': [0.0, 10800.0], 'n_nonfinite': 0, 'below_min': 0, 'above_max': 0} |
| — free_flow_travel_time_s | {'range': [0.0, 10800.0], 'n_nonfinite': 0, 'below_min': 0, 'above_max': 0} |
| — confidence | {'range': [0.0, 1.0], 'n_nonfinite': 0, 'below_min': 0, 'above_max': 0} |

---

## 3. Consistency (Score: n/a)

> **not_evaluated** — no graph_dataset.pt and cross-source check not possible: second raw file is synthetic (data_source=synthetic): comparing it with OSRM is not an independent source check

### 📋 Chi tiết

#### cross_source

| Metric | Value |
|---|---|
| status | not_evaluated |
| reason | second raw file is synthetic (data_source=synthetic): comparing it with OSRM is not an independent source check |
| synthetic_length_agreement | 0.882400 |
| n_osrm_pairs | 272 |
| n_other_pairs | 272 |
| n_joined_pairs | 272 |
| distance_rel_tol | 0.250000 |
| median_rel_diff | 0.071900 |

---

## 4. Freshness (Score: 0.4669)

### 📋 Chi tiết

#### coverage

| Metric | Value |
|---|---|
| status | measured |
| denominator | rows excluding road_closed |
| **per_node** | |
| — ben_thanh_market | 0.418800 |
| — binh_thanh | 0.418800 |
| — district_1 | 0.421300 |
| — district_3 | 0.421300 |
| — district_5 | 0.421300 |
| — eastern_bus_station | 0.421300 |
| — hang_xanh | 0.421300 |
| — high_tech_park | 0.421300 |
| — landmark_81 | 0.421300 |
| — linh_trung | 0.421300 |
| — pham_van_dong | 0.421300 |
| — saigon_bridge | 0.033000 |
| — suoi_tien | 0.421300 |
| — tan_son_nhat_airport | 0.421300 |
| — thu_duc | 0.421300 |
| — thu_thiem_tunnel | 0.419800 |
| — vnu_hcm | 0.421300 |
| n_rows | 6698 |
| n_observed | 2666 |
| n_road_closed | 1 |
| n_missing | 3878 |
| n_invalid_payload | 153 |

#### continuity

| Metric | Value |
|---|---|
| status | measured |
| window_len | 9 |
| n_windows | 386 |
| n_complete_windows | 1 |
| interval_min | 60 |
| required_nodes | ['ben_thanh_market', 'binh_thanh', 'district_1', 'district_3', 'district_5', 'eastern_bus_station', 'hang_xanh', 'high_tech_park', 'landmark_81', 'linh_trung', 'pham_van_dong', 'saigon_bridge', 'suoi_tien', 'tan_son_nhat_airport', 'thu_duc', 'thu_thiem_tunnel', 'vnu_hcm'] |
| n_snapshots | 394 |
| n_complete_snapshots | 13 |
| n_runs | 2 |
| longest_run | 9 |

#### cadence

| Metric | Value |
|---|---|
| status | measured |
| interval_min | 60 |
| n_misaligned | 0 |
| n_unique_timestamps | 394 |
| modal_step_min | 60.000000 |
| n_duplicate_keys | 0 |

#### age

| Metric | Value |
|---|---|
| status | not_evaluated |
| reason | as_of and max_age_hours not configured |

---

## 5. Source Reliability (Score: 0.9798)

### 📋 Chi tiết

#### confidence

| Metric | Value |
|---|---|
| status | measured |
| min_confidence | 0.500000 |
| n_rows | 2666 |
| mean | 0.983600 |
| min | 0.500000 |
| p05 | 0.952400 |

#### retrieval_errors

| Metric | Value |
|---|---|
| status | measured |
| n_attempts | 2839 |
| n_failed | 172 |
| **failures_by_reason** | |
| — api_timeout | 1 |
| — api_http_error | 0 |
| — network_error | 18 |
| — invalid_payload | 153 |
| n_not_collected | 3859 |

#### persistent_closure

| Metric | Value |
|---|---|
| status | measured |
| n_nodes | 17 |
| persistent_closure_nodes | [] |
| persistent_closure_share | 0.950000 |

---

## 💡 Recommendations

- ⏸️ **Consistency** not measured: no graph_dataset.pt and cross-source check not possible: second raw file is synthetic (data_source=synthetic): comparing it with OSRM is not an independent source check
- 🔴 **Freshness** cần cải thiện gấp (score=0.47)
- ✅ Dữ liệu đầy đủ, không cần bổ sung
- 📅 Nên thu thập thêm dữ liệu để cải thiện temporal coverage (khuyến nghị: ≥ 7 ngày, bao phủ cả weekday và weekend)
