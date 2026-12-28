"""
tests/test_data_pipeline.py
============================
Test cho phần 4.1 (Bảo) — Data simulator & dataset provenance, theo
DoD trong kế hoạch tuần Non-IID benchmark:

  - hash deterministic theo seed
  - đủ 4 time labels
  - label khớp hour
  - đúng công thức S = T - T_in - T_out + 1
  - metadata đánh dấu synthetic

Test không phụ thuộc dữ liệu thật trong data/raw/: các test đơn vị tự
dựng DataFrame nhỏ (tiny_edges_and_zones fixture). Chỉ 1 test tích hợp
end-to-end (test_end_to_end_pipeline_creates_manifest_and_all_labels)
cần data/raw/hcm_osrm_dataset.csv + zone_labels.csv thật — test này tự
skip nếu không có, để clone sạch / CI fixture nhỏ vẫn chạy được các
test còn lại không cần raw private.
"""

import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load_module(name: str, rel_path: str):
    """Load module theo đường dẫn file, không cần scripts/ là package
    (không cần __init__.py) — tránh phụ thuộc cấu trúc repo cụ thể."""
    full_path = os.path.join(ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, full_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_graph = _load_module("hcmsim_build_graph", "scripts/build_graph.py")
gen_traffic = _load_module(
    "hcmsim_gen_traffic", "scripts/dev/generate_synthetic_traffic.py"
)


# ══════════════════════════════════════════════
# Fixtures — dữ liệu nhỏ, tự tạo, KHÔNG cần raw thật
# ══════════════════════════════════════════════
@pytest.fixture
def tiny_edges_and_zones():
    edges_base = pd.DataFrame(
        {
            "origin": ["A", "B", "C"],
            "destination": ["B", "C", "A"],
            "distance_m": [1000.0, 1500.0, 1200.0],
            "duration_s": [120.0, 180.0, 150.0],
        }
    )
    df_zone = pd.DataFrame(
        {
            "commercial": [1, 0, 0],
            "residential": [0, 1, 0],
            "industrial": [0, 0, 1],
            "school": [0, 0, 0],
            "university": [0, 0, 0],
            "hospital": [0, 0, 0],
            "transport": [0, 0, 0],
            "park": [0, 0, 0],
        },
        index=["A", "B", "C"],
    )
    df_zone.index.name = "node"
    return edges_base, df_zone


# ══════════════════════════════════════════════
# 1) Hash / kết quả deterministic theo seed
# ══════════════════════════════════════════════
def test_generator_deterministic_by_seed(tiny_edges_and_zones):
    edges_base, df_zone = tiny_edges_and_zones

    df1 = gen_traffic.generate_traffic_dataframe(
        seed=123, days=2, edges_base=edges_base, df_zone=df_zone
    )
    df2 = gen_traffic.generate_traffic_dataframe(
        seed=123, days=2, edges_base=edges_base, df_zone=df_zone
    )
    pd.testing.assert_frame_equal(df1, df2)

    df3 = gen_traffic.generate_traffic_dataframe(
        seed=999, days=2, edges_base=edges_base, df_zone=df_zone
    )
    assert not df1["congestion_ratio"].equals(
        df3["congestion_ratio"]
    ), "Seed khac nhau nhung cho ra cung mot ket qua — nhieu dang bi seed sai cach"


def test_generator_file_hash_deterministic_by_seed(tmp_path, tiny_edges_and_zones):
    """Cung seed -> hash file CSV giong het nhau (quan trong vi manifest.json
    dung hash file nay de provenance)."""
    edges_base, df_zone = tiny_edges_and_zones

    out1 = tmp_path / "run1.csv"
    out2 = tmp_path / "run2.csv"
    out3 = tmp_path / "run3.csv"

    gen_traffic.run_and_save(
        str(out1), seed=7, days=1, edges_base=edges_base, df_zone=df_zone, verbose=False
    )
    gen_traffic.run_and_save(
        str(out2), seed=7, days=1, edges_base=edges_base, df_zone=df_zone, verbose=False
    )
    gen_traffic.run_and_save(
        str(out3), seed=8, days=1, edges_base=edges_base, df_zone=df_zone, verbose=False
    )

    h1 = build_graph.compute_file_hash(str(out1))
    h2 = build_graph.compute_file_hash(str(out2))
    h3 = build_graph.compute_file_hash(str(out3))

    assert h1 == h2, "Cung seed phai cho ra file CSV giong het nhau (hash khop)"
    assert h1 != h3, "Khac seed phai cho ra file khac nhau"


def test_compute_file_hash_changes_with_content(tmp_path):
    f = tmp_path / "dummy.csv"
    f.write_text("a,b\n1,2\n")
    h_before = build_graph.compute_file_hash(str(f))
    h_again = build_graph.compute_file_hash(str(f))
    assert h_before == h_again

    f.write_text("a,b\n1,3\n")
    h_after = build_graph.compute_file_hash(str(f))
    assert h_before != h_after


# ══════════════════════════════════════════════
# 2) Đủ 4 time labels
# ══════════════════════════════════════════════
def test_generator_produces_all_four_time_labels(tiny_edges_and_zones):
    edges_base, df_zone = tiny_edges_and_zones
    # 7 ngay du de cover het cac khung gio trong ngay (dem, sang, chieu, binh thuong)
    df = gen_traffic.generate_traffic_dataframe(
        seed=42, days=7, edges_base=edges_base, df_zone=df_zone
    )
    labels = set(df["time_label"].unique())
    assert labels == {
        "night",
        "rush_morning",
        "rush_evening",
        "normal",
    }, f"Thieu nhan thoi gian, chi thay: {labels}"


def test_time_label_of_covers_all_four_indices_over_24h():
    indices = {build_graph.time_label_of(h) for h in range(24)}
    assert indices == {0, 1, 2, 3}


# ══════════════════════════════════════════════
# 3) Label khớp hour (giữa generator và build_graph, và trong chính generator)
# ══════════════════════════════════════════════
def test_time_label_matches_between_modules_for_every_hour():
    """get_time_label() (generator, tra ve string) va time_label_of()
    (build_graph, tra ve int) PHAI khop 100% tren toan bo 24 gio."""
    label_to_idx = {"night": 0, "rush_morning": 1, "rush_evening": 2, "normal": 3}
    for hour in range(24):
        gen_label = gen_traffic.get_time_label(hour)
        graph_idx = build_graph.time_label_of(hour)
        assert label_to_idx[gen_label] == graph_idx, (
            f"Lech nhan tai hour={hour}: generator='{gen_label}' "
            f"(idx ky vong={label_to_idx[gen_label]}) vs build_graph idx={graph_idx}"
        )


def test_generated_rows_time_label_matches_timestamp_hour(tiny_edges_and_zones):
    edges_base, df_zone = tiny_edges_and_zones
    df = gen_traffic.generate_traffic_dataframe(
        seed=1, days=1, edges_base=edges_base, df_zone=df_zone
    )
    hours = pd.to_datetime(df["timestamp"]).dt.hour
    expected = hours.apply(gen_traffic.get_time_label)
    assert (df["time_label"] == expected).all()


# ══════════════════════════════════════════════
# 4) Công thức S = T - T_in - T_out + 1
# ══════════════════════════════════════════════
@pytest.mark.parametrize("T,t_in,t_out", [(50, 12, 3), (30, 5, 2), (100, 24, 6)])
def test_sliding_window_sample_count_formula(T, t_in, t_out):
    N, F = 5, 4
    rng = np.random.default_rng(0)
    X = rng.standard_normal((T, N, F))
    hours = [h % 24 for h in range(T)]
    times = [build_graph.time_label_of(h) for h in hours]
    dows = [0] * T

    X_w, Y_w, T_w, H_w, D_w, Sinc_w = build_graph.create_samples(
        X, times, hours, dows, t_in, t_out
    )

    expected_S = T - t_in - t_out + 1
    assert X_w.shape[0] == expected_S
    assert Y_w.shape[0] == expected_S
    assert T_w.shape[0] == expected_S
    assert H_w.shape[0] == expected_S
    assert D_w.shape[0] == expected_S
    assert Sinc_w.shape[0] == expected_S

    assert X_w.shape[1] == N
    assert X_w.shape[2] == t_in * F
    assert Y_w.shape[2] == t_out


# ══════════════════════════════════════════════
# 5) Metadata đánh dấu synthetic
# ══════════════════════════════════════════════
def test_generator_metadata_marks_synthetic(tmp_path, tiny_edges_and_zones):
    edges_base, df_zone = tiny_edges_and_zones
    out_csv = tmp_path / "hcm_sim_traffic.csv"

    gen_traffic.run_and_save(
        out_path=str(out_csv),
        seed=7,
        days=1,
        edges_base=edges_base,
        df_zone=df_zone,
        verbose=False,
    )

    meta_path = tmp_path / "hcm_sim_traffic.meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())

    assert meta["data_source"] == "synthetic"
    assert meta["seed"] == 7
    assert meta["num_days"] == 1
    assert "simulator" in meta
    assert "start_time" in meta
    assert "interval_min" in meta


def test_build_graph_loads_traffic_meta(tmp_path, tiny_edges_and_zones):
    edges_base, df_zone = tiny_edges_and_zones
    out_csv = tmp_path / "hcm_sim_traffic.csv"
    gen_traffic.run_and_save(
        out_path=str(out_csv),
        seed=3,
        days=1,
        edges_base=edges_base,
        df_zone=df_zone,
        verbose=False,
    )
    meta = build_graph.load_traffic_meta(str(out_csv))
    assert meta is not None
    assert meta["data_source"] == "synthetic"

    # File khong ton tai (vd traffic that, khong co .meta.json) -> None
    assert build_graph.load_traffic_meta(str(tmp_path / "khong_ton_tai.csv")) is None


def test_get_git_commit_hash_never_raises():
    h = build_graph.get_git_commit_hash()
    assert isinstance(h, str) and len(h) > 0


# ══════════════════════════════════════════════
# 6) Tích hợp end-to-end (chỉ chạy nếu có raw data thật)
# ══════════════════════════════════════════════
RAW_OSRM = os.path.join(ROOT, "data/raw/hcm_osrm_dataset.csv")
RAW_ZONE = os.path.join(ROOT, "data/raw/zone_labels.csv")


@pytest.mark.skipif(
    not (os.path.exists(RAW_OSRM) and os.path.exists(RAW_ZONE)),
    reason="Can data/raw/hcm_osrm_dataset.csv + zone_labels.csv that de chay end-to-end",
)
def test_end_to_end_pipeline_creates_manifest_and_all_labels(tmp_path):
    import torch

    traffic_csv = tmp_path / "hcm_sim_traffic.csv"
    out_dir = tmp_path / "hcm_sim_v1"

    subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "scripts/dev/generate_synthetic_traffic.py"),
            "--seed",
            "7",
            "--days",
            "3",
            "--out",
            str(traffic_csv),
        ],
        check=True,
        cwd=ROOT,
    )
    assert traffic_csv.exists()
    assert (tmp_path / "hcm_sim_traffic.meta.json").exists()

    subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "scripts/build_graph.py"),
            "--traffic-path",
            str(traffic_csv),
            "--out-dir",
            str(out_dir),
            "--t_in",
            "4",
            "--t_out",
            "2",
        ],
        check=True,
        cwd=ROOT,
    )

    dataset_path = out_dir / "graph_dataset.pt"
    manifest_path = out_dir / "manifest.json"
    meta_path = out_dir / "meta.json"
    assert dataset_path.exists()
    assert manifest_path.exists()
    assert meta_path.exists()

    manifest = json.loads(manifest_path.read_text())
    assert manifest["data_source"] == "synthetic"
    assert manifest["t_in"] == 4
    assert manifest["t_out"] == 2
    assert "git_commit" in manifest
    assert manifest["traffic_sha256"] is not None

    meta = json.loads(meta_path.read_text())
    assert meta["data_source"] == "synthetic"
    assert meta["target_feature"] == 0
    assert meta["target_name"] == "congestion_ratio"
    assert meta["target_unit"] == "ratio"
    assert meta["interval_min"] == 15
    assert meta["is_regular_grid"] is True

    ds = torch.load(dataset_path, weights_only=False)
    assert "snapshot_timestamps_utc_s" in ds
    assert "origin_timestamps_utc_s" in ds
    assert "X_valid" in ds and ds["X_valid"].dtype == torch.bool
    assert "Y_valid" in ds and ds["Y_valid"].dtype == torch.bool
    assert ds["X_valid"].shape == (meta["S"], meta["N"], meta["T_in"], meta["F"])
    assert ds["Y_valid"].shape == (meta["S"], meta["N"], meta["T_out"])
    assert ds.get("validity_schema_version") == "v1"
    assert meta.get("validity_schema_version") == "v1"
    assert manifest.get("validity_schema_version") == "v1"
    assert len(ds["origin_timestamps_utc_s"]) == meta["S"]
    labels_present = set(ds["time_labels"].tolist())
    assert labels_present == {
        0,
        1,
        2,
        3,
    }, f"Thieu label trong dataset: {labels_present}"


def test_tomtom_builder_distinguishes_observed_zero_missing_row_and_feature_nan():
    """Observed 0.0 keeps valid=True; missing (ts, node) row is zero-fill valid=False; per-feature invalid stays isolated."""
    nodes = ["A", "B"]
    node2idx = {"A": 0, "B": 1}
    df_tt = pd.DataFrame(
        {
            "timestamp": [
                "2026-05-18 00:00:00",  # t=0: A has valid 0.0 congestion & delay, free_flow=0 -> ff_ratio invalid only
                "2026-05-18 00:00:00",  # t=0: B has NaN congestion_ratio while delay=5.0 is valid
                "2026-05-18 00:15:00",  # t=1: only A present; B has NO row -> all B features valid=False (zero-fill)
            ],
            "src_name": ["A", "B", "A"],
            "dst_name": ["B", "A", "B"],
            "congestion_ratio": [0.0, float("nan"), 1.2],
            "traffic_delay_s": [0.0, 5.0, 10.0],
            "travel_time_s": [100.0, 105.0, 120.0],
            "free_flow_time_s": [0.0, 100.0, 100.0],
        }
    )

    X, X_valid, _, _, _ = build_graph.build_node_features_tomtom(
        df_tt, node2idx, nodes, return_valid=True
    )
    assert X.shape == (2, 2, 4)
    assert X_valid.shape == (2, 2, 4)
    assert X_valid.dtype == bool

    # t=0, node A: observed zeros at f=0,1 and travel_time=100 at f=2 are valid; ff_ratio invalid (ff=0)
    assert X[0, 0, 0] == 0.0 and X_valid[0, 0, 0] is np.bool_(True)
    assert X[0, 0, 1] == 0.0 and X_valid[0, 0, 1] is np.bool_(True)
    assert X[0, 0, 2] == 100.0 and X_valid[0, 0, 2] is np.bool_(True)
    assert X_valid[0, 0, 3] is np.bool_(False)

    # t=0, node B: NaN congestion_ratio only marks f=0 invalid; f=1,2,3 remain valid!
    assert X[0, 1, 0] == 0.0 and X_valid[0, 1, 0] is np.bool_(False)
    assert X[0, 1, 1] == 5.0 and X_valid[0, 1, 1] is np.bool_(True)
    assert abs(X[0, 1, 3] - 1.05) < 1e-6 and X_valid[0, 1, 3] is np.bool_(True)

    # t=1, node B: completely missing row -> numeric 0.0 fill and all features False
    assert np.all(X[1, 1, :] == 0.0)
    assert not np.any(X_valid[1, 1, :])


def test_osrm_proxy_builder_records_per_hour_node_validity():
    """Unobserved (node, hour) zero-fills stay valid=False; observed 0 distance/positive duration stays valid=True."""
    nodes = ["A", "B"]
    node2idx = {"A": 0, "B": 1}
    df_osrm = pd.DataFrame(
        {
            "timestamp": ["2026-05-18 05:00:00", "2026-05-18 05:00:00"],
            "origin": ["A", "B"],
            "destination": ["B", "A"],
            "distance_m": [0.0, 1000.0],
            "duration_s": [60.0, 0.0],  # A: valid 0.0 km/h; B: duration=0 invalid
        }
    )
    X, X_valid, _, _, _ = build_graph.build_node_features_osrm_proxy(
        df_osrm, node2idx, nodes, return_valid=True
    )
    assert X.shape == (24, 2, 1)
    assert X_valid.shape == (24, 2, 1)
    # hour 5 node A observed 0.0 km/h -> True
    assert X[5, 0, 0] == 0.0 and X_valid[5, 0, 0] is np.bool_(True)
    # hour 5 node B invalid duration -> False
    assert X[5, 1, 0] == 0.0 and X_valid[5, 1, 0] is np.bool_(False)
    # hour 6 missing completely -> False (never all-true!)
    assert not np.any(X_valid[6])


def test_create_samples_target_feature_and_mask_alignment():
    """create_samples builds Y & Y_valid from target_feature != 0 and aligns X_valid with unflatten order."""
    T, N, F, t_in, t_out, target_ch = 8, 2, 3, 3, 2, 1
    X = np.zeros((T, N, F), dtype=np.float32)
    X_valid = np.zeros((T, N, F), dtype=bool)
    for t in range(T):
        for n in range(N):
            X[t, n, 0] = 900.0 + t * 10 + n
            X[t, n, 1] = float(t * 10 + n)
            X[t, n, 2] = -1.0
            X_valid[t, n, 0] = True
            X_valid[t, n, 1] = (t != 4 or n != 1)
            X_valid[t, n, 2] = (t % 2 == 0)

    # Set an observed exact 0.0 at (t=0, n=0, target_ch=1) with True, while (t=4, n=1, target_ch=1) is invalid fill
    X[0, 0, 1] = 0.0
    X[4, 1, 1] = 0.0
    hours = [h % 24 for h in range(T)]
    times = [build_graph.time_label_of(h) for h in hours]
    dows = [0] * T

    X_w, Y_w, _, _, _, _, Xv_w, Yv_w = build_graph.create_samples(
        X, times, hours, dows, t_in, t_out,
        target_feature=target_ch, X_valid=X_valid, return_valid=True,
    )
    S = T - t_in - t_out + 1
    assert X_w.shape == (S, N, t_in * F)
    assert Xv_w.shape == (S, N, t_in, F)
    assert Y_w.shape == (S, N, t_out)
    assert Yv_w.shape == (S, N, t_out)

    import torch
    from utils.history import unflatten_history

    X_unflat = unflatten_history(torch.from_numpy(X_w), {"T_in": t_in, "F": F}).numpy()
    for s in range(S):
        for ti in range(t_in):
            for n in range(N):
                for f in range(F):
                    assert X_unflat[s, n, ti, f] == X[s + ti, n, f]
                    assert Xv_w[s, n, ti, f] == X_valid[s + ti, n, f]
        for h in range(t_out):
            for n in range(N):
                assert Y_w[s, n, h] == X[s + t_in + h, n, target_ch]
                assert Yv_w[s, n, h] == X_valid[s + t_in + h, n, target_ch]

    # Sample 0 has (t=0, n=0) valid 0.0; sample 1 has (t=4, n=1) at h=0 invalid False
    assert X_unflat[0, 0, 0, 1] == 0.0 and Xv_w[0, 0, 0, 1] is np.bool_(True)
    assert Y_w[1, 1, 0] == 0.0 and Yv_w[1, 1, 0] is np.bool_(False)


def test_build_graph_cli_non_zero_target_and_sparse_validity(tmp_path):
    """End-to-end CLI build writes X_valid, Y_valid, and Y from --target-feature 1 into tmp_path."""
    import torch

    osrm_csv = tmp_path / "osrm.csv"
    zone_csv = tmp_path / "zones.csv"
    traffic_csv = tmp_path / "traffic.csv"
    out_dir = tmp_path / "built_target1"

    pd.DataFrame(
        {
            "origin": ["A", "B"],
            "destination": ["B", "A"],
            "distance_m": [1000.0, 1000.0],
            "duration_s": [100.0, 100.0],
        }
    ).to_csv(osrm_csv, index=False)

    zone_df = pd.DataFrame(
        {c: [1 if c == "commercial" else 0, 1 if c == "residential" else 0] for c in build_graph.ZONE_TYPES},
        index=["A", "B"],
    )
    zone_df.index.name = "node"
    zone_df.to_csv(zone_csv)

    # 6 regular 60m timestamps; node B is missing completely at t=3 (zero-fill, Y_valid=False),
    # while node A has valid measured traffic_delay_s=0.0 at t=3 (Y_valid=True)!
    rows = []
    for t in range(6):
        ts = f"2026-05-18 0{t}:00:00"
        rows.append(
            {
                "timestamp": ts,
                "src_name": "A",
                "dst_name": "B",
                "congestion_ratio": 1.0,
                "traffic_delay_s": 0.0 if t == 3 else float(10 + t),
                "travel_time_s": 100.0,
                "free_flow_time_s": 100.0,
            }
        )
        if t != 3:
            rows.append(
                {
                    "timestamp": ts,
                    "src_name": "B",
                    "dst_name": "A",
                    "congestion_ratio": 1.0,
                    "traffic_delay_s": float(20 + t),
                    "travel_time_s": 100.0,
                    "free_flow_time_s": 100.0,
                }
            )
    pd.DataFrame(rows).to_csv(traffic_csv, index=False)

    subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "scripts/build_graph.py"),
            "--osrm-path",
            str(osrm_csv),
            "--zone-path",
            str(zone_csv),
            "--traffic-path",
            str(traffic_csv),
            "--out-dir",
            str(out_dir),
            "--t_in",
            "2",
            "--t_out",
            "2",
            "--target-feature",
            "1",
        ],
        check=True,
        cwd=ROOT,
    )

    meta = json.loads((out_dir / "meta.json").read_text())
    ds = torch.load(out_dir / "graph_dataset.pt", weights_only=False)
    assert meta["target_feature"] == 1
    assert meta["target_name"] == "traffic_delay_s"
    assert meta["target_unit"] == "s"
    assert meta["interval_min"] == 60
    assert meta["validity_schema_version"] == "v1"
    assert ds["X_valid"].shape == (3, 2, 2, 4)
    assert ds["Y_valid"].shape == (3, 2, 2)
    # Sample s=1 covers targets t=3 (h=0) and t=4 (h=1):
    # node A at t=3 has valid 0.0 delay; node B at t=3 is missing zero-fill (valid=False)!
    assert ds["Y"][1, 0, 0].item() == 0.0 and bool(ds["Y_valid"][1, 0, 0].item()) is True
    assert ds["Y"][1, 1, 0].item() == 0.0 and bool(ds["Y_valid"][1, 1, 0].item()) is False
    assert ds["Y"][1, 1, 1].item() == 24.0 and bool(ds["Y_valid"][1, 1, 1].item()) is True
