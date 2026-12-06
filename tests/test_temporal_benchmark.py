"""Tests for the explicit-time benchmark model/data contract and baseline correctness."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.baselines import GCNGRUBaseline, LSTMBaseline, STGCNBaseline
from scripts.eval_non_iid import train_on_partition, train_one_epoch_masked
from scripts.run_multi_seed import run_once as multiseed_run_once
from scripts.train import ABLATION_VARIANTS, build_model, run_experiment as train_run_experiment
from utils.eval_protocol import compute_metrics
from utils.history import (
    ONE_DAY_SECONDS,
    BaselineForecastContext,
    HistoricalLabelStore,
    apply_history_input_mask,
    build_baseline_context,
    compute_causal_train_means,
    evaluate_naive_baseline,
    extract_dataset_timestamps,
    fit_masked_normalizers,
    mean_by_node_forecast,
    naive_forecast,
    persistence_forecast,
    predict_naive_baseline,
    resolve_dataset_contract,
    resolve_dataset_metadata,
    seasonal_naive_forecast,
    slice_causal_timestamps,
    unflatten_history,
)


META = {
    "N": 4,
    "K": 3,
    "F": 2,
    "T_in": 5,
    "T_out": 2,
    "interval_min": 15,
    "feature_names": ["congestion_ratio", "traffic_delay_s"],
    "target_feature": 0,
    "target_name": "congestion_ratio",
    "target_unit": "ratio",
    "zone_types": ["commercial", "residential", "industrial"],
    "is_regular_grid": True,
}


def _make_grid_timestamps(total_samples: int, t_in: int, interval_min: int, start_epoch_s: int = 1_700_000_000) -> list[int]:
    """Origin timestamps (step t_in + s) on an exact regular grid."""
    step_s = interval_min * 60
    return [start_epoch_s + (t_in + s) * step_s for s in range(total_samples)]


def _make_window_timestamps(
    total_samples: int, t_in: int, t_out: int, interval_min: int, start_epoch_s: int = 1_700_000_000
) -> dict[str, torch.Tensor]:
    """Explicit snapshot, input-window, forecast_as_of (= first target), and target timestamps."""
    step_s = interval_min * 60
    total_snaps = total_samples + t_in + t_out - 1
    snaps = [start_epoch_s + k * step_s for k in range(total_snaps)]
    in_ts = [snaps[s : s + t_in] for s in range(total_samples)]
    as_of = [snaps[s + t_in] for s in range(total_samples)]
    tgt_ts = [snaps[s + t_in : s + t_in + t_out] for s in range(total_samples)]
    return {
        "snapshot_timestamps_utc_s": torch.tensor(snaps, dtype=torch.long),
        "input_timestamps": torch.tensor(in_ts, dtype=torch.long),
        "forecast_as_of": torch.tensor(as_of, dtype=torch.long),
        "target_timestamps": torch.tensor(tgt_ts, dtype=torch.long),
    }


def _ctx_from_grid(
    *,
    X_raw: torch.Tensor,
    Y_full: torch.Tensor,
    train_idx: list[int],
    eval_idx: list[int],
    meta: dict,
    M_x_valid: torch.Tensor,
    M_y_valid: torch.Tensor,
    origins: list[int],
    target_timestamps: list[list[int]] | None = None,
    M_x_access: torch.Tensor | None = None,
    M_train_access: torch.Tensor | None = None,
    M_history_access: torch.Tensor | None = None,
    history_policy: str = "train_only",
):
    """Test helper slicing explicit input/target/cutoff timestamps into build_baseline_context."""
    S, T_in, T_out = X_raw.shape[0], int(meta["T_in"]), int(meta["T_out"])
    step_s = int(meta["interval_min"]) * 60
    in_ts = [[int(origins[s]) - (T_in - k) * step_s for k in range(T_in)] for s in range(S)]
    tgt_ts = (
        target_timestamps
        if target_timestamps is not None
        else [[int(origins[s]) + h * step_s for h in range(T_out)] for s in range(S)]
    )
    kwargs = dict(
        X_eval_raw=X_raw[eval_idx],
        X_input_timestamps=[in_ts[i] for i in eval_idx],
        Y_train_raw=Y_full[train_idx],
        train_target_timestamps=[tgt_ts[i] for i in train_idx],
        forecast_as_of=[origins[i] for i in eval_idx],
        eval_target_timestamps=[tgt_ts[i] for i in eval_idx],
        meta=meta,
        M_x_valid=M_x_valid[eval_idx],
        M_y_valid=M_y_valid[train_idx],
        M_x_access=M_x_access[eval_idx] if M_x_access is not None else None,
        M_train_access=M_train_access[train_idx] if M_train_access is not None else None,
        history_policy=history_policy,
    )
    if history_policy == "train_only":
        if M_history_access is not None:
            kwargs["M_history_access"] = M_history_access[train_idx]
    elif M_history_access is not None:
        eff_h = M_history_access.detach().cpu() & M_y_valid.detach().cpu()
        kwargs["Y_history"] = torch.where(eff_h, Y_full.detach().cpu().float(), torch.tensor(float("nan")))
        kwargs["history_target_timestamps"] = tgt_ts
        kwargs["M_history_access"] = eff_h
    return build_baseline_context(**kwargs)


def test_unflatten_and_real_temporal_models_have_expected_shape():
    flat = torch.randn(7, 4, 10)
    X = unflatten_history(flat, META)
    assert X.shape == (7, 4, 5, 2)
    Z, A, time = torch.ones(4, 3), torch.eye(4), torch.zeros(7, dtype=torch.long)
    models = [
        LSTMBaseline(4, 2, 2),
        GCNGRUBaseline(4, 2, 2),
        STGCNBaseline(4, 10, 2, T_in=5, F_dim=2),
        build_model("zone_full", META),
    ]
    for model in models:
        assert model(X, Z, time, A).shape == (7, 4, 2)


def test_input_mask_hides_history_and_adds_availability_flag():
    X = torch.ones(2, 3, 3, 2)
    M = torch.tensor([[True, False, True], [False, True, True]])
    masked, info = apply_history_input_mask(X, M, strategy="flag")
    assert masked.shape == (2, 3, 3, 3)
    assert torch.all(masked[0, 1, :, :2] == 0)
    assert torch.all(masked[0, 1, :, 2] == 0)
    assert torch.all(masked[0, 0, :, 2] == 1)
    assert abs(info["masked_fraction"] - 2 / 6) < 1e-6


def test_masked_normalizer_does_not_use_hidden_or_nan_values():
    X = torch.zeros(3, 2, 2, 1)
    X[:, 1] = 10_000
    X[0, 1, 0, 0] = float("nan")
    Y = torch.zeros(3, 2, 2)
    Y[:, 1] = float("nan")
    Y[0, 1, 0] = 5_000.0
    M = torch.tensor([[True, False], [True, False], [True, False]])
    x_norm, y_norm, _, _ = fit_masked_normalizers(X, Y, [0, 1, 2], M)
    assert x_norm.mean.item() == 0
    assert torch.allclose(y_norm.mean, torch.zeros(2))


def test_masked_normalizers_support_independent_x_and_y_masks():
    X = torch.tensor([
        [[[1.0], [1.0]], [[999.0], [999.0]]],
        [[[3.0], [3.0]], [[999.0], [999.0]]],
    ])
    Y = torch.tensor([
        [[10.0, 20.0], [10.0, 20.0]],
        [[30.0, 40.0], [9999.0, float("nan")]],
    ])
    x_mask = torch.tensor([[[True], [False]], [[True], [False]]]).expand(2, 2, 2)
    y_mask = torch.tensor([[[True, True], [True, True]], [[True, True], [False, False]]])
    x_norm, y_norm, _, _ = fit_masked_normalizers(X, Y, [0, 1], mask=None, x_valid=x_mask, y_valid=y_mask)
    assert abs(x_norm.mean.item() - 2.0) < 1e-6
    # Valid Y h=0: [10, 10, 30] -> mean 50/3; h=1: [20, 20, 40] -> mean 80/3
    assert torch.allclose(y_norm.mean, torch.tensor([50.0 / 3.0, 80.0 / 3.0]), atol=1e-5)


def test_train_one_epoch_masked_ignores_hidden_nan_and_handles_empty_batch():
    """Masked Huber loss selects valid elements before loss calculation (no NaN * 0) and skips empty denom."""
    torch.manual_seed(0)
    model = build_model("gcn_gru", META)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    A = torch.eye(META["N"])
    Z = torch.ones(META["N"], META["K"])
    X_b = torch.ones(2, META["N"], META["T_in"], META["F"])
    T_b = torch.zeros(2, dtype=torch.long)

    # Batch with hidden NaN labels -> must remain finite and leave hidden weights uncorrupted
    Y_b = torch.ones(2, META["N"], META["T_out"])
    Y_b[:, 0, :] = float("nan")
    M_y = torch.ones(2, META["N"], META["T_out"], dtype=torch.bool)
    M_y[:, 0, :] = False
    loader_partial = [(X_b, Y_b, T_b, M_y)]
    stats = train_one_epoch_masked(model, loader_partial, opt, A, Z, "cpu", lambda_cos=0.0)
    assert math.isfinite(stats["huber"])
    assert math.isfinite(stats["loss"])

    # Empty observation mask (denom == 0) must NOT fall back to huber_elementwise.mean() over NaN/hidden labels!
    before = {k: v.clone() for k, v in model.state_dict().items()}
    M_empty = torch.zeros(2, META["N"], META["T_out"], dtype=torch.bool)
    Y_poison = torch.full((2, META["N"], META["T_out"]), float("nan"))
    stats_empty = train_one_epoch_masked(model, [(X_b, Y_poison, T_b, M_empty)], opt, A, Z, "cpu", lambda_cos=0.0)
    assert math.isfinite(stats_empty["loss"])
    for k, v in model.state_dict().items():
        assert torch.equal(before[k], v)


# ══════════════════════════════════════════════════════════════════════════════
# 1. HAND CALCULATION, RAW UNITS, TARGET FEATURE & NORMALIZATION INVARIANCE (LOI 2)
# ══════════════════════════════════════════════════════════════════════════════
def test_persistence_raw_unit_hand_calculation_and_norm_invariance():
    """
    1 forecast, 1 node, 2 horizons, target feature at channel 1 (channel 0 = sentinel 9999).
    Input target last = 2.0, eval target = [3.0, 4.0].
    Persistence -> [2.0, 2.0], MAE = 1.5, RMSE = sqrt(2.5), invariant to normalized copy.
    """
    meta = {
        "N": 1, "K": 1, "F": 2, "T_in": 3, "T_out": 2, "interval_min": 60,
        "feature_names": ["sentinel_ch0", "speed_kmh"],
        "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
        "is_regular_grid": True,
    }
    X_raw = torch.tensor([
        [[[9999.0, 0.5], [9999.0, 1.0], [9999.0, 1.5]]],
        [[[9999.0, 1.0], [9999.0, 1.5], [9999.0, 2.0]]],
    ], dtype=torch.float32)  # (S=2, N=1, T_in=3, F=2)
    Y_eval = torch.tensor([[[3.0, 4.0]]], dtype=torch.float32)  # raw unit target
    ts_w = _make_window_timestamps(2, 3, 2, 60)

    M_x_valid = torch.ones_like(X_raw, dtype=torch.bool)
    Y_train_raw = torch.tensor([[[1.5, 1.5]]])
    M_y_valid = torch.ones_like(Y_train_raw, dtype=torch.bool)
    ctx = build_baseline_context(
        X_eval_raw=X_raw[1:2],
        X_input_timestamps=ts_w["input_timestamps"][1:2],
        Y_train_raw=Y_train_raw,
        train_target_timestamps=ts_w["target_timestamps"][0:1],
        forecast_as_of=ts_w["forecast_as_of"][1:2],
        eval_target_timestamps=ts_w["target_timestamps"][1:2],
        meta=meta,
        M_x_valid=M_x_valid[1:2],
        M_y_valid=M_y_valid,
    )
    # Even if another pipeline branch normalizes X separately, baseline only receives X_raw
    X_norm_other_branch = (X_raw - 10.0) / 0.5
    assert not torch.allclose(X_norm_other_branch, X_raw)

    pred, stats = naive_forecast("persistence", ctx, return_stats=True)
    assert pred.shape == (1, 1, 2)
    assert torch.allclose(pred, torch.tensor([[[2.0, 2.0]]]))
    assert stats["counts"]["persistence_input"] == 2

    m = compute_metrics(pred, Y_eval, valid_mask=torch.ones_like(Y_eval, dtype=torch.bool), mape_eps=meta.get("mape_eps", 1.0))
    assert abs(m["MAE"] - 1.5) < 1e-6
    assert abs(m["RMSE"] - math.sqrt(2.5)) < 1e-6


def test_metadata_and_shape_validation_rejects_missing_or_mismatched_fields():
    X = torch.ones(2, 2, 3, 2)
    Y = torch.ones(2, 2, 2)
    ts_w = _make_window_timestamps(2, 3, 2, 60)
    M_xv = torch.ones_like(X, dtype=torch.bool)
    M_yv = torch.ones_like(Y, dtype=torch.bool)
    base_meta = {
        "N": 2, "K": 1, "F": 2, "T_in": 3, "T_out": 2, "interval_min": 60,
        "feature_names": ["f0", "f1"], "target_feature": 1, "target_name": "f1", "target_unit": "km/h",
    }

    # Missing target_feature or target_unit -> fail loudly (do NOT hardcode channel 0)
    for bad_key in ("target_feature", "target_name", "target_unit", "interval_min"):
        bad = dict(base_meta)
        bad.pop(bad_key)
        with pytest.raises(ValueError):
            build_baseline_context(
                X_eval_raw=X[1:2], X_input_timestamps=ts_w["input_timestamps"][1:2],
                Y_train_raw=Y[0:1], train_target_timestamps=ts_w["target_timestamps"][0:1],
                forecast_as_of=ts_w["forecast_as_of"][1:2], eval_target_timestamps=ts_w["target_timestamps"][1:2],
                meta=bad, M_x_valid=M_xv[1:2], M_y_valid=M_yv[0:1],
            )

    # Target feature out of range or mismatched target_name
    bad_idx = dict(base_meta, target_feature=5)
    with pytest.raises(ValueError):
        build_baseline_context(
            X_eval_raw=X[1:2], X_input_timestamps=ts_w["input_timestamps"][1:2],
            Y_train_raw=Y[0:1], train_target_timestamps=ts_w["target_timestamps"][0:1],
            forecast_as_of=ts_w["forecast_as_of"][1:2], eval_target_timestamps=ts_w["target_timestamps"][1:2],
            meta=bad_idx, M_x_valid=M_xv[1:2], M_y_valid=M_yv[0:1],
        )

    bad_name = dict(base_meta, target_name="f0")
    with pytest.raises(ValueError):
        build_baseline_context(
            X_eval_raw=X[1:2], X_input_timestamps=ts_w["input_timestamps"][1:2],
            Y_train_raw=Y[0:1], train_target_timestamps=ts_w["target_timestamps"][0:1],
            forecast_as_of=ts_w["forecast_as_of"][1:2], eval_target_timestamps=ts_w["target_timestamps"][1:2],
            meta=bad_name, M_x_valid=M_xv[1:2], M_y_valid=M_yv[0:1],
        )

    # Extra flag channel (F+1) mistakenly passed to baseline X_eval_raw -> fail loudly
    X_flagged = torch.ones(2, 2, 3, 3)
    with pytest.raises(ValueError):
        build_baseline_context(
            X_eval_raw=X_flagged[1:2], X_input_timestamps=ts_w["input_timestamps"][1:2],
            Y_train_raw=Y[0:1], train_target_timestamps=ts_w["target_timestamps"][0:1],
            forecast_as_of=ts_w["forecast_as_of"][1:2], eval_target_timestamps=ts_w["target_timestamps"][1:2],
            meta=base_meta, M_x_valid=torch.ones_like(X_flagged[1:2], dtype=torch.bool), M_y_valid=M_yv[0:1],
        )

    # Cadence not dividing 1440 for seasonal_naive (persistence succeeds cleanly; seasonal_naive rejects!)
    bad_cad = dict(base_meta, interval_min=7)
    ts_bad_cad = _make_window_timestamps(2, 3, 2, 7)
    ctx_bad_cad = build_baseline_context(
        X_eval_raw=X[1:2], X_input_timestamps=ts_bad_cad["input_timestamps"][1:2],
        Y_train_raw=Y[0:1], train_target_timestamps=ts_bad_cad["target_timestamps"][0:1],
        forecast_as_of=ts_bad_cad["forecast_as_of"][1:2], eval_target_timestamps=ts_bad_cad["target_timestamps"][1:2],
        meta=bad_cad, M_x_valid=M_xv[1:2], M_y_valid=M_yv[0:1],
    )
    assert torch.allclose(naive_forecast("persistence", ctx_bad_cad), torch.ones(1, 2, 2))
    with pytest.raises(ValueError, match="1440"):
        naive_forecast("seasonal_naive", ctx_bad_cad)

    # Duplicate horizon timestamps -> fail loudly
    dup_targets = [[ts_w["target_timestamps"][1][0].item(), ts_w["target_timestamps"][1][0].item()]]
    with pytest.raises(ValueError):
        build_baseline_context(
            X_eval_raw=X[1:2], X_input_timestamps=ts_w["input_timestamps"][1:2],
            Y_train_raw=Y[0:1], train_target_timestamps=ts_w["target_timestamps"][0:1],
            forecast_as_of=ts_w["forecast_as_of"][1:2], eval_target_timestamps=dup_targets,
            meta=base_meta, M_x_valid=M_xv[1:2], M_y_valid=M_yv[0:1],
        )

    # Unidentified legacy metadata missing interval_min and manifest -> fail loudly (never guess 15)
    unverified_legacy = {"N": 2, "K": 1, "F": 4, "T_in": 3, "T_out": 2, "feature_names": ["congestion_ratio", "b", "c", "d"], "has_tomtom": True}
    with pytest.raises(ValueError):
        resolve_dataset_metadata(unverified_legacy)

    # Dataset missing X_valid/Y_valid without full-coverage manifest MUST fail loudly even with finite values & has_traffic=True
    unverified_ds = {"X": torch.ones(2, 2, 3 * 2), "Y": torch.ones(2, 2, 2), "A": torch.eye(2), "Z": torch.ones(2, 1)}
    with pytest.raises(ValueError):
        resolve_dataset_contract(unverified_ds, dict(base_meta, data_source="synthetic", has_traffic=True, S=2))


# ══════════════════════════════════════════════════════════════════════════════
# 2. INPUT VALIDITY, MEAN INVARIANCE, FALLBACK CHAIN, SEASONAL CAUSALITY (LOI 3)
# ══════════════════════════════════════════════════════════════════════════════
def test_persistence_input_validity_ignores_zero_sentinel_nan_and_falls_back():
    """Sentinel/zero-fill/NaN where M_x=False is ignored; scans back to valid obs, else train mean -> global mean."""
    meta = {
        "N": 3, "K": 1, "F": 2, "T_in": 3, "T_out": 2, "interval_min": 60,
        "feature_names": ["mask_sentinel", "target_val"],
        "target_feature": 1, "target_name": "target_val", "target_unit": "ratio",
    }
    # Sample 0 is train, sample 1 is eval
    X = torch.tensor([
        [[[0.0, 5.0], [0.0, 5.0], [0.0, 5.0]],
         [[0.0, 6.0], [0.0, 6.0], [0.0, 6.0]],
         [[0.0, 7.0], [0.0, 7.0], [0.0, 7.0]]],
        # Eval sample:
        # node 0: t=0 invalid sentinel, t=1 valid 11.0, t=2 invalid NaN -> must pick 11.0
        # node 1: all invalid (zero/NaN/sentinel) -> falls back to node 1 train mean = 20.0
        # node 2: all invalid AND node 2 has 0 train labels -> falls back to global train mean = (10*2 + 20*2)/4 = 15.0
        [[[1.0, 999.0], [1.0, 11.0], [0.0, float("nan")]],
         [[0.0, 0.0], [0.0, float("nan")], [0.0, -999.0]],
         [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]],
    ], dtype=torch.float32)
    M_x = torch.tensor([
        [[True, True, True], [True, True, True], [True, True, True]],
        [[False, True, False], [False, False, False], [False, False, False]],
    ])
    Y_train_full = torch.tensor([[[10.0, 10.0], [20.0, 20.0], [1e6, float("nan")]]], dtype=torch.float32)
    M_train_y = torch.tensor([[[True, True], [True, True], [False, False]]])
    ts_p = _make_window_timestamps(2, 3, 2, 60)

    pred, stats = persistence_forecast(
        X[1:2], M_x[1:2],
        X_input_timestamps=ts_p["input_timestamps"][1:2],
        Y_train_raw=Y_train_full,
        M_train_y=M_train_y,
        train_target_timestamps=ts_p["target_timestamps"][0:1],
        forecast_as_of=ts_p["forecast_as_of"][1:2],
        t_out=2, target_feature=1,
        return_stats=True,
    )
    assert torch.allclose(pred, torch.tensor([[[11.0, 11.0], [20.0, 20.0], [15.0, 15.0]]]))
    assert stats["counts"]["persistence_input"] == 2
    assert stats["counts"]["node_train_mean"] == 2
    assert stats["counts"]["global_train_mean"] == 2

    # Same via unified naive_forecast context
    M_train_all = torch.zeros(2, 3, 2, dtype=torch.bool)
    M_train_all[0] = M_train_y[0]
    Y_full = torch.cat([Y_train_full, torch.full((1, 3, 2), float("nan"))], dim=0)
    M_y_valid = M_train_all.clone()
    ctx = _ctx_from_grid(
        X_raw=X, Y_full=Y_full, train_idx=[0], eval_idx=[1], meta=meta,
        M_x_valid=M_x, M_y_valid=M_y_valid,
        origins=ts_p["forecast_as_of"].tolist(), M_train_access=M_train_all, history_policy="train_only",
    )
    pred_api = naive_forecast("persistence", ctx)
    assert torch.allclose(pred_api, pred)

    # Feature-level missingness: channel 0 missing MUST NOT mark target channel 1 invalid!
    M_x_feat = torch.ones((2, 3, 3, 2), dtype=torch.bool)
    M_x_feat[1, :, :, 0] = False  # distractor channel 0 invalid on all eval steps
    M_x_feat[1, 0, 0, 1] = False
    M_x_feat[1, 0, 2, 1] = False  # node 0 target ch 1 valid ONLY at t=1 (11.0)
    M_x_feat[1, 1, :, 1] = False
    M_x_feat[1, 2, :, 1] = False
    ctx_feat = _ctx_from_grid(
        X_raw=X, Y_full=Y_full, train_idx=[0], eval_idx=[1], meta=meta,
        M_x_valid=M_x_feat, M_y_valid=M_y_valid,
        origins=ts_p["forecast_as_of"].tolist(), M_train_access=M_train_all, history_policy="train_only",
    )
    assert torch.allclose(naive_forecast("persistence", ctx_feat), pred)


def test_mean_by_node_hidden_and_future_label_invariance_and_fallback():
    """Changing hidden train labels or future/val targets to 1e6 or NaN leaves prediction identical; zero train labels use global mean."""
    meta = {
        "N": 3, "K": 1, "F": 1, "T_in": 2, "T_out": 2, "interval_min": 60,
        "feature_names": ["congestion_ratio"], "target_feature": 0, "target_name": "congestion_ratio", "target_unit": "ratio",
    }
    X = torch.ones(4, 3, 2, 1)
    Y = torch.tensor([
        [[2.0, 4.0], [6.0, 8.0], [100.0, 100.0]],
        [[4.0, 6.0], [10.0, 12.0], [200.0, 200.0]],
        [[99.0, 99.0], [99.0, 99.0], [99.0, 99.0]],
        [[50.0, 60.0], [70.0, 80.0], [90.0, 100.0]],
    ], dtype=torch.float32)
    M_train_y = torch.zeros(4, 3, 2, dtype=torch.bool)
    M_train_y[0, 0] = torch.tensor([True, True])     # node 0 valid: 2, 4, 4, 6 -> mean = 4.0
    M_train_y[1, 0] = torch.tensor([True, True])
    M_train_y[0, 1] = torch.tensor([True, False])    # node 1 valid: ONLY 6.0 (10.0, 8.0, 12.0 hidden) -> mean = 6.0
    # node 2 has NO valid train labels -> falls back to global train scalar mean = (2+4+4+6+6)/5 = 4.4
    origins = _make_grid_timestamps(4, 2, 60)
    M_x_valid = torch.ones_like(X, dtype=torch.bool)
    M_y_valid = torch.ones_like(Y, dtype=torch.bool)

    ctx1 = _ctx_from_grid(
        X_raw=X, Y_full=Y, train_idx=[0, 1], eval_idx=[3], meta=meta,
        M_x_valid=M_x_valid, M_y_valid=M_y_valid,
        origins=origins, M_train_access=M_train_y, history_policy="train_only",
    )
    pred1 = naive_forecast("mean_by_node", ctx1)
    expected = torch.tensor([[[4.0, 4.0], [6.0, 6.0], [4.4, 4.4]]])
    assert torch.allclose(pred1, expected, atol=1e-5)

    # Perturb hidden train labels AND val/test labels with 1e6 and NaN
    Y_mod = Y.clone()
    Y_mod[0, 1, 1] = 1e6
    Y_mod[1, 1, :] = float("nan")
    Y_mod[:2, 2, :] = 1e6
    Y_mod[2:, :, :] = float("nan")

    ctx2 = _ctx_from_grid(
        X_raw=X, Y_full=Y_mod, train_idx=[0, 1], eval_idx=[3], meta=meta,
        M_x_valid=M_x_valid, M_y_valid=M_y_valid,
        origins=origins, M_train_access=M_train_y, history_policy="train_only",
    )
    pred2 = naive_forecast("mean_by_node", ctx2)
    assert torch.equal(pred1, pred2)

    # If ALL train labels are masked invalid -> raise ValueError cleanly
    M_empty = torch.zeros_like(M_train_y)
    ctx_empty = _ctx_from_grid(
        X_raw=X, Y_full=Y, train_idx=[0, 1], eval_idx=[3], meta=meta,
        M_x_valid=M_x_valid, M_y_valid=M_y_valid,
        origins=origins, M_train_access=M_empty, history_policy="train_only",
    )
    with pytest.raises(ValueError):
        naive_forecast("mean_by_node", ctx_empty)


def test_seasonal_naive_lookup_fallback_partial_and_cadence_and_gaps():
    """
    Tests genuine seasonal prior-day lookup (not just fallback!), partial horizon fallback,
    60-min vs 15-min cadences, target feature != 0, and time gaps on timestamps.
    """
    # Cadence = 60 min -> L = 24 steps/day; use interval_min = 360 (L = 4) and interval_min = 60 (L = 24)
    # Test A: 60-min cadence, L = 24, T_out = 2, target_feature = 1
    T_in, T_out, interval_min = 2, 2, 60
    S = 28  # snapshot timeline T = S + T_in + T_out - 1 = 31
    meta = {
        "N": 2, "K": 1, "F": 2, "T_in": T_in, "T_out": T_out, "interval_min": interval_min,
        "feature_names": ["distractor", "speed_kmh"],
        "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
    }
    T_total = S + T_in + T_out - 1
    raw_timeline = torch.zeros((T_total, 2))
    # Snapshot indices for sample s=1 are ts = s + T_in + h = 3 (h=0), 4 (h=1)
    # Sample s=25 queries target ts = 27 (h=0) -> prior day = 27 - 24 = 3; ts = 28 (h=1) -> prior day = 4
    raw_timeline[3, 0] = 33.0
    raw_timeline[4, 0] = 44.0
    raw_timeline[3, 1] = 55.0
    raw_timeline[4, 1] = 8888.0  # hidden timestamp sentinel

    X = torch.full((S, 2, T_in, 2), 999.0)
    X[:, :, :, 1] = 10.0  # persistence value = 10.0
    Y = torch.stack([raw_timeline[s + T_in : s + T_in + T_out].T for s in range(S)], dim=0)

    origins = _make_grid_timestamps(S, T_in, interval_min)
    # Mask node 1 at snapshot timestamp 4 (origins[1] + 3600) across ALL windows covering that timestamp
    hidden_ts = origins[1] + 3600
    M_history_y = torch.ones((S, 2, T_out), dtype=torch.bool)
    for s in range(S):
        for h in range(T_out):
            if origins[s] + h * 3600 == hidden_ts:
                M_history_y[s, 1, h] = False

    # Evaluate sample 0 (no prior day -> fallback 10.0) and sample 25 (prior day = snapshots 3 & 4)
    M_xv_a = torch.ones_like(X, dtype=torch.bool)
    M_yv_a = torch.ones_like(Y, dtype=torch.bool)
    ctx = _ctx_from_grid(
        X_raw=X, Y_full=Y, train_idx=list(range(24)), eval_idx=[0, 25], meta=meta,
        M_x_valid=M_xv_a, M_y_valid=M_yv_a,
        origins=origins, M_history_access=M_history_y, history_policy="rolling_origin",
    )
    pred, stats = naive_forecast("seasonal_naive", ctx, return_stats=True)
    expected = torch.tensor([
        [[10.0, 10.0], [10.0, 10.0]],      # sample 0: prior day missing -> fallback persistence 10.0
        [[33.0, 44.0], [55.0, 10.0]],      # sample 25: node 0 both lookup; node 1 h=0 lookup, h=1 fallback 10.0!
    ])
    assert torch.allclose(pred, expected)
    assert stats["counts"]["seasonal_lookup"] == 3
    assert stats["counts"]["persistence_input"] == 5

    # Test B: Gap in timestamps! Shift origins[25:] by +3600s -> sample 25 queries snapshot 4 (base+4h) & snapshot 5 (base+5h),
    # NOT sample index 25 - 24 = 1 (which starts at snapshot 3)!
    raw_gap = torch.full((T_total, 2), 100.0)
    raw_gap[3, 0] = 11.0  # ts = base + 3h (sample 1, h=0)
    raw_gap[4, 0] = 22.0  # ts = base + 4h (sample 1, h=1 == origins_gap[25] - 24h)
    raw_gap[5, 0] = 33.0  # ts = base + 5h
    Y_gap = torch.stack([raw_gap[s + T_in : s + T_in + T_out].T for s in range(S)], dim=0)
    origins_gap = list(origins)
    for k in range(25, S):
        origins_gap[k] += 3600  # 1-hour gap before sample 25!
    # Supply explicit per-horizon target_timestamps consistent with the gap between sample 24 and 25
    step_s = interval_min * 60
    target_ts_gap = [[ori + h * step_s for h in range(T_out)] for ori in origins_gap]
    ctx_gap = _ctx_from_grid(
        X_raw=X, Y_full=Y_gap, train_idx=list(range(24)), eval_idx=[25], meta=meta,
        M_x_valid=M_xv_a, M_y_valid=torch.ones_like(Y_gap, dtype=torch.bool),
        origins=origins_gap, target_timestamps=target_ts_gap, history_policy="train_only",
    )
    pred_gap = naive_forecast("seasonal_naive", ctx_gap)
    # Must read ts=base+4h (22.0) and ts=base+5h (33.0), NOT sample index 25-24=1 (11.0, 22.0)!
    assert torch.allclose(pred_gap[0, 0], torch.tensor([22.0, 33.0]))


def test_seasonal_naive_causal_boundary_and_historical_permissions():
    """
    Causal boundary: with interval_min=360 (6h -> L=4 steps/day):
      - T_out = L = 4: all 4 steps have src_ts < forecast_origin -> all 4 can lookup prior day.
      - T_out = L + 1 = 5: step h=4 has src_ts == forecast_origin -> NOT strictly < origin -> MUST fallback!
    Historical permissions: perturbing hidden label does not change pred; perturbing permitted past does; perturbing future does not.
    """
    L = 4
    interval_min = 360  # 6h
    S = 10
    T_in = 2
    origins = _make_grid_timestamps(S, T_in, interval_min)

    for T_out in (L, L + 1):
        meta = {
            "N": 1, "K": 1, "F": 1, "T_in": T_in, "T_out": T_out, "interval_min": interval_min,
            "feature_names": ["congestion_ratio"], "target_feature": 0, "target_name": "congestion_ratio", "target_unit": "ratio",
        }
        T_total = S + T_in + T_out - 1
        raw_line = torch.full((T_total, 1), 777.0)
        # Eval sample s=5 has origin at snapshot 5 + T_in = 7.
        # Prior-day snapshots for s=5 are snapshots 3, 4, 5, 6 (strictly < 7); snapshot 7 == origin(5)!
        for k, snap in enumerate(range(3, 3 + L)):
            raw_line[snap, 0] = float(100 + k)
        X = torch.full((S, 1, T_in, 1), 9.0)  # persistence fallback = 9.0
        Y = torch.stack([raw_line[s + T_in : s + T_in + T_out].T for s in range(S)], dim=0)
        M_xv = torch.ones_like(X, dtype=torch.bool)
        M_yv = torch.ones_like(Y, dtype=torch.bool)

        # Opt-in rolling_origin REQUIRES explicit M_history_access; omitting it MUST fail loudly!
        with pytest.raises(ValueError, match="M_history_access"):
            _ctx_from_grid(
                X_raw=X, Y_full=Y, train_idx=[0, 1, 2], eval_idx=[5], meta=meta,
                M_x_valid=M_xv, M_y_valid=M_yv,
                origins=origins, history_policy="rolling_origin",
            )

        ctx = _ctx_from_grid(
            X_raw=X, Y_full=Y, train_idx=[0, 1, 2], eval_idx=[5], meta=meta,
            M_x_valid=M_xv, M_y_valid=M_yv,
            origins=origins, M_history_access=M_yv, history_policy="rolling_origin",
        )
        pred = naive_forecast("seasonal_naive", ctx)
        if T_out == L:
            assert torch.allclose(pred, torch.tensor([[[100.0, 101.0, 102.0, 103.0]]]))
        else:
            # Step h=4 maps to snapshot 7 == origin(5), so it MUST fall back to persistence (9.0), NEVER read 777.0!
            assert torch.allclose(pred, torch.tensor([[[100.0, 101.0, 102.0, 103.0, 9.0]]]))

            # Perturbing future Y[5:] leaves prediction completely unchanged
            Y_future_pert = Y.clone()
            Y_future_pert[5:, :, :] = 1e6
            ctx_fut = _ctx_from_grid(
                X_raw=X, Y_full=Y_future_pert, train_idx=[0, 1, 2], eval_idx=[5], meta=meta,
                M_x_valid=M_xv, M_y_valid=M_yv,
                origins=origins, M_history_access=M_yv, history_policy="rolling_origin",
            )
            assert torch.equal(pred, naive_forecast("seasonal_naive", ctx_fut))

    # HistoricalLabelStore security & controlled factory (Blocker 9.2)
    with pytest.raises(PermissionError):
        HistoricalLabelStore(interval_min=interval_min)
    with pytest.raises(TypeError):
        build_baseline_context(
            X_eval_raw=X[5:6], X_input_timestamps=[[origins[5] - 7200, origins[5] - 3600]],
            Y_train_raw=Y[:3], train_target_timestamps=[[origins[i] + h * interval_min * 60 for h in range(L + 1)] for i in range(3)],
            forecast_as_of=[origins[5]], eval_target_timestamps=[[origins[5] + h * interval_min * 60 for h in range(L + 1)]],
            meta=meta, M_x_valid=M_xv[5:6], M_y_valid=M_yv[:3],
            history_store="bypass",
        )

    store_verified = HistoricalLabelStore.from_canonical_observations(
        [origins[0], origins[1]],
        torch.tensor([[1.0], [999.0]]),
        valid_mask=torch.tensor([[True], [True]]),
        permitted_mask=torch.tensor([[True], [False]]),
        history_policy="rolling_origin",
        interval_min=interval_min,
    )
    assert store_verified.lookup(origins[0], 0, forecast_as_of=origins[2]) == (1.0, True)
    # Permitted=False before cutoff MUST NEVER be returned
    assert store_verified.lookup(origins[1], 0, forecast_as_of=origins[2])[1] is False
    # Causal cutoff guard
    assert store_verified.lookup(origins[0], 0, forecast_as_of=origins[0])[1] is False
    with pytest.raises(ValueError):
        HistoricalLabelStore.from_canonical_observations(
            [origins[0], origins[0]],
            torch.tensor([[3.0], [4.0]]),
            valid_mask=torch.ones((2, 1), dtype=torch.bool),
            permitted_mask=torch.ones((2, 1), dtype=torch.bool),
            history_policy="rolling_origin",
        )

    class _ForgedStore:
        _matrix_vals = None
        _by_node = {0: {origins[1]: 9999.0}}
        def lookup(self, target_ts, node_idx, *, forecast_as_of):
            return 9999.0, True

    with pytest.raises(PermissionError):
        seasonal_naive_forecast(
            history_store=_ForgedStore(),
            X_eval=torch.zeros(1, 1, 1, 1),
            M_x_eval=torch.ones(1, 1, 1, 1, dtype=torch.bool),
            X_input_timestamps=[[origins[4]]],
            Y_train_raw=torch.zeros(1, 1, 1),
            M_train_y=torch.ones(1, 1, 1, dtype=torch.bool),
            train_target_timestamps=[[origins[0]]],
            forecast_as_of=[origins[5]],
            eval_target_timestamps=[[origins[5]]],
            target_feature=0,
            t_out=1,
        )

    T_total4 = S + T_in + L - 1
    raw4 = torch.arange(T_total4, dtype=torch.float32).unsqueeze(-1)
    Y4 = torch.stack([raw4[s + T_in : s + T_in + L].T for s in range(S)], dim=0)
    M_hist = torch.ones((S, 1, L), dtype=torch.bool)
    ts_hidden = origins[1] + 2 * interval_min * 60
    for s in range(S):
        for h in range(L):
            if origins[s] + h * interval_min * 60 == ts_hidden:
                M_hist[s, 0, h] = False

    meta4 = {
        "N": 1, "K": 1, "F": 1, "T_in": T_in, "T_out": L, "interval_min": interval_min,
        "feature_names": ["congestion_ratio"], "target_feature": 0, "target_name": "congestion_ratio", "target_unit": "ratio",
    }
    X4 = torch.full((S, 1, T_in, 1), 9.0)
    M_xv4 = torch.ones_like(X4, dtype=torch.bool)
    M_yv4 = torch.ones_like(Y4, dtype=torch.bool)
    ctx_base = _ctx_from_grid(
        X_raw=X4, Y_full=Y4, train_idx=[0, 1], eval_idx=[5], meta=meta4,
        M_x_valid=M_xv4, M_y_valid=M_yv4,
        origins=origins, M_history_access=M_hist, history_policy="rolling_origin",
    )
    pred_base = naive_forecast("seasonal_naive", ctx_base)
    assert pred_base[0, 0, 2].item() == 9.0  # hidden step falls back

    # Perturb hidden timestamp across Y4 -> unchanged
    Y4_hid = Y4.clone()
    for s in range(S):
        for h in range(L):
            if origins[s] + h * interval_min * 60 == ts_hidden:
                Y4_hid[s, 0, h] = 1e6
    ctx_hid = _ctx_from_grid(
        X_raw=X4, Y_full=Y4_hid, train_idx=[0, 1], eval_idx=[5], meta=meta4,
        M_x_valid=M_xv4, M_y_valid=M_yv4,
        origins=origins, M_history_access=M_hist, history_policy="rolling_origin",
    )
    assert torch.equal(pred_base, naive_forecast("seasonal_naive", ctx_hid))

    # Perturb permitted past timestamp (origins[1] + 0) -> MUST update step 0!
    Y4_perm = Y4.clone()
    ts_perm = origins[1]
    for s in range(S):
        for h in range(L):
            if origins[s] + h * interval_min * 60 == ts_perm:
                Y4_perm[s, 0, h] = 42.5
    ctx_perm = _ctx_from_grid(
        X_raw=X4, Y_full=Y4_perm, train_idx=[0, 1], eval_idx=[5], meta=meta4,
        M_x_valid=M_xv4, M_y_valid=M_yv4,
        origins=origins, M_history_access=M_hist, history_policy="rolling_origin",
    )
    pred_perm = naive_forecast("seasonal_naive", ctx_perm)
    assert pred_perm[0, 0, 0].item() == 42.5


def test_mask_independence_for_baselines():
    """Toggling M_x, M_train_y, M_history_y, and history_policy only affects its intended consumer."""
    S, N, T_in, T_out, F, interval_min = 8, 2, 2, 2, 1, 720  # L=2 steps/day (12h)
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "interval_min": interval_min,
        "feature_names": ["congestion_ratio"], "target_feature": 0, "target_name": "congestion_ratio", "target_unit": "ratio",
    }
    origins = _make_grid_timestamps(S, T_in, interval_min)
    T_total = S + T_in + T_out - 1
    raw = torch.full((T_total, N), 7.0)
    # Train samples [0, 1] span snapshots 2..4 -> set 11, 13, 12 cleanly -> sample 0=(11,13), sample 1=(13,12) -> mean=(11+13+13+12)/4 = 12.25
    raw[2, :] = 11.0
    raw[3, :] = 13.0
    raw[4, :] = 13.0
    raw[5, :] = 11.0
    # Wait: sample 0 covers [2,3]=11,13 (mean 12); if train=[0,2] non-overlapping, snapshots [2,3] & [4,5]:
    raw[4, :] = 13.0
    raw[5, :] = 11.0
    # Eval sample 6 starts at origin snapshot 6+2=8, queries prior day snapshots 6, 7
    raw[6, :] = 20.0
    raw[7, :] = 22.0
    X = torch.full((S, N, T_in, F), 3.0)
    Y = torch.stack([raw[s + T_in : s + T_in + T_out].T for s in range(S)], dim=0)

    M_xv_full = torch.ones_like(X, dtype=torch.bool)
    M_yv_full = torch.ones_like(Y, dtype=torch.bool)
    M_hist_explicit = torch.ones_like(Y, dtype=torch.bool)

    # Explicit opt-in rolling_origin with explicit M_history_access allows prior day snapshots 6, 7
    ctx_full = _ctx_from_grid(
        X_raw=X, Y_full=Y, train_idx=[0, 2], eval_idx=[6], meta=meta,
        M_x_valid=M_xv_full, M_y_valid=M_yv_full,
        origins=origins, M_history_access=M_hist_explicit, history_policy="rolling_origin",
    )
    assert torch.allclose(naive_forecast("persistence", ctx_full), torch.full((1, N, T_out), 3.0))
    assert torch.allclose(naive_forecast("mean_by_node", ctx_full), torch.full((1, N, T_out), 12.0))
    assert torch.allclose(naive_forecast("seasonal_naive", ctx_full)[0, 0], torch.tensor([20.0, 22.0]))

    # Under default train_only policy, prior day (snapshots 6, 7) is outside train -> seasonal falls back to persistence=3.0!
    ctx_train_only = _ctx_from_grid(
        X_raw=X, Y_full=Y, train_idx=[0, 2], eval_idx=[6], meta=meta,
        M_x_valid=M_xv_full, M_y_valid=M_yv_full,
        origins=origins, history_policy="train_only",
    )
    pred_to, stats_to = naive_forecast("seasonal_naive", ctx_train_only, return_stats=True)
    assert torch.allclose(pred_to, torch.full((1, N, T_out), 3.0))
    assert stats_to["fallback_fraction"] == 1.0

    # Verify mean_by_node fallback_fraction == 0 when all nodes have train labels, >0 when a node lacks train labels
    _, stats_mean_all = naive_forecast("mean_by_node", ctx_full, return_stats=True)
    assert stats_mean_all["fallback_fraction"] == 0.0

    M_tr_drop0 = torch.ones(S, N, T_out, dtype=torch.bool)
    M_tr_drop0[:, 0, :] = False
    ctx_mean_drop0 = _ctx_from_grid(
        X_raw=X, Y_full=Y, train_idx=[0, 2], eval_idx=[6], meta=meta,
        M_x_valid=M_xv_full, M_y_valid=M_yv_full,
        origins=origins, M_train_access=M_tr_drop0, history_policy="train_only",
    )
    _, stats_mean_drop0 = naive_forecast("mean_by_node", ctx_mean_drop0, return_stats=True)
    assert abs(stats_mean_drop0["fallback_fraction"] - 0.5) < 1e-6

    # Hiding node 0 train labels MUST NOT strip node 0 eval input X access for persistence!
    assert torch.allclose(naive_forecast("persistence", ctx_mean_drop0)[:, 0], torch.full((T_out,), 3.0))

    # Hide M_history_access -> only seasonal_naive changes (falls back to persistence=3.0), persistence and mean unchanged
    M_h = torch.zeros(S, N, T_out, dtype=torch.bool)
    ctx_no_hist = _ctx_from_grid(
        X_raw=X, Y_full=Y, train_idx=[0, 2], eval_idx=[6], meta=meta,
        M_x_valid=M_xv_full, M_y_valid=M_yv_full,
        origins=origins, M_history_access=M_h, history_policy="rolling_origin",
    )
    assert torch.equal(naive_forecast("persistence", ctx_no_hist), naive_forecast("persistence", ctx_full))
    assert torch.equal(naive_forecast("mean_by_node", ctx_no_hist), naive_forecast("mean_by_node", ctx_full))
    assert torch.allclose(naive_forecast("seasonal_naive", ctx_no_hist), torch.full((1, N, T_out), 3.0))

    # Hide M_x_access -> persistence falls back to mean (12.0), seasonal_naive (still has permitted history=20,22) & mean unchanged!
    M_x_acc = torch.zeros(S, N, T_in, dtype=torch.bool)
    ctx_no_x = _ctx_from_grid(
        X_raw=X, Y_full=Y, train_idx=[0, 2], eval_idx=[6], meta=meta,
        M_x_valid=M_xv_full, M_y_valid=M_yv_full,
        origins=origins, M_x_access=M_x_acc, M_history_access=M_hist_explicit, history_policy="rolling_origin",
    )
    assert torch.allclose(naive_forecast("persistence", ctx_no_x), torch.full((1, N, T_out), 12.0))
    assert torch.equal(naive_forecast("mean_by_node", ctx_no_x), naive_forecast("mean_by_node", ctx_full))
    assert torch.equal(naive_forecast("seasonal_naive", ctx_no_x), naive_forecast("seasonal_naive", ctx_full))

    # Hide raw M_x_valid only at eval -> persistence uses fallback, while real zero observed input IS preserved!
    M_xv_real_zero = M_xv_full.clone()
    X_zero = X.clone()
    X_zero[6, 0, 1, 0] = 0.0   # valid observed zero
    X_zero[6, 1, 1, 0] = 0.0   # missing zero-fill (M_x_valid=False) -> scans back to t=0 (3.0)
    M_xv_real_zero[6, 1, 1, 0] = False
    ctx_zero_vs_fill = _ctx_from_grid(
        X_raw=X_zero, Y_full=Y, train_idx=[0, 2], eval_idx=[6], meta=meta,
        M_x_valid=M_xv_real_zero, M_y_valid=M_yv_full,
        origins=origins, history_policy="train_only",
    )
    p_z = naive_forecast("persistence", ctx_zero_vs_fill)
    assert torch.allclose(p_z[0, 0], torch.zeros(T_out))  # observed zero used
    assert torch.allclose(p_z[0, 1], torch.full((T_out,), 3.0))  # zero-fill ignored -> t=0 value 3.0


# ══════════════════════════════════════════════════════════════════════════════
# 3. THREE-RUNNER INTEGRATION REGRESSION TESTS (train, run_multi_seed, eval_non_iid)
# ══════════════════════════════════════════════════════════════════════════════
def _synthetic_runner_fixture(S=140, *, sparse_missing=False):
    N, K, F, T_in, T_out, interval_min = 3, 2, 2, 4, 2, 15
    meta = {
        "N": N, "K": K, "F": F, "T_in": T_in, "T_out": T_out, "S": S, "interval_min": interval_min,
        "feature_names": ["congestion_ratio", "traffic_delay_s"],
        "target_feature": 0, "target_name": "congestion_ratio", "target_unit": "ratio",
        "zone_types": ["commercial", "residential"], "data_source": "synthetic",
        "is_regular_grid": True, "has_zones": True, "has_traffic": True,
        "validity_schema_version": "v1",
    }
    t = torch.arange(S, dtype=torch.float32)
    X = torch.zeros(S, N, T_in, F)
    Y = torch.zeros(S, N, T_out)
    for n in range(N):
        base = 1.0 + 0.1 * n + 0.5 * torch.sin(2 * math.pi * t / 96.0)
        for ti in range(T_in):
            X[:, n, ti, 0] = base + 0.01 * ti
            X[:, n, ti, 1] = 100.0 * X[:, n, ti, 0]  # second feature at totally different scale!
        for h in range(T_out):
            Y[:, n, h] = base + 0.05 * (h + 1)

    X_valid = torch.ones((S, N, T_in, F), dtype=torch.bool)
    Y_valid = torch.ones((S, N, T_out), dtype=torch.bool)
    if sparse_missing:
        # Inject identical numeric 0.0 at an observed element vs zero-filled invalid element!
        X[0, 0, T_in - 1, 0] = 0.0
        X_valid[0, 0, T_in - 1, 0] = True
        X[:, 2, T_in - 1, 0] = 0.0
        X_valid[:, 2, T_in - 1, 0] = False
        Y[:, 2, 1] = 0.0
        Y_valid[:, 2, 1] = False
        # Observed 0.0 target at sample 1, node 0, h=0 stays valid!
        Y[1, 0, 0] = 0.0
        Y_valid[1, 0, 0] = True

    ts_w = _make_window_timestamps(S, T_in, T_out, interval_min)
    dataset = {
        "A": torch.eye(N),
        "Z": torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        "X": X.reshape(S, N, T_in * F),
        "Y": Y,
        "X_valid": X_valid,
        "Y_valid": Y_valid,
        "snapshot_timestamps_utc_s": ts_w["snapshot_timestamps_utc_s"],
        "origin_timestamps_utc_s": ts_w["forecast_as_of"],
        "validity_schema_version": "v1",
        "time_labels": torch.zeros(S, dtype=torch.long),
    }
    return meta, dataset


def test_three_runners_produce_identical_raw_unit_predictions_and_targets_with_spy(monkeypatch):
    """Spy on evaluator proves sliced raw X input, explicit timestamps, identical predictions, and identical valid_targets across 3 runners."""
    import utils.history as hist_mod
    import scripts.train as train_mod
    import scripts.run_multi_seed as ms_mod
    import scripts.eval_non_iid as ni_mod

    meta, dataset = _synthetic_runner_fixture(S=220, sparse_missing=True)
    purge_gap = meta["T_in"] + meta["T_out"] - 1
    from utils.eval_protocol import chronological_split
    tr, va, te = chronological_split(meta["S"], 0.7, 0.1, purge_gap=purge_gap)
    partition = {
        "partition_id": "all_obs_integration",
        "params": {"alpha": 1.0},
        "splits": {"train": tr, "val": va, "test": te},
        "stats": {},
    }

    captured = []
    real_eval = hist_mod.evaluate_naive_baseline

    def _spy_eval(*args, **kwargs):
        pred, test_m, zone_m, diag = real_eval(*args, **kwargs)
        captured.append({
            "X_eval_raw": kwargs["X_eval_raw"].clone(),
            "M_x_valid": kwargs["M_x_valid"].clone(),
            "M_y_valid": kwargs["M_y_valid"].clone(),
            "M_eval_y": kwargs["M_eval_y"].clone(),
            "has_all_ts": all(
                kwargs.get(k) is not None
                for k in ("X_input_timestamps", "train_target_timestamps", "forecast_as_of", "eval_target_timestamps")
            ),
            "dataset_dict": kwargs.get("dataset_dict"),
            "Y_full": kwargs.get("Y_full"),
            "pred": pred.clone(),
            "valid_targets": test_m["valid_targets"],
        })
        return pred, test_m, zone_m, diag

    for mod in (hist_mod, train_mod, ms_mod, ni_mod):
        monkeypatch.setattr(mod, "evaluate_naive_baseline", _spy_eval)

    X_eval_expected = unflatten_history(dataset["X"], meta)[te]
    expected_valid_targets = int(dataset["Y_valid"][te].sum().item())
    assert expected_valid_targets < int(torch.isfinite(dataset["Y"][te]).sum().item())

    for variant in ("persistence", "mean_by_node", "seasonal_naive"):
        captured.clear()
        r_train = train_run_experiment(variant, meta, dataset, (False, False, False), frozen_splits=(tr, va, te))
        r_multi = multiseed_run_once(variant, 42, "chrono", meta, dataset, epochs=1, save_checkpoint=False, frozen_splits=(tr, va, te))
        r_noniid = train_on_partition(variant, meta, dataset, partition, seed=42, epochs=1)
        assert len(captured) == 3

        for rec in captured:
            assert rec["dataset_dict"] is None and rec["Y_full"] is None and rec["has_all_ts"]
            assert torch.equal(rec["X_eval_raw"], X_eval_expected)
            assert torch.equal(rec["M_x_valid"], dataset["X_valid"][te])
            assert torch.equal(rec["M_y_valid"], dataset["Y_valid"][tr])
            assert torch.equal(rec["M_eval_y"], dataset["Y_valid"][te])
            assert rec["valid_targets"] == expected_valid_targets
            assert torch.equal(rec["pred"], captured[0]["pred"])

        for r in (r_train, r_multi, r_noniid):
            assert r["valid_targets"] == expected_valid_targets
        for key in ("MAE", "RMSE", "MAPE", "WAPE"):
            assert math.isclose(r_train[key], r_multi[key], rel_tol=1e-6, abs_tol=1e-6), (variant, key, r_train[key], r_multi[key])
            assert math.isclose(r_train[key], r_noniid[key], rel_tol=1e-6, abs_tol=1e-6), (variant, key, r_train[key], r_noniid[key])


def test_non_iid_and_runners_prediction_invariance_with_spy_and_zero_fill_distinction(monkeypatch):
    """
    Prediction-level spy test (Blocker 9.3 + 9.1):
    1) len(train_idx) < BATCH_SIZE runs naive baselines while skipping neural models.
    2) Perturbing hidden train labels, hidden historical labels, and future labels leaves CAPTURED PREDICTION TENSOR unchanged!
    3) Changing invalid target zero-fill (0.0 -> 1e6 -> NaN) leaves naive predictions, neural scaler/loss, and eval MAE/valid_targets unchanged!
    """
    import utils.history as hist_mod
    import scripts.train as train_mod
    import scripts.run_multi_seed as ms_mod
    import scripts.eval_non_iid as ni_mod

    meta, dataset = _synthetic_runner_fixture(S=140, sparse_missing=True)
    tr = list(range(0, 20))  # 20 < BATCH_SIZE(32)!
    va = list(range(26, 36))
    te = list(range(120, 140))

    part_small = {"partition_id": "small_train", "params": {"alpha": 1.0}, "splits": {"train": tr, "val": va, "test": te}, "stats": {}}
    assert train_on_partition("lstm", meta, dataset, part_small).get("skip") is True
    for variant in ("persistence", "mean_by_node", "seasonal_naive"):
        res = train_on_partition(variant, meta, dataset, part_small)
        assert not res.get("skip"), f"{variant} should not skip when train_size < BATCH_SIZE"
        assert math.isfinite(res["MAE"])

    captured_preds = []
    real_eval = hist_mod.evaluate_naive_baseline

    def _spy_pred(*args, **kwargs):
        pred, test_m, zone_m, diag = real_eval(*args, **kwargs)
        captured_preds.append(pred.clone())
        return pred, test_m, zone_m, diag

    for mod in (hist_mod, train_mod, ms_mod, ni_mod):
        monkeypatch.setattr(mod, "evaluate_naive_baseline", _spy_pred)

    tr_big = list(range(0, 80))
    va_big = list(range(86, 100))
    te_big = list(range(120, 140))
    part_hid = {
        "partition_id": "hide_node0",
        "params": {"alpha": 0.1},
        "splits": {"train": tr_big, "val": va_big, "test": te_big},
        "node_windows": {"1": list(range(meta["S"])), "2": list(range(meta["S"]))},  # node 0 missing completely
        "stats": {"zero_nodes": [0], "n_zero_nodes": 1},
    }
    mod_hidden_1e6 = dict(dataset, Y=dataset["Y"].clone())
    mod_hidden_1e6["Y"][tr_big, 0] = 1e6
    mod_hidden_1e6["Y"][va_big, :] = 1e6
    mod_hidden_nan = dict(dataset, Y=dataset["Y"].clone())
    mod_hidden_nan["Y"][tr_big, 0] = float("nan")
    mod_hidden_nan["Y"][va_big, :] = float("nan")
    # Note: invalid fill at (:, 2, 1) (Y_valid=False) also perturbed -> MUST NOT alter train mean, history store, or eval MAE!
    mod_invalid_fill = dict(dataset, Y=dataset["Y"].clone())
    mod_invalid_fill["Y"][:, 2, 1] = 1e6

    for variant in ("persistence", "mean_by_node", "seasonal_naive"):
        captured_preds.clear()
        base_r = train_on_partition(variant, meta, dataset, part_hid)
        p_base = captured_preds[-1]
        r_1e6 = train_on_partition(variant, meta, mod_hidden_1e6, part_hid)
        p_1e6 = captured_preds[-1]
        r_nan = train_on_partition(variant, meta, mod_hidden_nan, part_hid)
        p_nan = captured_preds[-1]
        r_inv = train_on_partition(variant, meta, mod_invalid_fill, part_hid)
        p_inv = captured_preds[-1]
        assert torch.equal(p_base, p_1e6), f"{variant} prediction changed on hidden train=1e6!"
        assert torch.equal(p_base, p_nan), f"{variant} prediction changed on hidden train=NaN!"
        assert torch.equal(p_base, p_inv), f"{variant} prediction changed on invalid fill!"
        assert math.isclose(base_r["MAE"], r_inv["MAE"], rel_tol=0.0, abs_tol=1e-6)
        assert base_r["valid_targets"] == r_inv["valid_targets"] == int(dataset["Y_valid"][te_big].sum().item())

    # Future labels after origin te_big[0] perturbed across train.py, run_multi_seed.py, eval_non_iid.py (train_only & rolling_origin)
    mod_future_tr = dict(dataset, Y=dataset["Y"].clone())
    mod_future_tr["Y"][te_big, :, :] = 1e6
    for variant in ("persistence", "mean_by_node", "seasonal_naive"):
        # Under train_only, eval future va/te=1e6 MUST leave full pred tensor identical across test
        part_all_obs_to = {
            "partition_id": "all_obs_to", "params": {"alpha": 1.0},
            "splits": {"train": tr_big, "val": va_big, "test": te_big}, "stats": {},
        }
        captured_preds.clear()
        train_run_experiment(variant, meta, dataset, (False, False, False), frozen_splits=(tr_big, va_big, te_big), history_policy="train_only")
        p_t0 = captured_preds[-1]
        train_run_experiment(variant, meta, mod_future_tr, (False, False, False), frozen_splits=(tr_big, va_big, te_big), history_policy="train_only")
        p_t1 = captured_preds[-1]
        multiseed_run_once(variant, 42, "chrono", meta, dataset, epochs=1, save_checkpoint=False, frozen_splits=(tr_big, va_big, te_big), history_policy="train_only")
        p_m0 = captured_preds[-1]
        multiseed_run_once(variant, 42, "chrono", meta, mod_future_tr, epochs=1, save_checkpoint=False, frozen_splits=(tr_big, va_big, te_big), history_policy="train_only")
        p_m1 = captured_preds[-1]
        train_on_partition(variant, meta, dataset, part_all_obs_to, history_policy="train_only")
        p_n0 = captured_preds[-1]
        train_on_partition(variant, meta, mod_future_tr, part_all_obs_to, history_policy="train_only")
        p_n1 = captured_preds[-1]
        assert torch.equal(p_t0, p_t1) and torch.equal(p_m0, p_m1) and torch.equal(p_n0, p_n1)

    # Default quantity_skew resolves to train_only (even if all observed!), and neither rolling_origin nor
    # rolling_window_anchor may open val/test labels without explicit timestamp_history_mask.
    assert train_on_partition("seasonal_naive", meta, dataset, part_hid)["history_policy"] == "train_only"
    with pytest.raises(ValueError, match="timestamp_history_mask"):
        train_on_partition("seasonal_naive", meta, dataset, part_hid, history_policy="rolling_origin")
    with pytest.raises(ValueError, match="timestamp_history_mask"):
        train_on_partition("seasonal_naive", meta, dataset, part_hid, history_policy="rolling_window_anchor")

    # Even when partition IS all-observed, default policy is train_only and explicit rolling_origin still requires timestamp_history_mask
    part_all_obs_no_ts = {
        "partition_id": "all_obs_default", "params": {"alpha": 1.0},
        "splits": {"train": tr_big, "val": va_big, "test": te_big}, "stats": {},
    }
    assert train_on_partition("seasonal_naive", meta, dataset, part_all_obs_no_ts)["history_policy"] == "train_only"
    with pytest.raises(ValueError, match="timestamp_history_mask"):
        train_on_partition("seasonal_naive", meta, dataset, part_all_obs_no_ts, history_policy="rolling_origin")

    # If a separate explicit scenario provides partition["timestamp_history_mask"] and explicitly requests rolling_origin,
    # it records policy="rolling_origin" in result while respecting the explicit mask.
    ts_hist = torch.zeros((meta["S"], meta["N"], meta["T_out"]), dtype=torch.bool)
    ts_hist[tr_big, 1:, :] = True
    part_explicit_ro = dict(part_hid, timestamp_history_mask=ts_hist)
    captured_preds.clear()
    r_ro_orig = train_on_partition("seasonal_naive", meta, dataset, part_explicit_ro, history_policy="rolling_origin")
    p_ro0 = captured_preds[-1]
    r_ro_mod = train_on_partition("seasonal_naive", meta, mod_hidden_1e6, part_explicit_ro, history_policy="rolling_origin")
    p_ro1 = captured_preds[-1]
    assert r_ro_orig["history_policy"] == "rolling_origin"
    assert torch.equal(p_ro0, p_ro1)


def test_neural_runners_sanitize_zero_fills_and_score_same_valid_targets(monkeypatch, tmp_path):
    """Neural paths across train, run_multi_seed, and eval_non_iid ignore invalid zero-fill in scaler/loss and match baseline valid_targets."""
    import scripts.train as train_mod
    import scripts.run_multi_seed as ms_mod
    import scripts.eval_non_iid as ni_mod

    for mod in (train_mod, ms_mod, ni_mod):
        if hasattr(mod, "EPOCHS"):
            monkeypatch.setattr(mod, "EPOCHS", 1)
    monkeypatch.setattr(train_mod, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(train_mod, "NORMALIZER_DIR", str(tmp_path))
    monkeypatch.setattr(ms_mod, "OUT_DIR", str(tmp_path))

    meta, ds_zero_fill = _synthetic_runner_fixture(S=140, sparse_missing=True)
    # Construct copy where invalid entries are 1e6 instead of 0.0 -> scaler, loss, and metrics MUST match bit-for-bit!
    ds_big_fill = dict(ds_zero_fill, X=ds_zero_fill["X"].clone(), Y=ds_zero_fill["Y"].clone())
    X_u = unflatten_history(ds_big_fill["X"], meta)
    X_u[~ds_big_fill["X_valid"]] = 1e6
    ds_big_fill["X"] = X_u.reshape(meta["S"], meta["N"], meta["T_in"] * meta["F"])
    ds_big_fill["Y"][~ds_big_fill["Y_valid"]] = 1e6

    from utils.eval_protocol import chronological_split
    splits = chronological_split(meta["S"], 0.7, 0.1, purge_gap=meta["T_in"] + meta["T_out"] - 1)
    part = {"partition_id": "all_obs_neural", "params": {"alpha": 1.0}, "splits": dict(zip(("train", "val", "test"), splits)), "stats": {}}

    expected_vt = int(ds_zero_fill["Y_valid"][splits[2]].sum().item())
    r_naive = train_run_experiment("persistence", meta, ds_zero_fill, (False, False, False), frozen_splits=splits)
    rt0 = train_run_experiment("lstm", meta, ds_zero_fill, (False, False, False), frozen_splits=splits)
    rt1 = train_run_experiment("lstm", meta, ds_big_fill, (False, False, False), frozen_splits=splits)
    rm0 = multiseed_run_once("lstm", 42, "chrono", meta, ds_zero_fill, epochs=1, save_checkpoint=False, frozen_splits=splits)
    rm1 = multiseed_run_once("lstm", 42, "chrono", meta, ds_big_fill, epochs=1, save_checkpoint=False, frozen_splits=splits)
    rn0 = train_on_partition("lstm", meta, ds_zero_fill, part, seed=42, epochs=1)
    rn1 = train_on_partition("lstm", meta, ds_big_fill, part, seed=42, epochs=1)

    for r in (r_naive, rt0, rt1, rm0, rm1, rn0, rn1):
        assert r["valid_targets"] == expected_vt
    assert math.isclose(rt0["MAE"], rt1["MAE"], rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(rm0["MAE"], rm1["MAE"], rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(rn0["MAE"], rn1["MAE"], rel_tol=0.0, abs_tol=1e-6)


def test_unit_aware_mape_eps_consistent_between_naive_and_neural(monkeypatch, tmp_path):
    """Naive and neural paths resolve the same target-unit MAPE threshold and same valid target count."""
    import scripts.train as train_mod

    monkeypatch.setattr(train_mod, "EPOCHS", 1)
    monkeypatch.setattr(train_mod, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(train_mod, "NORMALIZER_DIR", str(tmp_path))

    meta, dataset = _synthetic_runner_fixture(S=140)
    meta_kmh = dict(meta, target_name="congestion_ratio", target_unit="km/h")
    # Also test custom unit without threshold -> MAPE becomes NaN cleanly across both naive & neural
    meta_custom = dict(meta, target_unit="vehicles_per_hour")
    from utils.eval_protocol import chronological_split
    splits = chronological_split(meta["S"], 0.7, 0.1, purge_gap=meta["T_in"] + meta["T_out"] - 1)
    r_naive = train_run_experiment("persistence", meta_kmh, dataset, (False, False, False), frozen_splits=splits)
    r_neural = train_run_experiment("lstm", meta_kmh, dataset, (False, False, False), frozen_splits=splits)
    assert r_naive["mape_eps"] == 1.0 and r_neural["mape_eps"] == 1.0
    assert r_naive["valid_targets"] == r_neural["valid_targets"]

    r_custom_naive = train_run_experiment("persistence", meta_custom, dataset, (False, False, False), frozen_splits=splits)
    assert math.isnan(r_custom_naive["MAPE"])


def test_three_runners_val_test_label_invariance_with_long_eval_seasonal_isolation(monkeypatch):
    """
    Mandatory Test 1 & 2:
    Across train.py, run_multi_seed.py, and eval_non_iid.py under default train_only policy:
    - Long eval split (test length 60 > daily lag L=24 at 60-min cadence) where older test samples
      and validation samples match prior-day lag timestamps of later test samples.
    - Perturbing Y[val] and Y[test] with 1e6 AND NaN leaves CAPTURED prediction tensors identical
      (torch.equal) across all 3 baselines and all 3 runners, while permitted train seasonal history
      still produces genuine lookups (fallback_fraction < 1.0) when available.
    """
    import utils.history as hist_mod
    import scripts.train as train_mod
    import scripts.run_multi_seed as ms_mod
    import scripts.eval_non_iid as ni_mod

    S, N, K, F, T_in, T_out, interval_min = 140, 2, 1, 2, 4, 2, 60  # L=24 steps/day
    meta = {
        "N": N, "K": K, "F": F, "T_in": T_in, "T_out": T_out, "S": S, "interval_min": interval_min,
        "feature_names": ["distractor", "speed_kmh"],
        "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
        "zone_types": ["commercial"], "data_source": "synthetic",
        "is_regular_grid": True, "has_zones": True, "has_traffic": True,
        "validity_schema_version": "v1",
    }
    X = torch.zeros(S, N, T_in, F)
    Y = torch.zeros(S, N, T_out)
    for s in range(S):
        for ti in range(T_in):
            X[s, :, ti, 0] = 9999.0  # wrong-scale distractor
            X[s, 0, ti, 1] = 10.0 + (s % 24)
            X[s, 1, ti, 1] = 20.0 + (s % 24)
        for h in range(T_out):
            Y[s, 0, h] = 100.0 + ((s + h) % 24)
            Y[s, 1, h] = 200.0 + ((s + h) % 24)

    ts_long = _make_window_timestamps(S, T_in, T_out, interval_min)
    dataset = {
        "A": torch.eye(N),
        "Z": torch.ones(N, K),
        "X": X.reshape(S, N, T_in * F),
        "Y": Y,
        "X_valid": torch.ones((S, N, T_in, F), dtype=torch.bool),
        "Y_valid": torch.ones((S, N, T_out), dtype=torch.bool),
        "snapshot_timestamps_utc_s": ts_long["snapshot_timestamps_utc_s"],
        "validity_schema_version": "v1",
        "time_labels": torch.zeros(S, dtype=torch.long),
    }

    tr = list(range(0, 60))    # 60 train steps (2.5 days)
    va = list(range(65, 75))   # 10 val steps (lags for te[9..18])
    te = list(range(80, 140))  # 60 test steps (> L=24; te[0..3] look up tr[56..59], te[24:] overlap te!)

    ds_val_test_1e6 = dict(dataset, Y=dataset["Y"].clone())
    ds_val_test_1e6["Y"][va, :, :] = 1e6
    ds_val_test_1e6["Y"][te, :, :] = 1e6

    # Set val and first 50 overlapping test targets to NaN (keeping valid target set on te[50:] while predicting all 60 te samples)
    ds_val_test_nan = dict(dataset, Y=dataset["Y"].clone(), Y_valid=dataset["Y_valid"].clone())
    ds_val_test_nan["Y"][va, :, :] = float("nan")
    ds_val_test_nan["Y"][te[:50], :, :] = float("nan")
    ds_val_test_nan["Y_valid"][te[:50], :, :] = False

    part = {
        "partition_id": "long_eval_train_only", "params": {"alpha": 1.0},
        "splits": {"train": tr, "val": va, "test": te}, "stats": {},
    }

    captured = []
    ctx_y_full_seen = []
    real_eval = hist_mod.evaluate_naive_baseline
    real_ctx = hist_mod.build_baseline_context

    def _spy_eval(*args, **kwargs):
        pred, tm, zm, diag = real_eval(*args, **kwargs)
        captured.append((pred.clone(), diag["history_policy"], diag["fallback_fraction"]))
        return pred, tm, zm, diag

    def _spy_ctx(*args, **kwargs):
        ctx_y_full_seen.append(kwargs.get("Y_history"))
        return real_ctx(*args, **kwargs)

    for mod in (hist_mod, train_mod, ms_mod, ni_mod):
        monkeypatch.setattr(mod, "evaluate_naive_baseline", _spy_eval)
    monkeypatch.setattr(hist_mod, "build_baseline_context", _spy_ctx)

    for variant in ("persistence", "mean_by_node", "seasonal_naive"):
        captured.clear()
        ctx_y_full_seen.clear()
        for ds_cur in (dataset, ds_val_test_1e6, ds_val_test_nan):
            train_run_experiment(variant, meta, ds_cur, (False, False, False), frozen_splits=(tr, va, te))
            multiseed_run_once(variant, 42, "chrono", meta, ds_cur, epochs=1, save_checkpoint=False, frozen_splits=(tr, va, te))
            train_on_partition(variant, meta, ds_cur, part)

        assert len(captured) == 9
        # Eval/val targets NEVER entered build_baseline_context under default train_only policy
        assert len(ctx_y_full_seen) == 9 and all(y_f is None for y_f in ctx_y_full_seen)
        base_pred, policy0, fb0 = captured[0]
        assert policy0 == "train_only"
        if variant == "seasonal_naive":
            # te[0..3] match tr[56..59] (genuine train lookup) while te[4..59] fall back cleanly without reading va/te
            assert 0.0 < fb0 < 1.0
        for pred_i, pol_i, _ in captured[1:]:
            assert pol_i == "train_only"
            assert torch.equal(pred_i, base_pred), f"{variant} leaked val/test Y into prediction!"

        # Also test direct prediction isolation when ALL val & ALL test Y are NaN via predict_naive_baseline
        ts_b = hist_mod.extract_dataset_timestamps(dataset, meta)
        ts_kw = slice_causal_timestamps(ts_b, train_idx=tr, eval_idx=te)
        pred_direct_nan, _ = hist_mod.predict_naive_baseline(
            variant,
            X_eval_raw=unflatten_history(dataset["X"], meta)[te],
            Y_train_raw=dataset["Y"][tr],
            meta=meta,
            M_x_valid=dataset["X_valid"][te],
            M_y_valid=dataset["Y_valid"][tr],
            X_input_timestamps=ts_kw["X_input_timestamps"],
            train_target_timestamps=ts_kw["train_target_timestamps"],
            forecast_as_of=ts_kw["forecast_as_of"],
            eval_target_timestamps=ts_kw["eval_target_timestamps"],
            history_policy="train_only",
        )
        assert torch.equal(pred_direct_nan, base_pred)

        # Explicit rolling_origin WITHOUT M_history_access must fail loudly in train and run_multi_seed too!
        with pytest.raises(ValueError, match="explicit M_history_access"):
            train_run_experiment(variant, meta, dataset, (False, False, False), frozen_splits=(tr, va, te), history_policy="rolling_origin")
        with pytest.raises(ValueError, match="explicit M_history_access"):
            multiseed_run_once(variant, 42, "chrono", meta, dataset, epochs=1, save_checkpoint=False, frozen_splits=(tr, va, te), history_policy="rolling_origin")


def test_hand_calculated_raw_unit_baselines_persistence_seasonal_and_fallback():
    """
    Mandatory Test 4: Small hand-calculated raw-unit check covering persistence, seasonal_naive
    (both train prior-day lookup AND persistence fallback), mean_by_node, MAE, and RMSE in km/h.
    Setup: interval_min=720 (L=2 steps/day), T_in=1, T_out=2, target_feature=1 ('speed_kmh'), channel 0=9999.0.
    Train samples [0, 1] -> targets at snapshots [1,2] and [2,3]:
      node 0 valid train labels = [10, 20, 20, 30] -> mean = 20.0; snapshot t=3 (= ts(sample 3,h=0) - 24h) is 30.0.
      node 1 train labels are invalid (Y_valid=False) -> falls back to global_train_mean = 20.0.
    Eval sample 3 (target snapshots [4, 5]):
      - persistence: node 0 X=[12.0] -> [12.0, 12.0]; node 1 X invalid -> node train mean missing -> global mean [20.0, 20.0].
      - seasonal_naive: node 0 h=0 looks up snapshot t=2 (20.0), h=1 looks up snapshot t=3 (30.0)? Let's use t=4 not in train (only train_idx=[0]):
        train_idx=[0] (target snapshots [1, 2] = [10.0, 30.0] for node 0 -> train mean=20.0):
        Eval sample 2 (origin t=3, target snapshots [3, 4], prior day = [1, 2]) has ONLY snapshot 1 & 2 from train[0],
        and eval sample 3 (origin t=4, target snapshots [4, 5], prior day = [2, 3]) gets h=0 from snapshot 2 (30.0) in train[0]
        and h=1 (snapshot 3 is val/outside train) falls back to persistence (12.0)!
    """
    S, N, F, T_in, T_out, interval_min = 4, 2, 2, 1, 2, 720  # L=2 (12h steps)
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "S": S, "interval_min": interval_min,
        "feature_names": ["sentinel_ch0", "speed_kmh"],
        "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
        "zone_types": ["commercial"], "is_regular_grid": True, "validity_schema_version": "v1",
    }
    X = torch.full((S, N, T_in, F), 9999.0)
    X[3, 0, 0, 1] = 12.0
    X[3, 1, 0, 1] = 0.0  # invalid zero-fill at node 1 eval
    X_valid = torch.ones((S, N, T_in, F), dtype=torch.bool)
    X_valid[3, 1, 0, 1] = False

    Y = torch.zeros((S, N, T_out))
    Y[0, 0] = torch.tensor([10.0, 30.0])   # train[0]: node 0 mean=20.0; snapshot 2 = 30.0
    Y[0, 1] = torch.tensor([999.0, 999.0]) # invalid in train -> ignored; global train mean = 20.0
    Y[3, 0] = torch.tensor([34.0, 14.0])   # eval true node 0
    Y[3, 1] = torch.tensor([24.0, 16.0])   # eval true node 1

    Y_valid = torch.ones((S, N, T_out), dtype=torch.bool)
    Y_valid[0, 1] = False

    ts_hand = _make_window_timestamps(S, T_in, T_out, interval_min)
    ds = {
        "A": torch.eye(N), "Z": torch.ones(N, 1),
        "X": X.reshape(S, N, T_in * F), "Y": Y,
        "X_valid": X_valid, "Y_valid": Y_valid,
        "snapshot_timestamps_utc_s": ts_hand["snapshot_timestamps_utc_s"],
        "validity_schema_version": "v1", "time_labels": torch.zeros(S, dtype=torch.long),
    }

    # Evaluate train_idx=[0], eval_idx=[3] under default train_only
    p_pers, m_pers, _, _ = evaluate_naive_baseline(
        "persistence", X_raw=X, Y_full=Y, Z=ds["Z"], train_idx=[0], eval_idx=[3], meta=meta, dataset_dict=ds,
    )
    # persistence pred = [[[12, 12], [20, 20]]]; errors vs [[34, 14], [24, 16]] = [-22, -2, -4, +4]
    assert torch.allclose(p_pers, torch.tensor([[[12.0, 12.0], [20.0, 20.0]]]))
    assert abs(m_pers["MAE"] - (22 + 2 + 4 + 4) / 4.0) < 1e-6  # 8.0
    assert abs(m_pers["RMSE"] - math.sqrt((22**2 + 2**2 + 4**2 + 4**2) / 4.0)) < 1e-5

    p_seas, m_seas, _, d_seas = evaluate_naive_baseline(
        "seasonal_naive", X_raw=X, Y_full=Y, Z=ds["Z"], train_idx=[0], eval_idx=[3], meta=meta, dataset_dict=ds,
    )
    # seasonal_naive at eval s=3 (snapshots [4,5]):
    #   h=0 looks up snapshot 2 (30.0 for node 0 from train[0]; node 1 invalid -> fallback persistence -> global mean 20.0!)
    #   h=1 looks up snapshot 3 (not in train[0] -> fallback persistence: 12.0 for node 0, global mean 20.0 for node 1!)
    assert torch.allclose(p_seas, torch.tensor([[[30.0, 12.0], [20.0, 20.0]]]))
    assert d_seas["counts"]["seasonal_lookup"] == 1
    assert d_seas["counts"]["persistence_input"] == 1
    assert d_seas["counts"]["global_train_mean"] == 2
    # errors vs [[34, 14], [24, 16]] = [-4, -2, -4, +4] -> MAE = 14/4 = 3.5, RMSE = sqrt((16+4+16+16)/4) = sqrt(13)
    assert abs(m_seas["MAE"] - 3.5) < 1e-6
    assert abs(m_seas["RMSE"] - math.sqrt(13.0)) < 1e-5


def test_contract_rejects_partial_schema_mismatch_and_rowcount_only_legacy():
    """
    Mandatory Test 5:
    1) Manifest or meta declaring validity schema with missing X_valid or Y_valid fails loudly (no fallback).
    2) Schema version / target mismatches across dataset, meta, manifest fail loudly.
    3) Legacy manifest having ONLY row-count completeness without explicit X_valid/Y_valid fails loudly.
    4) Self-attested manifest claims (all_observations_valid / zero_missing_rows / counts) CANNOT replace explicit X_valid/Y_valid.
    """
    import json

    S, N, T_in, T_out, F = 4, 3, 2, 2, 4
    base_meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "S": S, "interval_min": 15,
        "feature_names": ["congestion_ratio", "traffic_delay_s", "travel_time_s", "ff_ratio"],
        "target_feature": 0, "target_name": "congestion_ratio", "target_unit": "ratio",
        "data_source": "synthetic",
    }
    rowcount_only_manifest = {
        "dataset_id": "legacy_synthetic",
        "data_source": "synthetic",
        "t_in": T_in, "t_out": T_out, "num_nodes": N, "num_samples": S,
        "traffic_meta": {
            "data_source": "synthetic",
            "simulator": "hcm_sim_traffic_generator",
            "interval_min": 15,
            "total_steps": S + T_in + T_out - 1,  # 7
            "num_edges": N * (N - 1),             # 6
            "total_rows": (S + T_in + T_out - 1) * N * (N - 1),
        },
    }
    ds_no_masks = {
        "A": torch.eye(N), "Z": torch.ones(N, 1),
        "X": torch.ones(S, N, T_in * F), "Y": torch.ones(S, N, T_out),
    }

    # Case 1: legacy manifest has ONLY row-count and no X_valid/Y_valid -> MUST fail loudly!
    with pytest.raises(ValueError, match="rebuild|X_valid"):
        resolve_dataset_contract(ds_no_masks, base_meta, manifest=rowcount_only_manifest)

    # Real hcm_sim_v2 / hcm_sim_v1 on disk without X_valid/Y_valid also fail loudly until rebuilt
    v2_dir = ROOT / "data/processed/hcm_sim_v2"
    if (v2_dir / "manifest.json").exists():
        v2_meta = json.loads((v2_dir / "meta.json").read_text(encoding="utf-8"))
        v2_ds = torch.load(v2_dir / "graph_dataset.pt", weights_only=False)
        with pytest.raises(ValueError, match="rebuild|X_valid"):
            resolve_dataset_contract(v2_ds, v2_meta, data_dir=v2_dir)

    # Case 2: manifest declares validity_schema_version / has_validity_masks=True while masks are missing -> MUST fail loudly!
    manifest_schema_no_masks = dict(
        rowcount_only_manifest,
        validity_schema_version="v1",
        has_validity_masks=True,
        observation_validity={
            "all_observations_valid": True, "zero_missing_rows": True,
            "verified_features": base_meta["feature_names"], "verified_target": "congestion_ratio",
            "invalid_counts": {k: 0 for k in base_meta["feature_names"]},
            "valid_row_counts": {k: rowcount_only_manifest["traffic_meta"]["total_rows"] for k in base_meta["feature_names"]},
        },
    )
    with pytest.raises(ValueError, match="X_valid.*Y_valid"):
        resolve_dataset_contract(ds_no_masks, base_meta, manifest=manifest_schema_no_masks)
    with pytest.raises(ValueError, match="X_valid.*Y_valid"):
        resolve_dataset_contract(ds_no_masks, dict(base_meta, validity_schema_version="v1"), manifest=rowcount_only_manifest)

    # Missing only Y_valid when X_valid is provided -> MUST fail loudly!
    ds_half = dict(ds_no_masks, X_valid=torch.ones(S, N, T_in, F, dtype=torch.bool), validity_schema_version="v1")
    with pytest.raises(ValueError, match="X_valid.*Y_valid"):
        resolve_dataset_contract(ds_half, dict(base_meta, validity_schema_version="v1"))

    # Case 3: Cross-artifact schema/version or target inconsistency -> MUST fail loudly!
    ds_valid = dict(
        ds_half,
        Y_valid=torch.ones(S, N, T_out, dtype=torch.bool),
    )
    with pytest.raises(ValueError, match="mismatch|Inconsistent|omits"):
        resolve_dataset_contract(ds_valid, dict(base_meta, validity_schema_version="v1"), manifest=rowcount_only_manifest)
    with pytest.raises(ValueError, match="mismatch|Unsupported"):
        resolve_dataset_contract(
            ds_valid,
            dict(base_meta, validity_schema_version="v2"),
            manifest=dict(rowcount_only_manifest, validity_schema_version="v1"),
        )
    with pytest.raises(ValueError, match="target_feature"):
        resolve_dataset_contract(
            ds_valid,
            dict(base_meta, validity_schema_version="v1"),
            manifest=dict(rowcount_only_manifest, validity_schema_version="v1", target_feature=1),
        )

    # Positive check: complete explicit schema across all 3 passes
    res_exp, xv, yv = resolve_dataset_contract(
        ds_valid,
        dict(base_meta, validity_schema_version="v1"),
        manifest=dict(rowcount_only_manifest, validity_schema_version="v1"),
    )
    assert res_exp["validity_source"] == "explicit:v1" and bool(xv.all()) and bool(yv.all())

    # Legacy manifest with self-attested observation_validity (all_observations_valid/zero_missing_rows/counts)
    # MUST STILL BE REJECTED when explicit X_valid/Y_valid masks are absent!
    attested_manifest = dict(
        rowcount_only_manifest,
        observation_validity={
            "all_observations_valid": True,
            "zero_missing_rows": True,
            "verified_features": base_meta["feature_names"],
            "verified_target": "congestion_ratio",
            "invalid_counts": {k: 0 for k in base_meta["feature_names"]},
            "valid_row_counts": {k: rowcount_only_manifest["traffic_meta"]["total_rows"] for k in base_meta["feature_names"]},
        },
    )
    with pytest.raises(ValueError, match="X_valid|Y_valid|rebuild"):
        resolve_dataset_contract(ds_no_masks, base_meta, manifest=attested_manifest)


def test_real_zero_vs_zero_fill_from_builder_to_runners(monkeypatch, tmp_path):
    """End-to-end zero vs zero-fill test from build_graph helpers through runners (baseline, scaler, loss, metrics)."""
    import pandas as pd
    import scripts.build_graph as bg
    import scripts.train as train_mod

    monkeypatch.setattr(train_mod, "EPOCHS", 1)
    monkeypatch.setattr(train_mod, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(train_mod, "NORMALIZER_DIR", str(tmp_path))

    # Build sparse dataset via builder helpers with target_feature=1 (traffic_delay_s)
    # Inject identical 0.0 at t=5 (train) and t=10 (test): node A measured 0.0 (valid=True), node B missing row (valid=False)
    nodes = ["A", "B"]
    node2idx = {"A": 0, "B": 1}
    rows = []
    for t in range(12):
        ts = f"2026-05-18 {t:02d}:00:00"
        rows.append({
            "timestamp": ts, "src_name": "A", "dst_name": "B",
            "congestion_ratio": 1.0,
            "traffic_delay_s": 0.0 if t in (5, 10) else float(10 + t),
            "travel_time_s": 100.0, "free_flow_time_s": 100.0,
        })
        if t not in (5, 10):
            rows.append({
                "timestamp": ts, "src_name": "B", "dst_name": "A",
                "congestion_ratio": 1.0,
                "traffic_delay_s": float(20 + t),
                "travel_time_s": 100.0, "free_flow_time_s": 100.0,
            })
    X_raw_t, X_valid_t, tl, hl, dl = bg.build_node_features_tomtom(pd.DataFrame(rows), node2idx, nodes, return_valid=True)
    X_w, Y_w, T_w, _, _, _, Xv_w, Yv_w = bg.create_samples(
        X_raw_t, tl, hl, dl, t_in=2, t_out=2, target_feature=1, X_valid=X_valid_t, return_valid=True,
    )
    S = X_w.shape[0]
    meta = {
        "N": 2, "K": 1, "F": 4, "T_in": 2, "T_out": 2, "S": S, "interval_min": 60,
        "feature_names": ["congestion_ratio", "traffic_delay_s", "travel_time_s", "ff_ratio"],
        "target_feature": 1, "target_name": "traffic_delay_s", "target_unit": "s",
        "zone_types": ["commercial"], "is_regular_grid": True, "validity_schema_version": "v1",
    }
    snap_ts_list = [
        int(pd.Timestamp(s).tz_localize("UTC").timestamp())
        for s in sorted(pd.to_datetime(pd.DataFrame(rows)["timestamp"]).unique())
    ]
    ds = {
        "A": torch.eye(2), "Z": torch.ones(2, 1),
        "X": torch.tensor(X_w, dtype=torch.float32),
        "Y": torch.tensor(Y_w, dtype=torch.float32),
        "X_valid": torch.tensor(Xv_w, dtype=torch.bool),
        "Y_valid": torch.tensor(Yv_w, dtype=torch.bool),
        "snapshot_timestamps_utc_s": torch.tensor(snap_ts_list, dtype=torch.long),
        "validity_schema_version": "v1",
        "time_labels": torch.tensor(T_w, dtype=torch.long),
    }

    tr, va, te = [0, 1, 2], [4, 5], [7, 8]
    ds_pert = dict(ds, Y=ds["Y"].clone())
    ds_pert["Y"][~ds_pert["Y_valid"]] = 1e6
    r0 = train_run_experiment("mean_by_node", meta, ds, (False, False, False), frozen_splits=(tr, va, te))
    r1 = train_run_experiment("mean_by_node", meta, ds_pert, (False, False, False), frozen_splits=(tr, va, te))
    assert math.isclose(r0["MAE"], r1["MAE"], rel_tol=0.0, abs_tol=1e-6)
    assert r0["valid_targets"] == int(ds["Y_valid"][te].sum().item())

    rn0 = train_run_experiment("lstm", meta, ds, (False, False, False), frozen_splits=(tr, va, te))
    rn1 = train_run_experiment("lstm", meta, ds_pert, (False, False, False), frozen_splits=(tr, va, te))
    assert math.isclose(rn0["MAE"], rn1["MAE"], rel_tol=0.0, abs_tol=1e-6)
    assert ds["Y_valid"][te].sum().item() < torch.isfinite(ds["Y"][te]).sum().item()
    assert rn0["valid_targets"] == r0["valid_targets"]


# ══════════════════════════════════════════════════════════════════════════════
# 6. CAUSAL RANDOM-SPLIT INVARIANCE & PREDICTION INTERFACE ISOLATION (LOI 3)
# ══════════════════════════════════════════════════════════════════════════════
def test_prediction_interface_excludes_dataset_dict_and_eval_targets(monkeypatch):
    """
    Prediction helpers and runner calls MUST NOT receive dataset_dict or Y_eval/Y_full:
    1) predict_naive_baseline signature refuses dataset_dict, Y_full, Y_eval, X_raw, train_idx, eval_idx, origin_timestamps.
    2) train, run_multi_seed, and eval_non_iid slice X_eval_raw, Y_train_raw, masks, and timestamps upfront and NEVER pass
       dataset_dict or Y_full into evaluate_naive_baseline or predict_naive_baseline under train_only.
    """
    import inspect
    import utils.history as hist_mod
    import scripts.train as train_mod
    import scripts.run_multi_seed as ms_mod
    import scripts.eval_non_iid as ni_mod

    sig_pred = inspect.signature(hist_mod.predict_naive_baseline)
    for forbidden in ("dataset_dict", "Y_full", "Y_eval", "X_raw", "origin_timestamps", "train_idx", "eval_idx"):
        assert forbidden not in sig_pred.parameters
    sig_ctx = inspect.signature(hist_mod.build_baseline_context)
    for forbidden in ("dataset_dict", "Y_full", "Y_eval", "X_raw", "origin_timestamps", "train_idx", "eval_idx"):
        assert forbidden not in sig_ctx.parameters

    meta, dataset = _synthetic_runner_fixture(S=140, sparse_missing=True)
    from utils.eval_protocol import chronological_split
    tr, va, te = chronological_split(meta["S"], 0.7, 0.1, purge_gap=meta["T_in"] + meta["T_out"] - 1)
    X_u = unflatten_history(dataset["X"], meta)
    ts_bundle = hist_mod.extract_dataset_timestamps(dataset, meta)
    ts_kw = slice_causal_timestamps(ts_bundle, train_idx=tr, eval_idx=te)

    for bad_key, bad_val in (
        ("dataset_dict", dataset),
        ("Y_full", dataset["Y"]),
        ("Y_eval", dataset["Y"][te]),
        ("X_raw", X_u),
    ):
        with pytest.raises(TypeError, match=bad_key):
            hist_mod.predict_naive_baseline(
                "persistence",
                X_eval_raw=X_u[te],
                X_input_timestamps=ts_kw["X_input_timestamps"],
                Y_train_raw=dataset["Y"][tr],
                train_target_timestamps=ts_kw["train_target_timestamps"],
                forecast_as_of=ts_kw["forecast_as_of"],
                eval_target_timestamps=ts_kw["eval_target_timestamps"],
                meta=meta,
                M_x_valid=dataset["X_valid"][te],
                M_y_valid=dataset["Y_valid"][tr],
                **{bad_key: bad_val},
            )

    eval_calls = []
    pred_calls = []
    real_eval = hist_mod.evaluate_naive_baseline
    real_pred = hist_mod.predict_naive_baseline

    def _spy_eval(*args, **kwargs):
        eval_calls.append(dict(kwargs))
        return real_eval(*args, **kwargs)

    def _spy_pred(*args, **kwargs):
        pred_calls.append(dict(kwargs))
        return real_pred(*args, **kwargs)

    for mod in (hist_mod, train_mod, ms_mod, ni_mod):
        monkeypatch.setattr(mod, "evaluate_naive_baseline", _spy_eval)
    monkeypatch.setattr(hist_mod, "predict_naive_baseline", _spy_pred)

    part = {
        "partition_id": "iface_check", "params": {"alpha": 1.0},
        "splits": {"train": tr, "val": va, "test": te}, "stats": {},
    }
    train_run_experiment("seasonal_naive", meta, dataset, (False, False, False), frozen_splits=(tr, va, te))
    multiseed_run_once("seasonal_naive", 42, "chrono", meta, dataset, epochs=1, save_checkpoint=False, frozen_splits=(tr, va, te))
    train_on_partition("seasonal_naive", meta, dataset, part)

    assert len(eval_calls) == 3 and len(pred_calls) == 3
    for kw in eval_calls:
        assert kw.get("dataset_dict") is None
        assert kw.get("Y_full") is None
        assert kw.get("X_raw") is None
        assert kw.get("X_eval_raw") is not None and kw["X_eval_raw"].shape[0] == len(te)
        assert kw.get("Y_train_raw") is not None and kw["Y_train_raw"].shape[0] == len(tr)
        assert kw.get("Y_eval") is not None and kw["Y_eval"].shape[0] == len(te)
        for req_ts in ("X_input_timestamps", "train_target_timestamps", "forecast_as_of", "eval_target_timestamps"):
            assert kw.get(req_ts) is not None
    for kw in pred_calls:
        assert "dataset_dict" not in kw and "Y_full" not in kw and "Y_eval" not in kw and "X_raw" not in kw
        assert kw.get("Y_history") is None
        assert kw["X_eval_raw"].shape[0] == len(te)
        assert kw["Y_train_raw"].shape[0] == len(tr)
        assert len(kw["X_input_timestamps"]) == len(te)
        assert len(kw["forecast_as_of"]) == len(te)
        assert len(kw["eval_target_timestamps"]) == len(te)
        assert len(kw["train_target_timestamps"]) == len(tr)


def test_random_split_future_train_label_invariance_and_causal_enforcement(monkeypatch):
    """
    Mandatory Lỗi 3 test:
    1) run_multi_seed CLI defaults --split-modes to ['chrono'].
    2) Random split placing train indices AFTER test cutoffs:
       perturbing future train labels with 1e6 AND NaN leaves predicted tensors identical
       across mean_by_node, persistence (both valid-X and fallback branches), and seasonal_naive
       via predict_naive_baseline, run_multi_seed, train.py, and eval_non_iid.py.
    3) When an eval sample has NO prior causal train label:
       - persistence WITH valid input X succeeds (X permission != Y label permission),
       - persistence WITHOUT valid X and mean_by_node fail loudly with ValueError.
    4) Real random_fixed / random_paired splits via run_multi_seed.run_once never leak future train labels.
    """
    import utils.history as hist_mod
    import scripts.run_multi_seed as ms_mod
    import scripts.train as train_mod
    import scripts.eval_non_iid as ni_mod

    parser = ms_mod.build_arg_parser()
    assert parser.parse_args([]).split_modes == ["chrono"]

    # Build L=24 (60-min cadence) dataset so prior-day seasonal lookup hits early train while future train sits > test origins
    S, N, F, T_in, T_out, interval_min = 40, 3, 2, 2, 2, 60
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "S": S, "interval_min": interval_min,
        "feature_names": ["distractor", "speed_kmh"],
        "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
        "zone_types": ["commercial"], "is_regular_grid": True, "validity_schema_version": "v1",
    }
    snap_vals = torch.zeros(S + T_in + T_out - 1, N, dtype=torch.float32)
    for t in range(snap_vals.shape[0]):
        snap_vals[t, 0] = 10.0 + 0.5 * t
        snap_vals[t, 1] = 20.0 + 0.5 * t
        snap_vals[t, 2] = 30.0 + 0.5 * t

    X = torch.full((S, N, T_in, F), 999.0)
    Y = torch.zeros(S, N, T_out)
    for s in range(S):
        for tin in range(T_in):
            X[s, :, tin, 1] = snap_vals[s + tin]
        for h in range(T_out):
            Y[s, :, h] = snap_vals[s + T_in + h]

    X_valid = torch.ones((S, N, T_in, F), dtype=torch.bool)
    Y_valid = torch.ones((S, N, T_out), dtype=torch.bool)

    tr = [0, 1, 2, 3, 4, 31, 32, 33, 34, 35, 36]
    va = [18, 19]
    te = [28, 26, 27]  # Intentionally unsorted eval order, matching torch.utils.data.random_split
    X_valid[27, 2, :, :] = False
    X_valid[28, 1, :, :] = False
    Y_valid[:5, 1, :] = False  # Node 1 unseen in causal past; valid in future [31..36]!

    ts_rand = _make_window_timestamps(S, T_in, T_out, interval_min)
    base_ds = {
        "A": torch.eye(N), "Z": torch.ones(N, 1),
        "X": X.reshape(S, N, T_in * F), "Y": Y,
        "X_valid": X_valid, "Y_valid": Y_valid,
        "snapshot_timestamps_utc_s": ts_rand["snapshot_timestamps_utc_s"],
        "validity_schema_version": "v1", "time_labels": torch.zeros(S, dtype=torch.long),
    }
    ds_fut_1e6 = dict(base_ds, Y=Y.clone())
    ds_fut_1e6["Y"][31:, :, :] = 1e6
    ds_fut_nan = dict(base_ds, Y=Y.clone())
    ds_fut_nan["Y"][31:, :, :] = float("nan")

    expected_node0_mean = float(Y[:5, 0, :].mean().item())
    expected_node2_mean = float(Y[:5, 2, :].mean().item())
    expected_global_mean = float(torch.cat([Y[:5, 0, :], Y[:5, 2, :]], dim=0).mean().item())
    assert abs(expected_node0_mean - 12.25) < 1e-6 and abs(expected_global_mean - 22.25) < 1e-6

    captured = []
    real_eval = hist_mod.evaluate_naive_baseline

    def _spy_eval(*args, **kwargs):
        pred, tm, zm, diag = real_eval(*args, **kwargs)
        captured.append((pred.clone(), diag))
        return pred, tm, zm, diag

    for mod in (hist_mod, train_mod, ms_mod, ni_mod):
        monkeypatch.setattr(mod, "evaluate_naive_baseline", _spy_eval)

    part = {"partition_id": "nonchrono_random", "params": {"alpha": 1.0}, "splits": {"train": tr, "val": va, "test": te}, "stats": {}}
    ts_b = hist_mod.extract_dataset_timestamps(base_ds, meta)
    ts_kw = slice_causal_timestamps(ts_b, train_idx=tr, eval_idx=te)
    X_u = unflatten_history(base_ds["X"], meta)

    for variant in ("mean_by_node", "persistence", "seasonal_naive"):
        captured.clear()
        p_direct_base, d_direct = hist_mod.predict_naive_baseline(
            variant, X_eval_raw=X_u[te], Y_train_raw=Y[tr], meta=meta,
            M_x_valid=X_valid[te], M_y_valid=Y_valid[tr], **ts_kw,
        )
        p_direct_1e6, _ = hist_mod.predict_naive_baseline(
            variant, X_eval_raw=X_u[te], Y_train_raw=ds_fut_1e6["Y"][tr], meta=meta,
            M_x_valid=X_valid[te], M_y_valid=Y_valid[tr], **ts_kw,
        )
        p_direct_nan, _ = hist_mod.predict_naive_baseline(
            variant, X_eval_raw=X_u[te], Y_train_raw=ds_fut_nan["Y"][tr], meta=meta,
            M_x_valid=X_valid[te], M_y_valid=Y_valid[tr], **ts_kw,
        )
        assert torch.equal(p_direct_base, p_direct_1e6)
        assert torch.equal(p_direct_base, p_direct_nan)

        if variant == "mean_by_node":
            for i_row in range(len(te)):
                assert torch.allclose(p_direct_base[i_row, 0], torch.full((T_out,), expected_node0_mean))
                assert torch.allclose(p_direct_base[i_row, 1], torch.full((T_out,), expected_global_mean))
                assert torch.allclose(p_direct_base[i_row, 2], torch.full((T_out,), expected_node2_mean))
        elif variant == "persistence":
            assert torch.allclose(p_direct_base[0, 1], torch.full((T_out,), expected_global_mean))
            assert torch.allclose(p_direct_base[2, 2], torch.full((T_out,), expected_node2_mean))
            assert torch.allclose(p_direct_base[1, 1], torch.full((T_out,), float(snap_vals[27, 1].item())))
        elif variant == "seasonal_naive":
            assert 0.0 < d_direct["fallback_fraction"] < 1.0

        for ds_cur in (base_ds, ds_fut_1e6, ds_fut_nan):
            train_run_experiment(variant, meta, ds_cur, (False, False, False), frozen_splits=(tr, va, te))
            multiseed_run_once(variant, 42, "chrono", meta, ds_cur, epochs=1, save_checkpoint=False, frozen_splits=(tr, va, te))
            train_on_partition(variant, meta, ds_cur, part)
        assert len(captured) == 9
        for pred_i, _ in captured:
            assert torch.equal(pred_i, p_direct_base)

    # Random split with eval sample 0 BEFORE ALL train labels
    tr_late_only = list(range(10, 35))
    te_with_zero = [0, 26]
    ts_zero_kw = slice_causal_timestamps(ts_b, train_idx=tr_late_only, eval_idx=te_with_zero)
    X_valid_all = torch.ones((S, N, T_in, F), dtype=torch.bool)
    p_pers_0 = hist_mod.predict_naive_baseline(
        "persistence", X_eval_raw=X_u[te_with_zero], Y_train_raw=Y[tr_late_only], meta=meta,
        M_x_valid=X_valid_all[te_with_zero], M_y_valid=Y_valid[tr_late_only], **ts_zero_kw,
    )[0]
    Y_late_nan = Y.clone()
    Y_late_nan[tr_late_only] = float("nan")
    p_pers_0_nan = hist_mod.predict_naive_baseline(
        "persistence", X_eval_raw=X_u[te_with_zero], Y_train_raw=Y_late_nan[tr_late_only], meta=meta,
        M_x_valid=X_valid_all[te_with_zero], M_y_valid=Y_valid[tr_late_only], **ts_zero_kw,
    )[0]
    assert torch.equal(p_pers_0, p_pers_0_nan)

    X_valid_miss0 = X_valid_all.clone()
    X_valid_miss0[0, 0, :, :] = False
    with pytest.raises(ValueError, match="prior to forecast_as_of|causal"):
        hist_mod.predict_naive_baseline(
            "persistence", X_eval_raw=X_u[te_with_zero], Y_train_raw=Y[tr_late_only], meta=meta,
            M_x_valid=X_valid_miss0[te_with_zero], M_y_valid=Y_valid[tr_late_only], **ts_zero_kw,
        )

    with pytest.raises(ValueError, match="forecast_as_of|causal|training labels"):
        hist_mod.predict_naive_baseline(
            "mean_by_node", X_eval_raw=X_u[te_with_zero], Y_train_raw=Y[tr_late_only], meta=meta,
            M_x_valid=X_valid_all[te_with_zero], M_y_valid=Y_valid[tr_late_only], **ts_zero_kw,
        )

    # Exact ts == forecast_as_of boundary check (must exclude >=, keep <)
    tr_bnd = [0, 1, 2, 3, 4, 25]
    te_bnd = [26]
    ts_bnd_kw = slice_causal_timestamps(ts_b, train_idx=tr_bnd, eval_idx=te_bnd)
    y_bnd_1e6 = Y.clone()
    y_bnd_1e6[25, :, 1] = 1e6
    y_bnd_nan = Y.clone()
    y_bnd_nan[25, :, 1] = float("nan")
    for var_bnd in ("mean_by_node", "persistence", "seasonal_naive"):
        p_b0 = hist_mod.predict_naive_baseline(
            var_bnd, X_eval_raw=X_u[te_bnd], Y_train_raw=Y[tr_bnd], meta=meta,
            M_x_valid=X_valid[te_bnd], M_y_valid=Y_valid[tr_bnd], **ts_bnd_kw,
        )[0]
        p_b1 = hist_mod.predict_naive_baseline(
            var_bnd, X_eval_raw=X_u[te_bnd], Y_train_raw=y_bnd_1e6[tr_bnd], meta=meta,
            M_x_valid=X_valid[te_bnd], M_y_valid=Y_valid[tr_bnd], **ts_bnd_kw,
        )[0]
        p_b2 = hist_mod.predict_naive_baseline(
            var_bnd, X_eval_raw=X_u[te_bnd], Y_train_raw=y_bnd_nan[tr_bnd], meta=meta,
            M_x_valid=X_valid[te_bnd], M_y_valid=Y_valid[tr_bnd], **ts_bnd_kw,
        )[0]
        assert torch.equal(p_b0, p_b1) and torch.equal(p_b0, p_b2)

    # Real run_multi_seed.run_once with split_mode='random_fixed' and 'random_paired'
    dummy_ds = torch.utils.data.TensorDataset(torch.arange(S))
    found_seed_ok = None
    found_seed_early_test = None
    for s_cand in range(100):
        tr_c, _, te_c, _ = ms_mod.make_splits(dummy_ds, S, "random_paired", s_cand, meta)
        if min(tr_c) < min(te_c) and max(tr_c) > max(te_c) and found_seed_ok is None:
            found_seed_ok = (s_cand, tr_c, te_c)
        if min(te_c) < min(tr_c) and found_seed_early_test is None:
            found_seed_early_test = (s_cand, tr_c, te_c)
        if found_seed_ok and found_seed_early_test:
            break
    assert found_seed_ok is not None and found_seed_early_test is not None

    s_ok, tr_ok, te_ok = found_seed_ok
    min_te_ok, max_te_ok = min(te_ok), max(te_ok)
    k_min_ok = te_ok.index(min_te_ok)
    ds_ok_base = dict(base_ds, X_valid=X_valid_all, Y_valid=torch.ones((S, N, T_out), dtype=torch.bool))
    ds_ok_1e6 = dict(ds_ok_base, Y=Y.clone())
    ds_ok_nan = dict(ds_ok_base, Y=Y.clone())
    ds_after_all_1e6 = dict(ds_ok_base, Y=Y.clone())
    ds_after_all_nan = dict(ds_ok_base, Y=Y.clone())
    for i_tr in tr_ok:
        if i_tr >= min_te_ok:
            ds_ok_1e6["Y"][i_tr] = 1e6
            ds_ok_nan["Y"][i_tr] = float("nan")
        if i_tr >= max_te_ok:
            ds_after_all_1e6["Y"][i_tr] = 1e6
            ds_after_all_nan["Y"][i_tr] = float("nan")

    for variant in ("mean_by_node", "persistence", "seasonal_naive"):
        captured.clear()
        multiseed_run_once(variant, s_ok, "random_paired", meta, ds_ok_base, epochs=1, save_checkpoint=False)
        multiseed_run_once(variant, s_ok, "random_paired", meta, ds_ok_1e6, epochs=1, save_checkpoint=False)
        multiseed_run_once(variant, s_ok, "random_paired", meta, ds_ok_nan, epochs=1, save_checkpoint=False)
        multiseed_run_once(variant, s_ok, "random_paired", meta, ds_after_all_1e6, epochs=1, save_checkpoint=False)
        multiseed_run_once(variant, s_ok, "random_paired", meta, ds_after_all_nan, epochs=1, save_checkpoint=False)
        assert len(captured) == 5
        assert torch.equal(captured[0][0][k_min_ok], captured[1][0][k_min_ok])
        assert torch.equal(captured[0][0][k_min_ok], captured[2][0][k_min_ok])
        assert torch.equal(captured[0][0], captured[3][0])
        assert torch.equal(captured[0][0], captured[4][0])

    s_early, _, _ = found_seed_early_test
    captured.clear()
    r_p_early = multiseed_run_once("persistence", s_early, "random_paired", meta, ds_ok_base, epochs=1, save_checkpoint=False)
    assert math.isfinite(r_p_early["MAE"])
    with pytest.raises(ValueError, match="forecast_as_of|causal|training labels"):
        multiseed_run_once("mean_by_node", s_early, "random_paired", meta, ds_ok_base, epochs=1, save_checkpoint=False)

    tr_rf, _, te_rf, _ = ms_mod.make_splits(dummy_ds, S, "random_fixed", 42, meta)
    min_te_rf = min(te_rf)
    k_min_rf = te_rf.index(min_te_rf)
    assert max(tr_rf) > min_te_rf
    ds_rf_1e6 = dict(ds_ok_base, Y=Y.clone())
    ds_rf_nan = dict(ds_ok_base, Y=Y.clone())
    for i_tr in tr_rf:
        if i_tr >= min_te_rf:
            ds_rf_1e6["Y"][i_tr] = 1e6
            ds_rf_nan["Y"][i_tr] = float("nan")
    if min(tr_rf) < min_te_rf:
        captured.clear()
        multiseed_run_once("mean_by_node", 42, "random_fixed", meta, ds_ok_base, epochs=1, save_checkpoint=False)
        multiseed_run_once("mean_by_node", 42, "random_fixed", meta, ds_rf_1e6, epochs=1, save_checkpoint=False)
        multiseed_run_once("mean_by_node", 42, "random_fixed", meta, ds_rf_nan, epochs=1, save_checkpoint=False)
        assert torch.equal(captured[0][0][k_min_rf], captured[1][0][k_min_rf])
        assert torch.equal(captured[0][0][k_min_rf], captured[2][0][k_min_rf])
    else:
        with pytest.raises(ValueError, match="forecast_as_of|causal|training labels"):
            multiseed_run_once("mean_by_node", 42, "random_fixed", meta, ds_ok_base, epochs=1, save_checkpoint=False)


# ══════════════════════════════════════════════════════════════════════════════
# 7. SELF-ENFORCING HELPER CONTRACT: MISSING TIMESTAMPS, INPUT X CUTOFF, POSITIVE PAST & GAPS
# ══════════════════════════════════════════════════════════════════════════════
def test_direct_helper_timestamp_requirements_and_no_regular_grid_fallback():
    """
    Step 5 #1 & #12:
    Even when meta['is_regular_grid'] == True:
    - All prediction helpers refuse missing/None/malformed timestamps or forecast_as_of (NO regular-grid synthesis).
    - No public compute_train_only_means bypass exists.
    - All 3 runners reject datasets lacking snapshot_timestamps_utc_s / explicit window timestamps.
    """
    import utils.history as hist_mod

    assert not hasattr(hist_mod, "compute_train_only_means")

    N, F, T_in, T_out = 2, 2, 3, 2
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "S": 4, "interval_min": 15,
        "feature_names": ["f0", "speed_kmh"], "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
        "zone_types": ["commercial"], "is_regular_grid": True, "validity_schema_version": "v1",
    }
    ts_w = _make_window_timestamps(4, T_in, T_out, 15)
    X_e = torch.ones(1, N, T_in, F)
    M_xe = torch.ones(1, N, T_in, F, dtype=torch.bool)
    Y_tr = torch.ones(1, N, T_out)
    M_ytr = torch.ones(1, N, T_out, dtype=torch.bool)
    x_ts = ts_w["input_timestamps"][3:4]
    y_ts = ts_w["target_timestamps"][0:1]
    as_of = ts_w["forecast_as_of"][3:4]
    e_ts = ts_w["target_timestamps"][3:4]

    # Omitting required timestamp/cutoff params raises TypeError; passing None/bad shape/unparseable raises ValueError
    with pytest.raises(TypeError):
        predict_naive_baseline(
            "persistence", X_eval_raw=X_e, Y_train_raw=Y_tr, train_target_timestamps=y_ts,
            forecast_as_of=as_of, eval_target_timestamps=e_ts, meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr,
        )
    with pytest.raises(TypeError):
        predict_naive_baseline(
            "mean_by_node", X_eval_raw=X_e, X_input_timestamps=x_ts, Y_train_raw=Y_tr,
            forecast_as_of=as_of, eval_target_timestamps=e_ts, meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr,
        )
    with pytest.raises(TypeError):
        predict_naive_baseline(
            "mean_by_node", X_eval_raw=X_e, X_input_timestamps=x_ts, Y_train_raw=Y_tr,
            train_target_timestamps=y_ts, eval_target_timestamps=e_ts, meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr,
        )
    with pytest.raises(TypeError):
        persistence_forecast(X_e, M_xe, t_out=T_out, target_feature=1)
    with pytest.raises(TypeError):
        persistence_forecast(
            X_e, M_xe, X_input_timestamps=x_ts, forecast_as_of=as_of, t_out=T_out, target_feature=1
        )
    with pytest.raises(TypeError):
        mean_by_node_forecast(Y_tr, M_ytr)
    with pytest.raises(TypeError):
        compute_causal_train_means(Y_tr, M_ytr)

    for bad_kw in (
        {"X_input_timestamps": None},
        {"train_target_timestamps": None},
        {"forecast_as_of": None},
        {"eval_target_timestamps": None},
        {"X_input_timestamps": torch.ones(1, T_in + 1, dtype=torch.long)},  # wrong shape
        {"train_target_timestamps": torch.ones(1, T_out + 1, dtype=torch.long)},  # wrong shape
        {"forecast_as_of": ["not-a-timestamp"]},  # unparseable
    ):
        call_kw = dict(
            X_eval_raw=X_e, X_input_timestamps=x_ts, Y_train_raw=Y_tr, train_target_timestamps=y_ts,
            forecast_as_of=as_of, eval_target_timestamps=e_ts, meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr,
        )
        call_kw.update(bad_kw)
        with pytest.raises(ValueError):
            predict_naive_baseline("mean_by_node", **call_kw)

    # Runners & extract_dataset_timestamps refuse dataset without real timestamps even if is_regular_grid=True!
    ds_no_ts = {
        "A": torch.eye(N), "Z": torch.ones(N, 1),
        "X": torch.ones(4, N, T_in * F), "Y": torch.ones(4, N, T_out),
        "X_valid": torch.ones(4, N, T_in, F, dtype=torch.bool),
        "Y_valid": torch.ones(4, N, T_out, dtype=torch.bool),
        "validity_schema_version": "v1", "time_labels": torch.zeros(4, dtype=torch.long),
    }
    with pytest.raises(ValueError, match="timestamps|regular-grid"):
        extract_dataset_timestamps(ds_no_ts, meta)
    with pytest.raises(ValueError, match="timestamps|regular-grid"):
        train_run_experiment("persistence", meta, ds_no_ts, (False, False, False), frozen_splits=([0], [1], [3]))
    with pytest.raises(ValueError, match="timestamps|regular-grid"):
        multiseed_run_once("persistence", 42, "chrono", meta, ds_no_ts, epochs=1, save_checkpoint=False, frozen_splits=([0], [1], [3]))
    part_no_ts = {"partition_id": "no_ts", "params": {"alpha": 1.0}, "splits": {"train": [0], "val": [1], "test": [3]}, "stats": {}}
    with pytest.raises(ValueError, match="timestamps|regular-grid"):
        train_on_partition("persistence", meta, ds_no_ts, part_no_ts)


def test_helper_self_filters_future_input_X_and_publication_delay():
    """
    Step 5 #2, #6, #7, #9:
    Target at 09:00 UTC with input window containing [08:00, 08:15, 08:30, 08:45, 09:00, 09:15]:
    - Values at == cutoff (09:00) and > cutoff (09:15) are dropped INSIDE helper; perturbing them to 1e6 / NaN
      leaves predictions identical to the 08:45 observation!
    - Cross-timezone strings ('+07:00' vs 'Z') normalize identically before cutoff comparison.
    - Explicit publication delay (X_available_timestamps >= cutoff) excludes 08:45 even though measured_ts < cutoff.
    """
    N, F, T_in, T_out = 2, 2, 6, 1
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "interval_min": 15,
        "feature_names": ["mask_or_delay", "speed_kmh"],
        "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
    }
    in_ts_iso = [[
        "2026-05-18T08:00:00Z",
        "2026-05-18T08:15:00Z",
        "2026-05-18T08:30:00Z",
        "2026-05-18T15:45:00+07:00",  # == 08:45:00Z (strictly before 09:00:00Z)
        "2026-05-18T16:00:00+07:00",  # == 09:00:00Z (AT cutoff -> MUST be dropped!)
        "2026-05-18T09:15:00Z",       # > cutoff -> MUST be dropped!
    ]]
    cutoff_utc = ["2026-05-18T09:00:00Z"]
    cutoff_plus7 = ["2026-05-18T16:00:00+07:00"]
    eval_tgt = [["2026-05-18T09:00:00Z"]]

    X_eval = torch.tensor([[
        [[0.0, 21.0], [0.0, 22.0], [0.0, 23.0], [0.0, 24.0], [0.0, 99.0], [0.0, 100.0]],
        [[0.0, 31.0], [0.0, 32.0], [0.0, 33.0], [0.0, 34.0], [0.0, 88.0], [0.0, 99.0]],
    ]], dtype=torch.float32)
    M_xe = torch.ones_like(X_eval, dtype=torch.bool)
    # Train labels are in the FUTURE (after cutoff), proving X works without Y when X < cutoff exists!
    Y_fut = torch.full((1, N, T_out), 500.0)
    M_y_fut = torch.ones_like(Y_fut, dtype=torch.bool)
    tr_ts_fut = [["2026-05-18T10:00:00Z"]]

    p_pers_base, _ = persistence_forecast(
        X_eval, M_xe, X_input_timestamps=in_ts_iso,
        Y_train_raw=Y_fut, M_train_y=M_y_fut, train_target_timestamps=tr_ts_fut,
        forecast_as_of=cutoff_utc, t_out=T_out, target_feature=1, return_stats=True,
    )
    p_api_base, _ = predict_naive_baseline(
        "persistence", X_eval_raw=X_eval, X_input_timestamps=in_ts_iso,
        Y_train_raw=Y_fut, train_target_timestamps=tr_ts_fut,
        forecast_as_of=cutoff_utc, eval_target_timestamps=eval_tgt,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_y_fut,
    )
    p_api_tz7, _ = predict_naive_baseline(
        "persistence", X_eval_raw=X_eval, X_input_timestamps=in_ts_iso,
        Y_train_raw=Y_fut, train_target_timestamps=tr_ts_fut,
        forecast_as_of=cutoff_plus7, eval_target_timestamps=eval_tgt,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_y_fut,
    )
    expected_0845 = torch.tensor([[[24.0], [34.0]]])
    assert torch.allclose(p_pers_base, expected_0845)
    assert torch.equal(p_pers_base, p_api_base) and torch.equal(p_api_base, p_api_tz7)

    # Perturb at/after cutoff (09:00 and 09:15) to 1e6 and NaN -> prediction UNCHANGED!
    for bad_v in (1e6, float("nan")):
        X_pert = X_eval.clone()
        X_pert[:, :, 4:, 1] = bad_v
        Y_pert = torch.full_like(Y_fut, bad_v)
        p_pert, _ = predict_naive_baseline(
            "persistence", X_eval_raw=X_pert, X_input_timestamps=in_ts_iso,
            Y_train_raw=Y_pert, train_target_timestamps=tr_ts_fut,
            forecast_as_of=cutoff_utc, eval_target_timestamps=eval_tgt,
            meta=meta, M_x_valid=M_xe, M_y_valid=M_y_fut,
        )
        assert torch.equal(p_pert, expected_0845)

    # Earlier cutoff 08:45 drops 08:45 (== cutoff) and picks 08:30 ([23.0, 33.0])!
    p_0830, _ = predict_naive_baseline(
        "persistence", X_eval_raw=X_eval, X_input_timestamps=in_ts_iso,
        Y_train_raw=Y_fut, train_target_timestamps=tr_ts_fut,
        forecast_as_of=["2026-05-18T08:45:00Z"], eval_target_timestamps=eval_tgt,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_y_fut,
    )
    assert torch.allclose(p_0830, torch.tensor([[[23.0], [33.0]]]))

    # Publication delay: 08:45 measured < 09:00, but published at 09:05 >= 09:00 -> MUST drop 08:45 and pick 08:30!
    avail_delayed = [[
        "2026-05-18T08:05:00Z", "2026-05-18T08:20:00Z", "2026-05-18T08:35:00Z",
        "2026-05-18T09:05:00Z", "2026-05-18T09:10:00Z", "2026-05-18T09:20:00Z",
    ]]
    p_delayed, diag_del = predict_naive_baseline(
        "persistence", X_eval_raw=X_eval, X_input_timestamps=in_ts_iso,
        Y_train_raw=Y_fut, train_target_timestamps=tr_ts_fut,
        forecast_as_of=cutoff_utc, eval_target_timestamps=eval_tgt,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_y_fut,
        X_available_timestamps=avail_delayed,
    )
    assert torch.allclose(p_delayed, torch.tensor([[[23.0], [33.0]]]))
    assert diag_del["availability_assumption"] == "explicit_availability_timestamps_enforced"

    # When valid X only exists >= cutoff (finite 1e6 at 09:00+) and all valid < cutoff masked False + Y is future -> MUST raise!
    M_xe_no_past = torch.zeros_like(M_xe)
    M_xe_no_past[:, :, 4:, :] = True  # only at/after cutoff are True
    with pytest.raises(ValueError, match="prior to forecast_as_of|causal"):
        predict_naive_baseline(
            "persistence", X_eval_raw=X_eval, X_input_timestamps=in_ts_iso,
            Y_train_raw=Y_fut, train_target_timestamps=tr_ts_fut,
            forecast_as_of=cutoff_utc, eval_target_timestamps=eval_tgt,
            meta=meta, M_x_valid=M_xe_no_past, M_y_valid=M_y_fut,
        )


def test_helper_causal_labels_positive_past_change_multiple_cutoffs_and_global_fallback():
    """
    Step 5 #3, #4, #5, #6, #7, #8 (including strict < vs == boundary, unsorted multi-cutoff, and per-node 3D timestamps):
    - Labels at ts with c_early <= ts < c_mid affect c_mid/c_late ONLY, NEVER c_early.
    - Positive control: changing a valid past label < c_early changes predictions at ALL later cutoffs!
    - Per-node timestamps (n_train, N, T_out) work cleanly without silent cross-node broadcasting.
    """
    N, F, T_in, T_out = 2, 1, 1, 1
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "interval_min": 60,
        "feature_names": ["speed_kmh"], "target_feature": 0, "target_name": "speed_kmh", "target_unit": "km/h",
    }
    # Train labels at ts=[100, 199, 200, 350, 500]
    # Node 1 invalid at 100 and 199 -> at cutoff=200 node 1 MUST fall back to causal global mean of node 0 (< 200)!
    Y_tr = torch.tensor([
        [[10.0], [9999.0]],  # ts=100 (node 0 valid; node 1 masked False -> ignored)
        [[20.0], [8888.0]],  # ts=199 == c_early - 1 (node 0 valid -> allowed at c_early=200!)
        [[40.0], [60.0]],    # ts=200 == c_early (EXCLUDED at 200, INCLUDED at 300!)
        [[80.0], [100.0]],   # ts=350 (EXCLUDED at 200 & 300, INCLUDED at 400!)
        [[1e5], [1e5]],      # ts=500 (> all cutoffs -> MUST NEVER affect anything!)
    ], dtype=torch.float32)
    M_y_tr = torch.tensor([
        [[True], [False]],
        [[True], [False]],
        [[True], [True]],
        [[True], [True]],
        [[True], [True]],
    ])
    tr_ts = [[100], [199], [200], [350], [500]]

    # Batch has 3 unsorted cutoffs: [c_late=400, c_early=200, c_mid=300]
    cutoffs = [400, 200, 300]
    X_e = torch.ones(3, N, T_in, F)
    M_xe = torch.ones_like(X_e, dtype=torch.bool)
    x_ts = [[390], [190], [290]]
    e_ts = [[400], [200], [300]]

    pred_base, _ = predict_naive_baseline(
        "mean_by_node", X_eval_raw=X_e, X_input_timestamps=x_ts,
        Y_train_raw=Y_tr, train_target_timestamps=tr_ts,
        forecast_as_of=cutoffs, eval_target_timestamps=e_ts,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_y_tr,
    )
    # Row 1 (cutoff=200): node 0 mean(10, 20)=15; node 1 unseen -> global mean=15!
    assert torch.allclose(pred_base[1], torch.tensor([[15.0], [15.0]]))
    # Row 2 (cutoff=300): node 0 mean(10, 20, 40)=70/3; node 1 mean(60)=60!
    assert torch.allclose(pred_base[2], torch.tensor([[70.0 / 3.0], [60.0]]), atol=1e-5)
    # Row 0 (cutoff=400): node 0 mean(10, 20, 40, 80)=37.5; node 1 mean(60, 100)=80!
    assert torch.allclose(pred_base[0], torch.tensor([[37.5], [80.0]]))

    # Hidden labels (< cutoff) & future label (ts=500 >= max cutoff) -> 1e6/NaN leaves ALL predictions identical!
    for v in (1e6, float("nan")):
        Y_hid_fut = Y_tr.clone()
        Y_hid_fut[0, 1, 0] = v
        Y_hid_fut[1, 1, 0] = v
        Y_hid_fut[4, :, :] = v
        p_hf = predict_naive_baseline(
            "mean_by_node", X_eval_raw=X_e, X_input_timestamps=x_ts,
            Y_train_raw=Y_hid_fut, train_target_timestamps=tr_ts,
            forecast_as_of=cutoffs, eval_target_timestamps=e_ts,
            meta=meta, M_x_valid=M_xe, M_y_valid=M_y_tr,
        )[0]
        assert torch.equal(p_hf, pred_base)

    # Intermediate label ts=200 perturbed -> cutoff=200 (row 1) MUST NOT change; cutoff=300 (row 2) & cutoff=400 (row 0) MUST change!
    Y_mid = Y_tr.clone()
    Y_mid[2, 0, 0] = 100.0
    p_mid = predict_naive_baseline(
        "mean_by_node", X_eval_raw=X_e, X_input_timestamps=x_ts,
        Y_train_raw=Y_mid, train_target_timestamps=tr_ts,
        forecast_as_of=cutoffs, eval_target_timestamps=e_ts,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_y_tr,
    )[0]
    assert torch.equal(p_mid[1], pred_base[1])
    assert not torch.equal(p_mid[2], pred_base[2]) and not torch.equal(p_mid[0], pred_base[0])

    # Positive control: changing valid past label ts=199 (< all cutoffs!) changes ALL 3 cutoffs!
    Y_past = Y_tr.clone()
    Y_past[1, 0, 0] = 30.0  # row 1 becomes mean(10, 30) = 20.0
    p_past = predict_naive_baseline(
        "mean_by_node", X_eval_raw=X_e, X_input_timestamps=x_ts,
        Y_train_raw=Y_past, train_target_timestamps=tr_ts,
        forecast_as_of=cutoffs, eval_target_timestamps=e_ts,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_y_tr,
    )[0]
    assert torch.allclose(p_past[1], torch.tensor([[20.0], [20.0]]))
    for r in (0, 1, 2):
        assert not torch.equal(p_past[r], pred_base[r])

    # Cutoff == 100 (equal to earliest valid train ts) -> zero prior global causal labels -> MUST raise!
    with pytest.raises(ValueError, match="forecast_as_of|causal"):
        predict_naive_baseline(
            "mean_by_node", X_eval_raw=X_e[:1], X_input_timestamps=x_ts[:1],
            Y_train_raw=Y_tr, train_target_timestamps=tr_ts,
            forecast_as_of=[100], eval_target_timestamps=[[100]],
            meta=meta, M_x_valid=M_xe[:1], M_y_valid=M_y_tr,
        )

    # Per-node 3D train_target_timestamps (n_train=2, N=2, T_out=1):
    # At cutoff=250: node 0 has ts=[100 (10.0), 300 (future 1e6)], node 1 has ts=[150 (50.0), 200 (70.0)]
    ts_tr_3d = torch.tensor([[[100], [150]], [[300], [200]]], dtype=torch.long)
    Y_tr_3d = torch.tensor([[[10.0], [50.0]], [[1e6], [70.0]]])
    p_3d = predict_naive_baseline(
        "mean_by_node", X_eval_raw=X_e[:1], X_input_timestamps=x_ts[:1],
        Y_train_raw=Y_tr_3d, train_target_timestamps=ts_tr_3d,
        forecast_as_of=[250], eval_target_timestamps=[[250]],
        meta=meta, M_x_valid=M_xe[:1], M_y_valid=torch.ones_like(Y_tr_3d, dtype=torch.bool),
    )[0]
    assert torch.allclose(p_3d, torch.tensor([[[10.0], [60.0]]]))


def test_helper_seasonal_irregular_gaps_permissions_and_positive_lookup():
    """
    Step 5 #10 & #11:
    Irregular/gapped timeline where sample indices do NOT match 24h lag steps:
    - Seasonal source ts = target_ts - 86400s hits an arbitrary earlier sample index and ignores sample index arithmetic.
    - Covers valid lookup, positive past change, missing source, forbidden source (M_y_valid/M_history_access),
      and causal future boundary >= forecast_as_of.
    """
    N, F, T_in, T_out = 2, 1, 2, 2
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "interval_min": 60,
        "feature_names": ["speed_kmh"], "target_feature": 0, "target_name": "speed_kmh", "target_unit": "km/h",
    }
    base = 1_700_000_000
    H = 3600
    # Irregular train timestamps (huge gaps between samples!):
    # sample 0 targets: [base+2h, base+5h]   -> matches Day2 [base+26h, base+29h] - 24h!
    # sample 1 targets: [base+10h, base+18h]
    # sample 2 targets (FUTURE relative to cutoff base+26h): [base+26h, base+28h]
    tr_ts = [
        [base + 2 * H, base + 5 * H],
        [base + 10 * H, base + 18 * H],
        [base + 26 * H, base + 28 * H],
    ]
    Y_tr = torch.tensor([
        [[41.0, 42.0], [51.0, 52.0]],   # base+2h, base+5h
        [[61.0, 62.0], [71.0, 72.0]],   # causal past mean contribution
        [[1e6, 1e6], [1e6, 1e6]],       # future relative to cutoff base+26h -> MUST be excluded!
    ], dtype=torch.float32)
    M_y_tr = torch.tensor([
        [[True, True], [False, True]],  # node 1 missing/invalid at base+2h!
        [[True, True], [True, True]],
        [[True, True], [True, True]],
    ])

    # Eval sample at Day 2 cutoff = base+26h, targets = [base+26h (hit base+2h), base+30h (MISS: base+6h absent!)]
    eval_ts = [[base + 26 * H, base + 30 * H]]
    cutoff = [base + 26 * H]
    X_e = torch.tensor([[[[12.0], [14.0]], [[22.0], [24.0]]]], dtype=torch.float32)  # last obs at base+25h = 14.0, 24.0
    x_ts = [[base + 23 * H, base + 25 * H]]
    M_xe = torch.ones_like(X_e, dtype=torch.bool)

    p_seas, diag = predict_naive_baseline(
        "seasonal_naive", X_eval_raw=X_e, X_input_timestamps=x_ts,
        Y_train_raw=Y_tr, train_target_timestamps=tr_ts,
        forecast_as_of=cutoff, eval_target_timestamps=eval_ts,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_y_tr,
    )
    # h=0 (target=base+26h -> src=base+2h): node 0 hits 41.0; node 1 masked False -> falls back to persistence 24.0!
    # h=1 (target=base+30h -> src=base+6h, NOT in train): both nodes fall back to persistence [14.0, 24.0]!
    assert torch.allclose(p_seas, torch.tensor([[[41.0, 14.0], [24.0, 24.0]]]))
    assert diag["counts"]["seasonal_lookup"] == 1

    # Positive control: change permitted seasonal source at base+2h -> prediction updates to new value!
    Y_tr_pos = Y_tr.clone()
    Y_tr_pos[0, 0, 0] = 77.5
    p_seas_pos = predict_naive_baseline(
        "seasonal_naive", X_eval_raw=X_e, X_input_timestamps=x_ts,
        Y_train_raw=Y_tr_pos, train_target_timestamps=tr_ts,
        forecast_as_of=cutoff, eval_target_timestamps=eval_ts,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_y_tr,
    )[0]
    assert torch.allclose(p_seas_pos, torch.tensor([[[77.5, 14.0], [24.0, 24.0]]]))

    # Missing X + missing seasonal at h=1 -> falls back to causal node mean strictly from < base+26h (mean(41,42,61,62)=51.5, NOT future 1e6!)
    M_xe_miss = torch.zeros_like(M_xe)
    p_seas_fb = predict_naive_baseline(
        "seasonal_naive", X_eval_raw=X_e, X_input_timestamps=x_ts,
        Y_train_raw=Y_tr, train_target_timestamps=tr_ts,
        forecast_as_of=cutoff, eval_target_timestamps=eval_ts,
        meta=meta, M_x_valid=M_xe_miss, M_y_valid=M_y_tr,
    )[0]
    # Node 1 causal valid train labels < base+26h: [52.0, 71.0, 72.0] -> mean = 65.0
    assert torch.allclose(p_seas_fb, torch.tensor([[[41.0, 51.5], [65.0, 65.0]]]))


def test_runners_causal_positive_past_control_and_missing_timestamp_rejection(monkeypatch):
    """
    Step 6 positive control across all 3 runners (including random_fixed / random_paired):
    - Changing a valid past train label (< earliest test cutoff) CHANGES the predicted tensor across runners.
    - Missing timestamps on dataset cause all 3 runners to fail loudly.
    """
    import utils.history as hist_mod
    import scripts.train as train_mod
    import scripts.run_multi_seed as ms_mod
    import scripts.eval_non_iid as ni_mod

    S, N, F, T_in, T_out, interval_min = 40, 2, 2, 2, 2, 60
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "S": S, "interval_min": interval_min,
        "feature_names": ["d", "speed_kmh"], "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
        "zone_types": ["commercial"], "is_regular_grid": True, "validity_schema_version": "v1",
    }
    ts_w = _make_window_timestamps(S, T_in, T_out, interval_min)
    X = torch.full((S, N, T_in, F), 15.0)
    Y = torch.full((S, N, T_out), 20.0)
    ds = {
        "A": torch.eye(N), "Z": torch.ones(N, 1),
        "X": X.reshape(S, N, T_in * F), "Y": Y,
        "X_valid": torch.ones((S, N, T_in, F), dtype=torch.bool),
        "Y_valid": torch.ones((S, N, T_out), dtype=torch.bool),
        "snapshot_timestamps_utc_s": ts_w["snapshot_timestamps_utc_s"],
        "validity_schema_version": "v1", "time_labels": torch.zeros(S, dtype=torch.long),
    }

    # Include sample 0 in train, test at [26, 27] (note 26 - 24h prior lookup hits snapshot 4 in tr=[0, 2])
    tr = [0, 1, 2, 3, 35, 36]
    va = [15, 16]
    te = [27, 26]
    part = {"partition_id": "pos_ctrl", "params": {"alpha": 1.0}, "splits": {"train": tr, "val": va, "test": te}, "stats": {}}

    preds = []
    real_eval = hist_mod.evaluate_naive_baseline

    def _spy_eval(*args, **kwargs):
        p, tm, zm, diag = real_eval(*args, **kwargs)
        preds.append(p.clone())
        return p, tm, zm, diag

    for mod in (hist_mod, train_mod, ms_mod, ni_mod):
        monkeypatch.setattr(mod, "evaluate_naive_baseline", _spy_eval)

    # Perturb valid past label at tr=[2] (snapshot 4 = 26-24h+0 -> changes both mean_by_node and seasonal_naive!)
    ds_past = dict(ds, Y=Y.clone())
    ds_past["Y"][2, :, 0] = 80.0
    for variant in ("mean_by_node", "seasonal_naive"):
        preds.clear()
        train_run_experiment(variant, meta, ds, (False, False, False), frozen_splits=(tr, va, te))
        multiseed_run_once(variant, 42, "chrono", meta, ds, epochs=1, save_checkpoint=False, frozen_splits=(tr, va, te))
        train_on_partition(variant, meta, ds, part)
        train_run_experiment(variant, meta, ds_past, (False, False, False), frozen_splits=(tr, va, te))
        multiseed_run_once(variant, 42, "chrono", meta, ds_past, epochs=1, save_checkpoint=False, frozen_splits=(tr, va, te))
        train_on_partition(variant, meta, ds_past, part)
        assert len(preds) == 6
        for i_r in range(3):
            assert not torch.equal(preds[i_r], preds[i_r + 3]), f"{variant} runner {i_r} ignored valid past label change!"


def test_fallback_apis_reject_unverified_precomputed_fallbacks_and_forged_context():
    """
    Causal contract hardening:
    - persistence_forecast and seasonal_naive_forecast reject precomputed fallback kwargs (TypeError)
      and always compute causal fallbacks internally from raw inputs/labels and timestamps.
    - naive_forecast refuses manually instantiated BaselineForecastContext without factory token (PermissionError).
    - Persistence orders latest available observation strictly by measurement timestamp (not publication timestamp).
    """
    N, F, T_in, T_out = 2, 2, 3, 1
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "interval_min": 60,
        "feature_names": ["aux", "speed_kmh"],
        "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
    }
    ts_w = _make_window_timestamps(4, T_in, T_out, 60)
    X_e = torch.tensor([
        [[[0.0, 10.0], [0.0, 20.0], [0.0, 30.0]],
         [[0.0, 11.0], [0.0, 21.0], [0.0, 31.0]]],
    ], dtype=torch.float32)
    M_xe = torch.ones_like(X_e, dtype=torch.bool)
    Y_tr = torch.tensor([[[100.0], [200.0]]], dtype=torch.float32)
    M_ytr = torch.ones_like(Y_tr, dtype=torch.bool)
    x_ts = ts_w["input_timestamps"][2:3]
    y_ts = ts_w["target_timestamps"][0:1]
    as_of = ts_w["forecast_as_of"][2:3]
    e_ts = ts_w["target_timestamps"][2:3]

    # 1. Precomputed fallback parameters MUST be rejected with TypeError
    with pytest.raises(TypeError):
        persistence_forecast(
            X_e, M_xe,
            X_input_timestamps=x_ts,
            Y_train_raw=Y_tr, M_train_y=M_ytr, train_target_timestamps=y_ts,
            forecast_as_of=as_of, t_out=T_out, target_feature=1,
            train_node_fallback=torch.tensor([999.0, 999.0]),
        )
    with pytest.raises(TypeError):
        persistence_forecast(
            X_e, M_xe,
            X_input_timestamps=x_ts,
            Y_train_raw=Y_tr, M_train_y=M_ytr, train_target_timestamps=y_ts,
            forecast_as_of=as_of, t_out=T_out, target_feature=1,
            global_train_fallback=999.0,
        )

    store = HistoricalLabelStore.from_windowed_history(
        Y_tr, valid_mask=M_ytr, permitted_mask=M_ytr,
        target_timestamps=y_ts, history_policy="train_only",
    )
    with pytest.raises(TypeError):
        seasonal_naive_forecast(
            history_store=store,
            X_eval=X_e, M_x_eval=M_xe, X_input_timestamps=x_ts,
            Y_train_raw=Y_tr, M_train_y=M_ytr, train_target_timestamps=y_ts,
            forecast_as_of=as_of, eval_target_timestamps=e_ts,
            target_feature=1, t_out=T_out,
            fallback=torch.full((1, N, T_out), 999.0),
        )
    with pytest.raises(TypeError):
        seasonal_naive_forecast(
            history_store=store,
            X_eval=X_e, M_x_eval=M_xe, X_input_timestamps=x_ts,
            Y_train_raw=Y_tr, M_train_y=M_ytr, train_target_timestamps=y_ts,
            forecast_as_of=as_of, eval_target_timestamps=e_ts,
            target_feature=1, t_out=T_out,
            fallback_branch_codes=torch.ones((1, N), dtype=torch.long),
        )

    # 2. Forged / manually instantiated BaselineForecastContext MUST be rejected by naive_forecast
    forged_ctx = BaselineForecastContext(
        X_eval=X_e,
        M_x_eval=M_xe[:, :, :, 1],
        X_input_timestamps=x_ts.unsqueeze(1).expand(1, N, T_in),
        Y_train_obs=Y_tr,
        M_train_y=M_ytr,
        train_target_timestamps=y_ts.unsqueeze(1).expand(1, N, T_out),
        history_store=store,
        forecast_as_of=as_of,
        eval_target_timestamps=e_ts.unsqueeze(1).expand(1, N, T_out),
        meta=meta,
        history_policy="train_only",
    )
    for variant in ("persistence", "mean_by_node", "seasonal_naive"):
        with pytest.raises(PermissionError):
            naive_forecast(variant, forged_ctx)

    forged_with_fake_token = BaselineForecastContext(
        X_eval=X_e,
        M_x_eval=M_xe[:, :, :, 1],
        X_input_timestamps=x_ts.unsqueeze(1).expand(1, N, T_in),
        Y_train_obs=Y_tr,
        M_train_y=M_ytr,
        train_target_timestamps=y_ts.unsqueeze(1).expand(1, N, T_out),
        history_store=store,
        forecast_as_of=as_of,
        eval_target_timestamps=e_ts.unsqueeze(1).expand(1, N, T_out),
        meta=meta,
        history_policy="train_only",
        _context_token=object(),
    )
    with pytest.raises(PermissionError):
        naive_forecast("persistence", forged_with_fake_token)

    # 3. Direct persistence & seasonal calls compute causal fallback internally & block future/disallowed Y
    # Missing X, valid past train label (50.0, 70.0) + future/disallowed (1e6) -> falls back strictly to causal Y_train
    Y_mix = torch.tensor([
        [[50.0], [1e6]],     # ts < cutoff (node 1 disallowed via M_train_access -> global mean=50.0)
        [[1e6], [1e6]],      # ts >= cutoff -> MUST be excluded internally
    ], dtype=torch.float32)
    M_y_mix = torch.ones_like(Y_mix, dtype=torch.bool)
    M_tr_access = torch.tensor([[[True], [False]], [[True], [True]]])
    y_ts_mix = torch.stack([ts_w["target_timestamps"][0], ts_w["target_timestamps"][3]], dim=0)
    M_xe_none = torch.zeros_like(X_e, dtype=torch.bool)

    p_int, st_int = persistence_forecast(
        X_e, M_xe_none, X_input_timestamps=x_ts,
        Y_train_raw=Y_mix, M_train_y=M_y_mix, train_target_timestamps=y_ts_mix,
        M_train_access=M_tr_access,
        forecast_as_of=as_of, t_out=T_out, target_feature=1, return_stats=True,
    )
    assert torch.allclose(p_int, torch.full((1, N, T_out), 50.0))
    assert st_int["counts"]["node_train_mean"] == 1
    assert st_int["counts"]["global_train_mean"] == 1

    # No valid X and no causal Y before cutoff -> MUST raise ValueError in both helpers
    y_ts_future_only = ts_w["target_timestamps"][3:4]
    with pytest.raises(ValueError, match="prior to forecast_as_of"):
        persistence_forecast(
            X_e, M_xe_none, X_input_timestamps=x_ts,
            Y_train_raw=Y_tr, M_train_y=M_ytr, train_target_timestamps=y_ts_future_only,
            forecast_as_of=as_of, t_out=T_out, target_feature=1,
        )
    empty_store = HistoricalLabelStore.from_windowed_history(
        Y_tr, valid_mask=torch.zeros_like(M_ytr), permitted_mask=M_ytr,
        target_timestamps=y_ts, history_policy="train_only",
    )
    with pytest.raises(ValueError, match="Seasonal lookup missed|prior to forecast_as_of"):
        seasonal_naive_forecast(
            history_store=empty_store,
            X_eval=X_e, M_x_eval=M_xe_none, X_input_timestamps=x_ts,
            Y_train_raw=Y_tr, M_train_y=M_ytr, train_target_timestamps=y_ts_future_only,
            forecast_as_of=as_of, eval_target_timestamps=e_ts,
            target_feature=1, t_out=T_out,
        )

    # 4. Persistence selects latest observation ordered by MEASUREMENT ts, NOT publication ts
    x_meas_order = [["2026-05-18T08:00:00Z", "2026-05-18T08:30:00Z", "2026-05-18T08:45:00Z"]]
    # Notice 08:30 was published LATE at 08:55 (after 08:45 published at 08:50), both released before 09:00
    x_avail_order = [["2026-05-18T08:05:00Z", "2026-05-18T08:55:00Z", "2026-05-18T08:50:00Z"]]
    X_order = torch.tensor([
        [[[0.0, 10.0], [0.0, 333.0], [0.0, 24.0]],
         [[0.0, 11.0], [0.0, 444.0], [0.0, 34.0]]],
    ], dtype=torch.float32)
    p_meas_order = persistence_forecast(
        X_order, torch.ones_like(X_order, dtype=torch.bool),
        X_input_timestamps=x_meas_order,
        X_available_timestamps=x_avail_order,
        Y_train_raw=Y_tr, M_train_y=M_ytr, train_target_timestamps=y_ts,
        forecast_as_of=["2026-05-18T09:00:00Z"], t_out=T_out, target_feature=1,
    )
    assert torch.allclose(p_meas_order, torch.tensor([[[24.0], [34.0]]]))


def test_seasonal_lookup_uses_measurement_ts_and_separates_availability_cutoff():
    """
    Seasonal lookup MUST key strictly by measurement timestamp and enforce availability
    timestamp ONLY as a release gate (< forecast_as_of):
    - Historical label measured at Day 1 09:00 (value=42.0) and published at Day 1 09:05:
      * For target Day 2 09:00:
        - forecast_as_of = Day 1 09:10 (> avail 09:05): HITS seasonal key 09:00 -> 42.0!
        - forecast_as_of = Day 2 09:00 (> avail 09:05): HITS seasonal key 09:00 -> 42.0!
        - forecast_as_of = Day 1 09:05 (== avail 09:05): EXCLUDED -> falls back causally!
        - forecast_as_of = Day 1 09:02 (< avail 09:05): EXCLUDED -> falls back causally!
    - Verified across: train_only, rolling_origin, from_canonical_observations (1D & 2D avail),
      shared (S, T_out) and per-node 3D (S, N, T_out) timestamps, and all 3 runners via dataset
      `target_available_timestamps_utc_s` without sample-index lag arithmetic.
    """
    N, F, T_in, T_out = 2, 1, 2, 1
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "interval_min": 15,
        "feature_names": ["speed_kmh"],
        "target_feature": 0, "target_name": "speed_kmh", "target_unit": "km/h",
    }

    # Timestamps (UTC): Day 1 08:00 (baseline causal train label), Day 1 09:00 (seasonal source, delayed to 09:05)
    t_d1_0800 = "2026-05-18T08:00:00Z"
    t_d1_0900 = "2026-05-18T09:00:00Z"
    t_d1_0905 = "2026-05-18T09:05:00Z"
    t_d1_0902 = "2026-05-18T09:02:00Z"
    t_d1_0910 = "2026-05-18T09:10:00Z"
    t_d2_0900 = "2026-05-19T09:00:00Z"

    from utils.history import parse_timestamp_seconds
    s_d1_0900 = parse_timestamp_seconds(t_d1_0900)
    s_d1_0902 = parse_timestamp_seconds(t_d1_0902)
    s_d1_0905 = parse_timestamp_seconds(t_d1_0905)
    s_d1_0910 = parse_timestamp_seconds(t_d1_0910)

    # Train windows: sample 0 at 08:00 (val=10/12, avail=08:00), sample 1 measured at 09:00 (val=42/44, avail=09:05)
    Y_tr_shared = torch.tensor([[[10.0], [12.0]], [[42.0], [44.0]]], dtype=torch.float32)
    M_ytr = torch.ones_like(Y_tr_shared, dtype=torch.bool)
    tr_meas_2d = [[t_d1_0800], [t_d1_0900]]
    tr_avail_2d = [[t_d1_0800], [t_d1_0905]]

    # 1. Shared (S, T_out) + from_canonical_observations (1D & 2D avail)
    store_shared = HistoricalLabelStore.from_windowed_history(
        Y_tr_shared, valid_mask=M_ytr, permitted_mask=M_ytr,
        target_timestamps=tr_meas_2d, available_timestamps=tr_avail_2d,
        history_policy="train_only", interval_min=15,
    )
    assert store_shared.lookup(s_d1_0900, 0, forecast_as_of=s_d1_0910) == (42.0, True)
    assert store_shared.lookup(s_d1_0905, 0, forecast_as_of=s_d1_0910)[1] is False  # NOT keyed by avail ts!
    assert store_shared.lookup(s_d1_0900, 0, forecast_as_of=s_d1_0905)[1] is False  # avail == cutoff excluded!
    assert store_shared.lookup(s_d1_0900, 0, forecast_as_of=s_d1_0902)[1] is False  # avail > cutoff excluded!

    canon_1d = HistoricalLabelStore.from_canonical_observations(
        [t_d1_0800, t_d1_0900],
        Y_tr_shared.squeeze(-1),
        valid_mask=torch.ones((2, N), dtype=torch.bool),
        permitted_mask=torch.ones((2, N), dtype=torch.bool),
        available_timestamps=[t_d1_0800, t_d1_0905],
        history_policy="rolling_origin",
    )
    assert canon_1d.lookup(s_d1_0900, 1, forecast_as_of=s_d1_0910) == (44.0, True)
    assert canon_1d.lookup(s_d1_0900, 1, forecast_as_of=s_d1_0905)[1] is False

    # Per-node 2D availability in from_canonical_observations: node 0 avail=09:05, node 1 avail=09:15
    canon_2d = HistoricalLabelStore.from_canonical_observations(
        [t_d1_0800, t_d1_0900],
        Y_tr_shared.squeeze(-1),
        valid_mask=torch.ones((2, N), dtype=torch.bool),
        permitted_mask=torch.ones((2, N), dtype=torch.bool),
        available_timestamps=[[t_d1_0800, t_d1_0800], [t_d1_0905, "2026-05-18T09:15:00Z"]],
        history_policy="rolling_origin",
    )
    assert canon_2d.lookup(s_d1_0900, 0, forecast_as_of=s_d1_0910) == (42.0, True)
    assert canon_2d.lookup(s_d1_0900, 1, forecast_as_of=s_d1_0910)[1] is False
    assert store_shared.fingerprint() != canon_2d.fingerprint()

    # 2. End-to-end predict_naive_baseline & direct seasonal_naive_forecast:
    # Eval target is Day 2 09:00; source lookup is Day 1 09:00.
    # Input X is at 07:45 / 08:00 (20.0, 22.0) -> persistence fallback when seasonal excluded.
    X_ev = torch.tensor([[[[18.0], [20.0]], [[19.0], [22.0]]]], dtype=torch.float32)
    M_xe = torch.ones_like(X_ev, dtype=torch.bool)
    x_ts_ev = [["2026-05-18T07:45:00Z", t_d1_0800]]
    eval_tgt_ev = [[t_d2_0900]]

    # Case A: cutoff = 09:10 (> avail 09:05) -> MUST HIT seasonal lookup at measurement key 09:00 -> [42.0, 44.0]!
    p_hit_0910, d_hit_0910 = predict_naive_baseline(
        "seasonal_naive",
        X_eval_raw=X_ev, X_input_timestamps=x_ts_ev,
        Y_train_raw=Y_tr_shared, train_target_timestamps=tr_meas_2d,
        train_available_timestamps=tr_avail_2d,
        forecast_as_of=[t_d1_0910], eval_target_timestamps=eval_tgt_ev,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr, history_policy="train_only",
    )
    assert torch.allclose(p_hit_0910, torch.tensor([[[42.0], [44.0]]]))
    assert d_hit_0910["counts"]["seasonal_lookup"] == 2
    assert d_hit_0910["availability_assumption"] == "explicit_availability_timestamps_enforced"

    # Also verify Day 2 09:00 forecast_as_of hits 42.0 / 44.0 when avail=09:05 Day 1
    p_hit_d2, d_hit_d2 = predict_naive_baseline(
        "seasonal_naive",
        X_eval_raw=X_ev, X_input_timestamps=x_ts_ev,
        Y_train_raw=Y_tr_shared, train_target_timestamps=tr_meas_2d,
        train_available_timestamps=tr_avail_2d,
        forecast_as_of=[t_d2_0900], eval_target_timestamps=eval_tgt_ev,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr, history_policy="train_only",
    )
    assert torch.allclose(p_hit_d2, torch.tensor([[[42.0], [44.0]]]))
    assert d_hit_d2["counts"]["seasonal_lookup"] == 2

    # Case B: cutoff = 09:05 (== avail) and 09:02 (< avail) -> MUST EXCLUDE delayed 09:00 label & fall back!
    for block_cutoff in (t_d1_0905, t_d1_0902):
        p_blk, d_blk = predict_naive_baseline(
            "seasonal_naive",
            X_eval_raw=X_ev, X_input_timestamps=x_ts_ev,
            Y_train_raw=Y_tr_shared, train_target_timestamps=tr_meas_2d,
            train_available_timestamps=tr_avail_2d,
            forecast_as_of=[block_cutoff], eval_target_timestamps=eval_tgt_ev,
            meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr, history_policy="train_only",
        )
        assert torch.allclose(p_blk, torch.tensor([[[20.0], [22.0]]]))
        assert d_blk["counts"]["seasonal_lookup"] == 0
        # Perturbing unreleased delayed label at 09:00 to 1e6 or NaN MUST NOT change prediction
        for bad_val in (1e6, float("nan")):
            Y_pert = Y_tr_shared.clone()
            Y_pert[1] = bad_val
            p_pert, _ = predict_naive_baseline(
                "seasonal_naive",
                X_eval_raw=X_ev, X_input_timestamps=x_ts_ev,
                Y_train_raw=Y_pert, train_target_timestamps=tr_meas_2d,
                train_available_timestamps=tr_avail_2d,
                forecast_as_of=[block_cutoff], eval_target_timestamps=eval_tgt_ev,
                meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr, history_policy="train_only",
            )
            assert torch.equal(p_pert, p_blk)

    # Case C: Omitting availability timestamps preserves documented default assumption & still keys by meas ts
    p_no_avail, d_no_avail = predict_naive_baseline(
        "seasonal_naive",
        X_eval_raw=X_ev, X_input_timestamps=x_ts_ev,
        Y_train_raw=Y_tr_shared, train_target_timestamps=tr_meas_2d,
        forecast_as_of=[t_d1_0905], eval_target_timestamps=eval_tgt_ev,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr, history_policy="train_only",
    )
    assert torch.allclose(p_no_avail, torch.tensor([[[42.0], [44.0]]]))
    assert d_no_avail["availability_assumption"] == "observation_measured_ts_assumed_available_at_ts"

    # 3. rolling_origin policy with explicit history_available_timestamps & per-node mixed avail
    # Node 0 avail=09:05 (< 09:10 -> HIT 55.0), Node 1 avail=09:20 (>= 09:10 -> EXCLUDED, falls back to 22.0)
    Y_hist_ro = torch.tensor([[[10.0], [12.0]], [[55.0], [66.0]]], dtype=torch.float32)
    M_hist_ro = torch.ones_like(Y_hist_ro, dtype=torch.bool)
    hist_avail_3d = [
        [[t_d1_0800], [t_d1_0800]],
        [[t_d1_0905], ["2026-05-18T09:20:00Z"]],
    ]
    p_ro, d_ro = predict_naive_baseline(
        "seasonal_naive",
        X_eval_raw=X_ev, X_input_timestamps=x_ts_ev,
        Y_train_raw=Y_tr_shared[:1], train_target_timestamps=tr_meas_2d[:1],
        train_available_timestamps=tr_avail_2d[:1],
        Y_history=Y_hist_ro, history_target_timestamps=tr_meas_2d,
        history_available_timestamps=hist_avail_3d, M_history_access=M_hist_ro,
        forecast_as_of=[t_d1_0910], eval_target_timestamps=eval_tgt_ev,
        meta=meta, M_x_valid=M_xe, M_y_valid=M_ytr[:1], history_policy="rolling_origin",
    )
    assert torch.allclose(p_ro, torch.tensor([[[55.0], [22.0]]]))
    assert d_ro["counts"]["seasonal_lookup"] == 1
    assert d_ro["availability_assumption"] == "explicit_availability_timestamps_enforced"

    # Per-node 3D target_timestamps & 3D available_timestamps in from_windowed_history + direct seasonal_naive_forecast
    tr_meas_3d = [[["2026-05-18T08:00:00Z"], ["2026-05-18T08:00:00Z"]],
                  [[t_d1_0900], ["2026-05-18T09:00:00Z"]]]
    store_3d = HistoricalLabelStore.from_windowed_history(
        Y_hist_ro, valid_mask=M_hist_ro, permitted_mask=M_hist_ro,
        target_timestamps=tr_meas_3d, available_timestamps=hist_avail_3d,
        history_policy="train_only", interval_min=15,
    )
    p_dir_3d = seasonal_naive_forecast(
        history_store=store_3d,
        X_eval=X_ev, M_x_eval=M_xe, X_input_timestamps=x_ts_ev,
        Y_train_raw=Y_tr_shared[:1], M_train_y=M_ytr[:1], train_target_timestamps=tr_meas_2d[:1],
        forecast_as_of=[t_d1_0910], eval_target_timestamps=eval_tgt_ev,
        target_feature=0, t_out=T_out,
    )
    assert torch.allclose(p_dir_3d, torch.tensor([[[55.0], [22.0]]]))

    # 4. End-to-end dataset target_available_timestamps_utc_s through ALL 3 runners (no sample-index lag)
    S_r, N_r, F_r, T_in_r, T_out_r, interval_r = 30, 2, 2, 2, 1, 60
    meta_r = {
        "N": N_r, "K": 1, "F": F_r, "T_in": T_in_r, "T_out": T_out_r, "S": S_r, "interval_min": interval_r,
        "feature_names": ["d", "speed_kmh"], "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
        "zone_types": ["commercial"], "is_regular_grid": True, "validity_schema_version": "v1",
    }
    ts_r = _make_window_timestamps(S_r, T_in_r, T_out_r, interval_r)
    X_r = torch.full((S_r, N_r, T_in_r, F_r), 15.0)
    Y_r = torch.full((S_r, N_r, T_out_r), 20.0)
    # Train sample 0 target is exactly 24h before test sample 24 target (since 60 min * 24 = 1 day)!
    assert int(ts_r["target_timestamps"][24, 0].item()) - ONE_DAY_SECONDS == int(ts_r["target_timestamps"][0, 0].item())
    Y_r[0, :, 0] = 77.0  # distinctive seasonal source for sample 24
    # Publish sample 0 target 30h late (BEFORE? NO -> AFTER test sample 24's forecast_as_of!)
    avail_delay_s = int(ts_r["forecast_as_of"][24].item()) + 600
    avail_rel_s = int(ts_r["forecast_as_of"][24].item()) - 60  # released 60s before cutoff -> HITS 77.0!
    tgt_avail_delayed = ts_r["target_timestamps"].clone()
    tgt_avail_delayed[0, 0] = avail_delay_s
    tgt_avail_released = ts_r["target_timestamps"].clone()
    tgt_avail_released[0, 0] = avail_rel_s

    tr_r, va_r, te_r = [0, 1, 2, 3], [22], [24]
    part_r = {"partition_id": "avail_e2e", "params": {"alpha": 1.0}, "splits": {"train": tr_r, "val": va_r, "test": te_r}, "stats": {}}

    ds_base_r = {
        "A": torch.eye(N_r), "Z": torch.ones(N_r, 1),
        "X": X_r.reshape(S_r, N_r, T_in_r * F_r), "Y": Y_r,
        "X_valid": torch.ones((S_r, N_r, T_in_r, F_r), dtype=torch.bool),
        "Y_valid": torch.ones((S_r, N_r, T_out_r), dtype=torch.bool),
        "snapshot_timestamps_utc_s": ts_r["snapshot_timestamps_utc_s"],
        "validity_schema_version": "v1", "time_labels": torch.zeros(S_r, dtype=torch.long),
    }
    ds_delayed = dict(ds_base_r, target_available_timestamps_utc_s=tgt_avail_delayed)
    ds_delayed_pert = dict(ds_delayed, Y=Y_r.clone())
    ds_delayed_pert["Y"][0, :, 0] = 1e6
    ds_released = dict(ds_base_r, target_available_timestamps_utc_s=tgt_avail_released)

    for runner_fn, args_extra in (
        (lambda d: train_run_experiment("seasonal_naive", meta_r, d, (False, False, False), frozen_splits=(tr_r, va_r, te_r)), None),
        (lambda d: multiseed_run_once("seasonal_naive", 42, "chrono", meta_r, d, epochs=1, save_checkpoint=False, frozen_splits=(tr_r, va_r, te_r)), None),
        (lambda d: train_on_partition("seasonal_naive", meta_r, d, part_r), None),
    ):
        # Delayed -> sample 0 (77.0 / 1e6) is NOT available by cutoff[24], so falls back to X=15.0 (RMSE = |20 - 15| = 5.0)!
        r_del = runner_fn(ds_delayed)
        r_pert = runner_fn(ds_delayed_pert)
        # Released 60s before cutoff -> HITS seasonal key meas_ts -> predicts 77.0 (MAE = |20 - 77| = 57.0)!
        r_rel = runner_fn(ds_released)
        assert r_del["MAE"] == pytest.approx(5.0)
        assert r_pert["MAE"] == pytest.approx(r_del["MAE"])
        assert r_rel["MAE"] == pytest.approx(57.0)


def test_imputed_finite_data_never_treated_as_valid_from_manifest_or_counts(monkeypatch, tmp_path):
    """
    Fail-closed legacy contract & imputed-value isolation:
    1) Finite imputed X/Y WITHOUT explicit X_valid/Y_valid fails loudly across resolve_dataset_contract AND all 3 runners,
       even when manifest.json self-attests all_observations_valid=True, zero_missing_rows=True, and complete row counts.
    2) When rebuilt via scripts/build_graph.py from raw traffic rows containing real 0.0 AND missing rows zero-filled to finite 0.0,
       explicit data-derived masks mark missing fills False even if a legacy manifest self-attests all_observations_valid=True:
       - Perturbing masked imputed slots (1e6 / NaN) or future slots leaves prediction tensors IDENTICAL across all 3 runners;
       - Real valid 0.0 and valid permitted past label changes DO affect predictions;
       - fit_masked_normalizers & evaluate_naive_baseline(rolling_origin) also fail-closed when required validity masks are omitted.
    """
    import json
    import pandas as pd
    import scripts.build_graph as bg
    import scripts.train as train_mod
    import scripts.run_multi_seed as ms_mod
    import scripts.eval_non_iid as ni_mod
    import utils.history as hist_mod

    N, F, T_in, T_out, interval_min = 2, 4, 2, 1, 60
    # 30 hourly snapshots (> 24h so seasonal_naive hits sample 0 from day-2 eval sample 24!)
    S_total_steps = 30
    S = S_total_steps - T_in - T_out + 1  # 27 samples
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "S": S,
        "interval_min": interval_min,
        "feature_names": ["congestion_ratio", "traffic_delay_s", "travel_time_s", "ff_ratio"],
        "target_feature": 1, "target_name": "traffic_delay_s", "target_unit": "s",
        "zone_types": ["commercial"], "is_regular_grid": True, "data_source": "synthetic",
    }

    ts_w = _make_window_timestamps(S, T_in, T_out, interval_min)
    snaps = ts_w["snapshot_timestamps_utc_s"]

    # Scenario A: finite imputed X/Y WITHOUT explicit X_valid/Y_valid + self-attested legacy manifest -> FAIL-CLOSED everywhere
    self_attested_manifest = {
        "dataset_id": "legacy_imputed_claim",
        "data_source": "synthetic",
        "t_in": T_in, "t_out": T_out, "num_nodes": N, "num_samples": S,
        "target_feature": 1, "target_name": "traffic_delay_s", "target_unit": "s",
        "traffic_meta": {
            "data_source": "synthetic",
            "simulator": "hcm_sim_traffic_generator",
            "interval_min": interval_min,
            "total_steps": S_total_steps,
            "num_edges": N * (N - 1),
            "total_rows": S_total_steps * N * (N - 1),
        },
        "observation_validity": {
            "all_observations_valid": True,
            "zero_missing_rows": True,
            "verified_features": meta["feature_names"],
            "verified_target": "traffic_delay_s",
            "invalid_counts": {k: 0 for k in meta["feature_names"]},
            "valid_row_counts": {k: S_total_steps * N * (N - 1) for k in meta["feature_names"]},
        },
    }
    bad_dir = tmp_path / "legacy_imputed"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text(json.dumps(self_attested_manifest), encoding="utf-8")

    # Fill missing positions with finite 0.0 / 12.0 while omitting X_valid / Y_valid
    ds_no_masks = {
        "A": torch.eye(N), "Z": torch.ones(N, 1),
        "X": torch.zeros(S, N, T_in * F), "Y": torch.full((S, N, T_out), 12.0),
        "snapshot_timestamps_utc_s": snaps,
        "time_labels": torch.zeros(S, dtype=torch.long),
    }
    tr, va, te = [0, 1, 2, 3], [21], [24, 25]
    part = {"partition_id": "imputed_reject", "params": {"alpha": 1.0}, "splits": {"train": tr, "val": va, "test": te}, "stats": {}}

    with pytest.raises(ValueError, match="X_valid|Y_valid|rebuild"):
        resolve_dataset_contract(ds_no_masks, meta, data_dir=bad_dir)
    with pytest.raises(ValueError, match="X_valid|Y_valid|rebuild"):
        train_run_experiment("persistence", meta, ds_no_masks, (False, False, False), data_dir=str(bad_dir), frozen_splits=(tr, va, te))
    with pytest.raises(ValueError, match="X_valid|Y_valid|rebuild"):
        multiseed_run_once("mean_by_node", 42, "chrono", meta, ds_no_masks, epochs=1, save_checkpoint=False, data_dir=str(bad_dir), frozen_splits=(tr, va, te))
    with pytest.raises(ValueError, match="X_valid|Y_valid|rebuild"):
        train_on_partition("seasonal_naive", meta, ds_no_masks, part, data_dir=str(bad_dir))

    # Scenario B: Rebuild via build_graph helpers from raw CSV where:
    # - t=2 (train[0] target) node A=30.0 (valid=True), node B=MISSING ROW -> numeric fill 0.0 (valid=False!)
    # - t=25 (eval[24] last input) node A=0.0 REAL OBSERVED (valid=True), node B=MISSING ROW -> numeric fill 0.0 (valid=False -> falls back!)
    # - t=26 (eval[24] target) & t=27 (eval[25] target) have BOTH nodes valid for fixed scoring set!
    nodes = ["A", "B"]
    node2idx = {"A": 0, "B": 1}
    base_dt = pd.Timestamp("2026-05-18T00:00:00Z")
    rows = []
    for t in range(S_total_steps):
        ts_str = (base_dt + pd.Timedelta(hours=t)).strftime("%Y-%m-%d %H:%M:%S")
        # Node A always present: real 0.0 at t=25 (persistence input), 30.0 at t=2 (seasonal/train source), else 20.0
        val_a = 30.0 if t == 2 else (0.0 if t == 25 else 20.0)
        rows.append({
            "timestamp": ts_str, "src_name": "A", "dst_name": "B",
            "congestion_ratio": 1.0, "traffic_delay_s": val_a, "travel_time_s": 100.0, "free_flow_time_s": 100.0,
        })
        # Node B missing completely at t=2 (imputed 0.0 target), t=3 (masked), and t=25 (imputed 0.0 eval input)!
        if t not in (2, 3, 25):
            val_b = 50.0 if t == 0 else (40.0 if t == 1 else 25.0)
            rows.append({
                "timestamp": ts_str, "src_name": "B", "dst_name": "A",
                "congestion_ratio": 1.0, "traffic_delay_s": val_b, "travel_time_s": 100.0, "free_flow_time_s": 100.0,
            })

    df_tt = pd.DataFrame(rows)
    X_raw_arr, X_valid_arr, tl_list, hr_list, dw_list = bg.build_node_features_tomtom(
        df_tt, node2idx, nodes, return_valid=True
    )
    X_w, Y_w, T_w, _, _, _, Xv_w, Yv_w = bg.create_samples(
        X_raw_arr, tl_list, hr_list, dw_list, T_in, T_out,
        target_feature=1, X_valid=X_valid_arr, return_valid=True,
    )
    ds_rebuilt = {
        "A": torch.eye(N), "Z": torch.ones(N, 1),
        "X": torch.from_numpy(X_w).float(),
        "Y": torch.from_numpy(Y_w).float(),
        "X_valid": torch.from_numpy(Xv_w),
        "Y_valid": torch.from_numpy(Yv_w),
        "validity_schema_version": "v1",
        "snapshot_timestamps_utc_s": snaps,
        "time_labels": torch.tensor(T_w, dtype=torch.long),
    }

    # Even if an external legacy manifest still claims all_observations_valid=True, explicit X_valid/Y_valid wins!
    attested_v1_dir = tmp_path / "rebuilt_with_legacy_manifest"
    attested_v1_dir.mkdir()
    (attested_v1_dir / "manifest.json").write_text(
        json.dumps(dict(self_attested_manifest, validity_schema_version="v1")), encoding="utf-8"
    )
    meta_v1 = dict(meta, validity_schema_version="v1")
    _, xv_resolved, yv_resolved = resolve_dataset_contract(ds_rebuilt, meta_v1, data_dir=attested_v1_dir)
    # Missing fills MUST remain False (NOT overwritten by manifest's all_observations_valid=True!)
    assert bool(yv_resolved[0, 1, 0]) is False  # target t=2 node B missing fill
    assert bool(xv_resolved[24, 1, 1, 1]) is False  # input t=25 node B missing fill
    assert bool(xv_resolved[24, 0, 1, 1]) is True   # input t=25 node A observed 0.0

    # Verify prediction invariance on all 3 runners when:
    # 1) Imputed (valid=False) positions in BOTH X & Y are perturbed to 1e6 and NaN -> pred IDENTICAL!
    # 2) Future labels (>= cutoff) are perturbed to 1e6 and NaN -> pred IDENTICAL!
    # 3) Valid permitted past label (t=2, node A: 30.0 -> 90.0) IS changed -> pred CHANGES for mean_by_node & seasonal_naive!
    ds_pert_imputed = dict(ds_rebuilt, X=ds_rebuilt["X"].clone(), Y=ds_rebuilt["Y"].clone())
    x_u = unflatten_history(ds_pert_imputed["X"], meta_v1).clone()
    x_u[~ds_pert_imputed["X_valid"]] = 1e6
    ds_pert_imputed["X"] = x_u.reshape(S, N, T_in * F)
    ds_pert_imputed["Y"][~ds_pert_imputed["Y_valid"]] = 1e6
    ds_pert_imputed["Y"][te, :, :] = 1e6  # also perturb future targets at eval

    ds_pert_nan = dict(ds_rebuilt, X=ds_rebuilt["X"].clone(), Y=ds_rebuilt["Y"].clone())
    x_un = unflatten_history(ds_pert_nan["X"], meta_v1).clone()
    x_un[~ds_pert_nan["X_valid"]] = float("nan")
    ds_pert_nan["X"] = x_un.reshape(S, N, T_in * F)
    ds_pert_nan["Y"][~ds_pert_nan["Y_valid"]] = float("nan")

    ds_past_changed = dict(ds_rebuilt, Y=ds_rebuilt["Y"].clone())
    ds_past_changed["Y"][0, 0, 0] = 90.0  # t=2, node A (valid & permitted)

    captured_preds = []
    real_eval = hist_mod.evaluate_naive_baseline

    def _spy_eval(*args, **kwargs):
        p, tm, zm, diag = real_eval(*args, **kwargs)
        captured_preds.append(p.clone())
        return p, tm, zm, diag

    for mod in (hist_mod, train_mod, ms_mod, ni_mod):
        monkeypatch.setattr(mod, "evaluate_naive_baseline", _spy_eval)

    for variant in ("persistence", "mean_by_node", "seasonal_naive"):
        for runner_call in (
            lambda d: train_run_experiment(variant, meta_v1, d, (False, False, False), data_dir=str(attested_v1_dir), frozen_splits=(tr, va, te)),
            lambda d: multiseed_run_once(variant, 42, "chrono", meta_v1, d, epochs=1, save_checkpoint=False, data_dir=str(attested_v1_dir), frozen_splits=(tr, va, te)),
            lambda d: train_on_partition(variant, meta_v1, d, part, data_dir=str(attested_v1_dir)),
        ):
            captured_preds.clear()
            runner_call(ds_rebuilt)
            runner_call(ds_pert_imputed)
            runner_call(ds_pert_nan)
            runner_call(ds_past_changed)
            assert len(captured_preds) == 4
            p_base, p_big, p_nan, p_past = captured_preds
            # Imputed valid=False & future perturbations leave predictions IDENTICAL
            assert torch.equal(p_base, p_big)
            assert torch.equal(p_base, p_nan)
            # Node A eval 24 has observed 0.0 -> persistence picks 0.0, NOT fallback!
            if variant == "persistence":
                assert float(p_base[0, 0, 0].item()) == pytest.approx(0.0)
                # Node B had missing t=25 (0.0 fill), so persistence scans back to t=24 (25.0), NOT 0.0!
                assert float(p_base[0, 1, 0].item()) == pytest.approx(25.0)
            else:
                # Positive control: changing permitted valid past label t=2 node A changes mean_by_node & seasonal_naive
                assert not torch.equal(p_base, p_past)

    # Secondary fail-closed guards:
    # - fit_masked_normalizers rejects missing validity masks
    with pytest.raises(ValueError, match="mask|x_valid|y_valid"):
        fit_masked_normalizers(
            unflatten_history(ds_rebuilt["X"], meta_v1), ds_rebuilt["Y"], tr
        )
    # - evaluate_naive_baseline(rolling_origin) rejects Y_history without explicit M_history_valid / full M_y_valid
    ts_b = extract_dataset_timestamps(ds_rebuilt, meta_v1)
    with pytest.raises(ValueError, match="M_history_valid"):
        evaluate_naive_baseline(
            "seasonal_naive",
            X_eval_raw=ds_rebuilt["X"][te],
            Y_train_raw=ds_rebuilt["Y"][tr],
            Y_eval=ds_rebuilt["Y"][te],
            Y_history=ds_rebuilt["Y"],
            Z=ds_rebuilt["Z"],
            train_idx=tr,
            eval_idx=te,
            meta=meta_v1,
            M_x_valid=ds_rebuilt["X_valid"][te],
            M_y_valid=ds_rebuilt["Y_valid"][tr],  # train-sliced only != Y_history shape!
            M_history_access=torch.ones_like(ds_rebuilt["Y_valid"]),
            M_eval_y=ds_rebuilt["Y_valid"][te],
            X_input_timestamps=ts_b["input_timestamps"][te],
            train_target_timestamps=ts_b["target_timestamps"][tr],
            forecast_as_of=ts_b["forecast_as_of"][te],
            eval_target_timestamps=ts_b["target_timestamps"][te],
            history_target_timestamps=ts_b["target_timestamps"],
            history_policy="rolling_origin",
        )


def test_neural_scalers_enforce_access_masks_and_single_inverse_transform_across_runners(monkeypatch, tmp_path):
    """
    Mandatory scaler & neural contract test:
    1) Hidden-but-valid scenario: M_x_valid=True & M_y_valid=True everywhere, while access masks
       hide node 1 in train (M_x_access=False, M_train_access=False) and M_eval_y covers all valid test targets.
    2) Spy on fit_normalizers (train.py & run_multi_seed.py) and fit_masked_normalizers (eval_non_iid.py):
       assert actual x_valid == masks['M_x'] and y_valid == masks['M_train_y'], NOT raw validity masks.
    3) Perturbing disallowed/hidden train inputs & targets to 1e6 and NaN leaves X/Y scaler mean/std
       and fixed-seed neural prediction tensors IDENTICAL across all 3 runners.
    4) Positive control: perturbing valid, permitted train entries changes scaler mean/std.
    5) Naive baselines never call fit_normalizers, fit_masked_normalizers, or inverse_transform, while
       neural runners call inverse_transform cleanly once before scoring metrics.
    """
    import scripts.train as train_mod
    import scripts.run_multi_seed as ms_mod
    import scripts.eval_non_iid as ni_mod
    import utils.eval_protocol as ep_mod
    import utils.history as hist_mod
    from utils.eval_protocol import chronological_split
    from utils.normalizer import ZScoreNormalizer

    monkeypatch.setattr(train_mod, "EPOCHS", 1)
    monkeypatch.setattr(train_mod, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(train_mod, "NORMALIZER_DIR", str(tmp_path))
    monkeypatch.setattr(ms_mod, "OUT_DIR", str(tmp_path))

    S, N, F, T_in, T_out, interval_min = 140, 2, 2, 3, 2, 60
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "S": S, "interval_min": interval_min,
        "feature_names": ["aux_ch0", "speed_kmh"],
        "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
        "zone_types": ["commercial"], "is_regular_grid": True, "validity_schema_version": "v1",
    }
    ts_w = _make_window_timestamps(S, T_in, T_out, interval_min)
    # Realistic scale [30..80], differing cleanly from normalized ~[-2, +2]; hidden node 1 has distinct values
    rng = torch.Generator().manual_seed(7)
    X_u = torch.empty((S, N, T_in, F), dtype=torch.float32)
    X_u[:, 0, :, 0] = 5.0 + torch.rand((S, T_in), generator=rng) * 3.0
    X_u[:, 0, :, 1] = 40.0 + torch.rand((S, T_in), generator=rng) * 20.0
    X_u[:, 1, :, 0] = 500.0 + torch.rand((S, T_in), generator=rng) * 50.0
    X_u[:, 1, :, 1] = 120.0 + torch.rand((S, T_in), generator=rng) * 30.0
    Y = torch.empty((S, N, T_out), dtype=torch.float32)
    Y[:, 0, :] = 50.0 + torch.rand((S, T_out), generator=rng) * 20.0
    Y[:, 1, :] = 150.0 + torch.rand((S, T_out), generator=rng) * 40.0

    # Raw validity masks are ALL TRUE (hidden-but-valid test!), so raw masks alone would leak node 1!
    M_x_valid = torch.ones((S, N, T_in, F), dtype=torch.bool)
    M_y_valid = torch.ones((S, N, T_out), dtype=torch.bool)
    ds_base = {
        "A": torch.eye(N), "Z": torch.ones(N, 1),
        "X": X_u.reshape(S, N, T_in * F), "Y": Y,
        "X_valid": M_x_valid, "Y_valid": M_y_valid,
        "snapshot_timestamps_utc_s": ts_w["snapshot_timestamps_utc_s"],
        "validity_schema_version": "v1", "time_labels": torch.zeros(S, dtype=torch.long),
    }

    tr, va, te = chronological_split(S, 0.7, 0.1, purge_gap=T_in + T_out - 1)
    # Access masks: node 0 always allowed; node 1 HIDDEN in train (valid=True, access=False!), allowed in eval!
    M_x_access = torch.zeros((S, N, T_in, F), dtype=torch.bool)
    M_x_access[:, 0, :, :] = True
    M_x_access[te, 1, :, :] = True
    M_train_access = torch.zeros((S, N, T_out), dtype=torch.bool)
    M_train_access[tr, 0, :] = True  # node 1 forbidden in train; non-train rows all False

    expected_M_x = M_x_valid & M_x_access
    expected_M_train_y = M_y_valid & M_train_access

    part_q = {
        "partition_id": "hidden_but_valid_scaler",
        "params": {"alpha": 0.5},
        "splits": {"train": tr, "val": va, "test": te},
        "node_windows": {"0": list(range(S)), "1": list(te)},
        "stats": {"gini": 0.5, "n_zero_nodes": 1, "zero_nodes": [1]},
    }
    ni_masks = hist_mod.derive_quantity_skew_masks(
        part_q, S=S, N=N, T_in=T_in, T_out=T_out, F=F,
        train_idx=tr, eval_idx=te, M_x_valid=M_x_valid, M_y_valid=M_y_valid,
    )
    assert torch.equal(ni_masks["M_x"], expected_M_x)
    assert torch.equal(ni_masks["M_train_y"], expected_M_train_y)

    # Spy on fit_normalizers (train, run_multi_seed), fit_masked_normalizers (eval_non_iid),
    # compute_metrics, and ZScoreNormalizer.inverse_transform
    fit_calls = []
    inv_calls = []
    metric_calls = []

    real_fit_norm = ep_mod.fit_normalizers
    real_fit_masked = hist_mod.fit_masked_normalizers
    real_inv = ZScoreNormalizer.inverse_transform
    real_cm = ep_mod.compute_metrics

    def _spy_fit_norm(X_arg, Y_arg, tr_arg, *, x_valid=None, y_valid=None):
        xn, yn, Xn, Yn = real_fit_norm(X_arg, Y_arg, tr_arg, x_valid=x_valid, y_valid=y_valid)
        fit_calls.append({
            "fn": "fit_normalizers",
            "train_idx": list(tr_arg),
            "x_valid": x_valid.clone() if x_valid is not None else None,
            "y_valid": y_valid.clone() if y_valid is not None else None,
            "x_mean": xn.mean.clone(), "x_std": xn.std.clone(),
            "y_mean": yn.mean.clone(), "y_std": yn.std.clone(),
            "y_norm": yn,
        })
        return xn, yn, Xn, Yn

    def _spy_fit_masked(X_arg, Y_arg, tr_arg, mask=None, *, x_valid=None, y_valid=None):
        xn, yn, Xn, Yn = real_fit_masked(X_arg, Y_arg, tr_arg, mask=mask, x_valid=x_valid, y_valid=y_valid)
        fit_calls.append({
            "fn": "fit_masked_normalizers",
            "train_idx": list(tr_arg),
            "x_valid": x_valid.clone() if x_valid is not None else None,
            "y_valid": y_valid.clone() if y_valid is not None else None,
            "x_mean": xn.mean.clone(), "x_std": xn.std.clone(),
            "y_mean": yn.mean.clone(), "y_std": yn.std.clone(),
            "y_norm": yn,
        })
        return xn, yn, Xn, Yn

    def _spy_inv(self, X_arg):
        out = real_inv(self, X_arg)
        inv_calls.append({"shape": tuple(X_arg.shape), "in": X_arg.detach().cpu().clone(), "out": out.detach().cpu().clone()})
        return out

    def _spy_cm(pred, true, *args, **kwargs):
        res = real_cm(pred, true, *args, **kwargs)
        metric_calls.append({
            "pred": pred.detach().cpu().clone(),
            "true": true.detach().cpu().clone(),
            "valid_mask": kwargs.get("valid_mask").detach().cpu().clone() if kwargs.get("valid_mask") is not None else None,
        })
        return res

    monkeypatch.setattr(train_mod, "fit_normalizers", _spy_fit_norm)
    monkeypatch.setattr(ms_mod, "fit_normalizers", _spy_fit_norm)
    monkeypatch.setattr(ni_mod, "fit_masked_normalizers", _spy_fit_masked)
    monkeypatch.setattr(ZScoreNormalizer, "inverse_transform", _spy_inv)
    for mod in (train_mod, ms_mod, ni_mod, hist_mod):
        monkeypatch.setattr(mod, "compute_metrics", _spy_cm)

    # First verify baselines NEVER trigger fit_normalizers, fit_masked_normalizers, or inverse_transform
    for bname in ("persistence", "mean_by_node", "seasonal_naive"):
        fit_calls.clear()
        inv_calls.clear()
        train_run_experiment(
            bname, meta, ds_base, (False, False, False), frozen_splits=(tr, va, te),
            M_x_access=M_x_access, M_train_access=M_train_access,
        )
        multiseed_run_once(
            bname, 42, "chrono", meta, ds_base, epochs=1, save_checkpoint=False,
            frozen_splits=(tr, va, te), M_x_access=M_x_access, M_train_access=M_train_access,
        )
        train_on_partition(bname, meta, ds_base, part_q, seed=42, epochs=1)
        assert len(fit_calls) == 0 and len(inv_calls) == 0

    # Prepare perturbed datasets on hidden-but-valid train slots (~expected_M_x in tr & ~expected_M_train_y in tr)
    ds_big = dict(ds_base, X=ds_base["X"].clone(), Y=ds_base["Y"].clone())
    X_big = unflatten_history(ds_big["X"], meta).clone()
    X_big[tr, 1, :, :] = 1e6
    ds_big["X"] = X_big.reshape(S, N, T_in * F)
    ds_big["Y"][tr, 1, :] = 1e6

    ds_nan = dict(ds_base, X=ds_base["X"].clone(), Y=ds_base["Y"].clone())
    X_nan = unflatten_history(ds_nan["X"], meta).clone()
    X_nan[tr, 1, :, :] = float("nan")
    ds_nan["X"] = X_nan.reshape(S, N, T_in * F)
    ds_nan["Y"][tr, 1, :] = float("nan")

    # Positive control: perturb ALLOWED & VALID node 0 element in train -> scaler stats MUST change!
    ds_pos = dict(ds_base, X=ds_base["X"].clone(), Y=ds_base["Y"].clone())
    X_pos = unflatten_history(ds_pos["X"], meta).clone()
    X_pos[tr[0], 0, 0, :] += 50.0
    ds_pos["X"] = X_pos.reshape(S, N, T_in * F)
    ds_pos["Y"][tr[0], 0, :] += 50.0

    def _run_neural_runner(idx_r, ds_arg):
        if idx_r == 0:
            return train_run_experiment(
                "lstm", meta, ds_arg, (False, False, False), frozen_splits=(tr, va, te),
                M_x_access=M_x_access, M_train_access=M_train_access,
            )
        if idx_r == 1:
            return multiseed_run_once(
                "lstm", 42, "chrono", meta, ds_arg, epochs=1, save_checkpoint=False,
                frozen_splits=(tr, va, te), M_x_access=M_x_access, M_train_access=M_train_access,
            )
        return train_on_partition("lstm", meta, ds_arg, part_q, seed=42, epochs=1)

    for idx_r in range(3):
        records = {}
        for tag, ds_curr in (("base", ds_base), ("big", ds_big), ("nan", ds_nan), ("pos", ds_pos)):
            fit_calls.clear()
            inv_calls.clear()
            metric_calls.clear()
            res = _run_neural_runner(idx_r, ds_curr)
            assert len(fit_calls) == 1
            fc = fit_calls[0]
            # Exact access-aware mask check: NOT raw validity masks, and non-train Y is all False!
            assert torch.equal(fc["x_valid"], expected_M_x)
            assert torch.equal(fc["y_valid"], expected_M_train_y)
            assert not torch.equal(fc["x_valid"], M_x_valid)
            assert not torch.equal(fc["y_valid"], M_y_valid)
            assert not bool(fc["y_valid"][te].any()) and not bool(fc["y_valid"][va].any())

            # Test evaluation uses ALL valid test targets (both nodes 0 & 1), independent of M_train_access
            test_mc = metric_calls[-1]
            assert torch.equal(test_mc["valid_mask"], M_y_valid[te])
            # inverse_transform applied ONCE on test_preds (last inv_call[-2] is test_preds, [-1] is test_trues)
            test_inv_pred = inv_calls[-2]
            assert test_inv_pred["shape"] == (len(te), N, T_out)
            assert torch.allclose(test_mc["pred"], real_inv(fc["y_norm"], test_inv_pred["in"]), atol=1e-5)
            assert torch.allclose(test_mc["true"][M_y_valid[te]], ds_curr["Y"][te][M_y_valid[te]], atol=1e-5)
            records[tag] = (fc, test_mc["pred"], res)

        fc_base, pred_base, _ = records["base"]
        for tag in ("big", "nan"):
            fc_p, pred_p, _ = records[tag]
            assert torch.equal(fc_base["x_mean"], fc_p["x_mean"])
            assert torch.equal(fc_base["x_std"], fc_p["x_std"])
            assert torch.equal(fc_base["y_mean"], fc_p["y_mean"])
            assert torch.equal(fc_base["y_std"], fc_p["y_std"])
            # Compare prediction tensors directly (fixed seed)
            assert torch.allclose(pred_base, pred_p, rtol=0.0, atol=1e-6)

        # Positive control: permitted valid change changes scaler statistics
        fc_pos, _, _ = records["pos"]
        assert not torch.allclose(fc_base["x_mean"], fc_pos["x_mean"])
        assert not torch.allclose(fc_base["y_mean"], fc_pos["y_mean"])
        assert not torch.allclose(fc_base["x_std"], fc_pos["x_std"])
        assert not torch.allclose(fc_base["y_std"], fc_pos["y_std"])


def test_raw_vs_normalized_scale_baselines_and_neural_once_inverse_transform(monkeypatch, tmp_path):
    """
    Lỗi 2 unit scale & inverse-transform check:
    - Real target scale (~70 km/h, std ~ 20) vs normalized ~[-1.5, +1.5]:
      * Naive baselines stay in raw target units and never invoke fit_normalizers or inverse_transform;
        baseline predictions/metrics strictly track raw target scale, not normalized scale.
      * Neural runner calls fit_normalizers once and inverse_transform once per eval vector (never 0 or 2x).
    """
    import scripts.train as train_mod
    import utils.eval_protocol as ep_mod
    from utils.eval_protocol import chronological_split
    from utils.normalizer import ZScoreNormalizer

    monkeypatch.setattr(train_mod, "EPOCHS", 1)
    monkeypatch.setattr(train_mod, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(train_mod, "NORMALIZER_DIR", str(tmp_path))

    S, N, F, T_in, T_out, interval_min = 90, 2, 2, 3, 2, 60
    meta = {
        "N": N, "K": 1, "F": F, "T_in": T_in, "T_out": T_out, "S": S, "interval_min": interval_min,
        "feature_names": ["distractor_low", "speed_kmh"],
        "target_feature": 1, "target_name": "speed_kmh", "target_unit": "km/h",
        "zone_types": ["commercial"], "is_regular_grid": True, "validity_schema_version": "v1",
    }
    ts_w = _make_window_timestamps(S, T_in, T_out, interval_min)
    # Build smooth signal around 70 km/h with std ~ 20 km/h on target channel 1 (distractor ch0 around 0.1)
    T_total = S + T_in + T_out - 1
    series = 70.0 + 25.0 * torch.sin(torch.arange(T_total, dtype=torch.float32) * 0.4)
    X_u = torch.empty((S, N, T_in, F), dtype=torch.float32)
    Y = torch.empty((S, N, T_out), dtype=torch.float32)
    for s in range(S):
        for n in range(N):
            X_u[s, n, :, 0] = 0.1
            X_u[s, n, :, 1] = series[s : s + T_in]
            Y[s, n, :] = series[s + T_in : s + T_in + T_out]

    M_xv = torch.ones((S, N, T_in, F), dtype=torch.bool)
    M_yv = torch.ones((S, N, T_out), dtype=torch.bool)
    ds = {
        "A": torch.eye(N), "Z": torch.ones(N, 1),
        "X": X_u.reshape(S, N, T_in * F), "Y": Y,
        "X_valid": M_xv, "Y_valid": M_yv,
        "snapshot_timestamps_utc_s": ts_w["snapshot_timestamps_utc_s"],
        "validity_schema_version": "v1", "time_labels": torch.zeros(S, dtype=torch.long),
    }
    tr, va, te = chronological_split(S, 0.7, 0.1, purge_gap=T_in + T_out - 1)

    inv_log = []
    metric_preds = []
    real_inv = ZScoreNormalizer.inverse_transform
    real_cm = ep_mod.compute_metrics

    def _track_inv(self, x):
        res = real_inv(self, x)
        inv_log.append((x.detach().cpu().clone(), res.detach().cpu().clone()))
        return res

    def _track_cm(pred, true, *args, **kwargs):
        metric_preds.append((pred.detach().cpu().clone(), true.detach().cpu().clone()))
        return real_cm(pred, true, *args, **kwargs)

    monkeypatch.setattr(ZScoreNormalizer, "inverse_transform", _track_inv)
    monkeypatch.setattr(train_mod, "compute_metrics", _track_cm)
    import utils.history as hist_mod
    monkeypatch.setattr(hist_mod, "compute_metrics", _track_cm)

    # 1. Baseline runs strictly in raw units (~70 km/h) with 0 normalizer inverse_transform calls
    inv_log.clear()
    metric_preds.clear()
    r_pers = train_run_experiment("persistence", meta, ds, (False, False, False), frozen_splits=(tr, va, te))
    assert len(inv_log) == 0
    pers_pred, pers_true = metric_preds[-1]
    assert float(pers_pred.mean().item()) > 40.0
    # Hand-verified exact raw persistence prediction on eval: X_u[te, :, -1, 1] repeated across T_out
    expected_pers = X_u[te, :, -1, 1].unsqueeze(-1).expand(len(te), N, T_out)
    assert torch.allclose(pers_pred, expected_pers)
    assert math.isclose(r_pers["MAE"], float((pers_pred - pers_true).abs().mean().item()), abs_tol=1e-5)

    # Compare against normalized copy if fed into compute_metrics: raw MAE != normalized-scale error
    xn_tmp, yn_tmp, X_norm_cmp, Y_norm_cmp = ep_mod.fit_normalizers(X_u, Y, tr, x_valid=M_xv, y_valid=M_yv)
    norm_mae = float((X_norm_cmp[te, :, -1, 1].unsqueeze(-1).expand_as(Y[te]) - Y_norm_cmp[te]).abs().mean().item())
    assert abs(r_pers["MAE"] - norm_mae) > 5.0

    # 2. Neural runner: 1 val_epoch * (val_preds + val_trues) + (test_preds + test_trues) == 4 inverse_transform calls total
    inv_log.clear()
    metric_preds.clear()
    r_lstm = train_run_experiment("lstm", meta, ds, (False, False, False), frozen_splits=(tr, va, te))
    assert len(inv_log) == 4  # val_preds, val_trues, test_preds, test_trues (never doubled!)
    test_pred_norm, test_pred_from_inv = inv_log[-2]
    test_pred_scored, test_true_scored = metric_preds[-1]
    assert torch.equal(test_pred_scored, test_pred_from_inv)
    assert not torch.allclose(test_pred_scored, test_pred_norm)  # not missing inverse-transform
    assert not torch.allclose(test_pred_scored, yn_tmp.inverse_transform(test_pred_from_inv))  # not doubled inverse-transform
    assert torch.allclose(test_true_scored, Y[te], atol=1e-4)
    assert abs(r_lstm["MAE"] - float((test_pred_scored - Y[te]).abs().mean().item())) < 1e-4
