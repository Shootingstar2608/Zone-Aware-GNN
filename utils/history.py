"""Shared shape, metadata, masking, and causal naive-forecast helpers.

The stored graph dataset keeps a history window flattened for compactness
(``S,N,T_in*F``).  This module:
  1. Restores explicit ``(S,N,T_in,F)`` history.
  2. Resolves & strictly validates dataset target metadata and cadence without
     silently defaulting ``target_feature=0`` or ``interval_min=15``.
  3. Provides independent input masking and valid-element normalizer fitting.
  4. Isolates baseline forecasting inside ``BaselineForecastContext`` and
     ``HistoricalLabelStore`` so baselines only emit raw target-unit
     predictions, never observe held-out ``Y_eval``, and never read hidden or
     future labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from torch import Tensor

from utils.eval_protocol import (
    _expand_x_mask,
    _expand_y_mask,
    _fit_zscore_masked,
    compute_metrics,
    compute_zone_stratified_metrics,
    resolve_mape_eps,
)
from utils.normalizer import ZScoreNormalizer

ONE_DAY_SECONDS = 86400
ALLOWED_HISTORY_POLICIES = {"rolling_origin", "train_only", "rolling_window_anchor"}
VALIDITY_SCHEMA_VERSION = "v1"
_STORE_FACTORY_TOKEN = object()
_CONTEXT_FACTORY_TOKEN = object()


def unflatten_history(X: Tensor, meta: dict) -> Tensor:
    """Convert persisted ``(S,N,T_in*F)`` history into ``(S,N,T_in,F)``."""
    if X.ndim == 4:
        if X.shape[2:] != (meta["T_in"], meta["F"]):
            raise ValueError(f"4D X has incompatible shape {tuple(X.shape)}")
        return X
    if X.ndim != 3:
        raise ValueError(f"X must be 3D or 4D, got {tuple(X.shape)}")
    expected = meta["T_in"] * meta["F"]
    if X.shape[-1] != expected:
        raise ValueError(f"X last dimension {X.shape[-1]} != T_in*F={expected}")
    return X.reshape(X.shape[0], X.shape[1], meta["T_in"], meta["F"])


def sanitize_normalized_inputs(X_norm: Tensor, valid_mask: Tensor) -> Tensor:
    """Zero invalid or non-finite normalized elements so raw zero-fills never act as valid values."""
    if X_norm.ndim != 4:
        raise ValueError(f"sanitize_normalized_inputs requires X_norm=(S,N,T_in,F), got {tuple(X_norm.shape)}")
    mask_4d = _broadcast_sample_node_mask(valid_mask, X_norm.shape, "valid_mask").to(device=X_norm.device)
    return torch.where(mask_4d & torch.isfinite(X_norm), X_norm, torch.zeros_like(X_norm))


def apply_history_input_mask(
    X: Tensor,
    mask: Tensor,
    *,
    strategy: str = "flag",
    fill_value: float = 0.0,
    target_feature: int = 0,
) -> tuple[Tensor, dict]:
    """Mask neural history seen by a model using (S,N), (S,N,T_in), or (S,N,T_in,F) masks."""
    if X.ndim != 4:
        raise ValueError("apply_history_input_mask requires X=(S,N,T_in,F)")
    if strategy not in {"flag", "zero"}:
        raise ValueError("Benchmark supports only masking strategy 'flag' or 'zero'")
    available_4d = _broadcast_sample_node_mask(mask, X.shape, "mask").to(device=X.device)
    fill_t = torch.full_like(X, float(fill_value))
    out = torch.where(available_4d & torch.isfinite(X), X.clone(), fill_t)
    if strategy == "flag":
        if not _is_int_like(target_feature) or not (0 <= int(target_feature) < X.shape[-1]):
            raise ValueError(f"target_feature={target_feature} out of bounds for X.shape={tuple(X.shape)}")
        flag = available_4d[:, :, :, int(target_feature)].unsqueeze(-1).to(dtype=X.dtype)
        out = torch.cat((out, flag), dim=-1)
    return out, {
        "strategy": strategy,
        "fill_value": float(fill_value),
        "masked_fraction": float((~available_4d).float().mean()),
        "feature_dim_before": X.shape[-1],
        "feature_dim_after": out.shape[-1],
    }


def prepare_neural_input_tensor(
    X_norm: Tensor,
    m_x_eff: Tensor,
    *,
    target_feature: int,
    force_flag: bool = False,
) -> tuple[Tensor, dict]:
    """Sanitize invalid entries to normalized 0.0 and attach availability signal when needed."""
    X_clean = sanitize_normalized_inputs(X_norm, m_x_eff)
    if force_flag or not bool(m_x_eff.all()):
        return apply_history_input_mask(
            X_clean, m_x_eff, strategy="flag", fill_value=0.0, target_feature=target_feature
        )
    return X_clean, {
        "strategy": "none",
        "fill_value": 0.0,
        "masked_fraction": 0.0,
        "feature_dim_before": X_clean.shape[-1],
        "feature_dim_after": X_clean.shape[-1],
    }


def _broadcast_sample_node_mask(mask: Tensor, target_shape: tuple[int, ...], name: str) -> Tensor:
    m = mask.bool()
    if m.shape == target_shape:
        return m
    if len(target_shape) == 3 and m.shape == target_shape[:2]:
        return m.unsqueeze(-1).expand(target_shape)
    if len(target_shape) == 4 and m.shape == target_shape[:2]:
        return m[:, :, None, None].expand(target_shape)
    if len(target_shape) == 4 and m.shape == target_shape[:3]:
        return m.unsqueeze(-1).expand(target_shape)
    raise ValueError(f"{name} shape {tuple(m.shape)} is incompatible with {target_shape}")


def fit_masked_normalizers(
    X: Tensor,
    Y: Tensor,
    train_idx: list[int],
    mask: Optional[Tensor] = None,
    *,
    x_valid: Optional[Tensor] = None,
    y_valid: Optional[Tensor] = None,
) -> tuple[ZScoreNormalizer, ZScoreNormalizer, Tensor, Tensor]:
    """Fit X/Y statistics only from observed, valid, finite train elements.

    Supports independent ``x_valid`` (``(S,N,T_in)`` or ``(S,N,T_in,F)``) and
    ``y_valid`` (``(S,N,T_out)``) alongside optional window-level ``mask`` ``(S,N)``.
    """
    if X.ndim != 4 or Y.ndim != 3:
        raise ValueError("Expected X=(S,N,T,F) and Y=(S,N,T_out)")
    if not train_idx:
        raise ValueError("train_idx cannot be empty")
    if X.shape[:2] != Y.shape[:2]:
        raise ValueError(f"X shape {tuple(X.shape)} incompatible with Y shape {tuple(Y.shape)}")
    if mask is None and (x_valid is None or y_valid is None):
        raise ValueError(
            "fit_masked_normalizers requires explicit mask or both x_valid and y_valid; "
            "refusing to infer validity from finite values."
        )

    if mask is not None:
        if mask.shape != X.shape[:2]:
            raise ValueError("mask must have shape (S,N)")
        x_base = _broadcast_sample_node_mask(mask, X.shape[:-1], "mask")
        y_base = _broadcast_sample_node_mask(mask, Y.shape, "mask")
    else:
        x_base = None
        y_base = None

    if x_valid is not None:
        xv_b = _broadcast_sample_node_mask(x_valid, X.shape if x_valid.ndim == 4 else X.shape[:-1], "x_valid")
        if x_base is not None:
            xv_b = xv_b & (x_base.unsqueeze(-1).expand_as(xv_b) if xv_b.ndim == 4 else x_base)
    else:
        xv_b = x_base

    if y_valid is not None:
        yv_b = _broadcast_sample_node_mask(y_valid, Y.shape, "y_valid")
        if y_base is not None:
            yv_b = yv_b & y_base
    else:
        yv_b = y_base

    X_tr = X[train_idx]
    Y_tr = Y[train_idx]
    x_mask = _expand_x_mask(X_tr, xv_b[train_idx] if xv_b is not None else None)
    y_mask = _expand_y_mask(Y_tr, yv_b[train_idx] if yv_b is not None else None)

    x_norm = _fit_zscore_masked(X_tr, x_mask, allow_global_fallback=False)
    y_norm = _fit_zscore_masked(Y_tr, y_mask, allow_global_fallback=True)
    return x_norm, y_norm, x_norm.transform(X), y_norm.transform(Y)


# ══════════════════════════════════════════════════════════════════════════════
# METADATA & TIMESTAMP HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def _is_int_like(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def parse_timestamp_seconds(ts: Any) -> int:
    """Normalize datetime/ISO string/int epoch seconds into integer UTC seconds."""
    if _is_int_like(ts):
        return int(ts)
    if isinstance(ts, bool):
        raise ValueError(f"Boolean is not a valid timestamp: {ts!r}")
    if isinstance(ts, float):
        if not math.isfinite(ts) or not ts.is_integer():
            raise ValueError(f"Non-integer float timestamp not allowed: {ts!r}")
        return int(ts)
    # NumPy integer scalar
    if hasattr(ts, "item") and callable(ts.item):
        try:
            inner = ts.item()
            if _is_int_like(inner):
                return int(inner)
        except Exception:
            pass
    if isinstance(ts, datetime):
        dt = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        return int(round(dt.astimezone(timezone.utc).timestamp()))
    if isinstance(ts, str):
        s = ts.strip()
        if not s:
            raise ValueError("Empty timestamp string")
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(round(dt.astimezone(timezone.utc).timestamp()))
    # pandas Timestamp support
    if hasattr(ts, "to_pydatetime"):
        dt = ts.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(round(dt.astimezone(timezone.utc).timestamp()))
    raise ValueError(f"Unsupported timestamp value: {ts!r}")


def _parse_cutoff_vector(
    forecast_as_of: Any,
    *,
    expected_n_eval: Optional[int] = None,
    name: str = "forecast_as_of",
) -> Tensor:
    """Parse per-eval forecast cutoffs into 1D int64 UTC epoch-seconds Tensor."""
    if forecast_as_of is None:
        raise ValueError(f"{name} is required and cannot be None (no silent regular-grid fallback)")
    if isinstance(forecast_as_of, Tensor):
        if forecast_as_of.ndim != 1:
            raise ValueError(f"{name} must be 1D (n_eval,), got shape {tuple(forecast_as_of.shape)}")
        raw_seq = forecast_as_of.detach().cpu().tolist()
    elif hasattr(forecast_as_of, "ndim"):
        if int(forecast_as_of.ndim) != 1:
            raise ValueError(f"{name} must be 1D (n_eval,), got shape {tuple(forecast_as_of.shape)}")
        raw_seq = forecast_as_of.tolist()
    elif isinstance(forecast_as_of, (str, bytes)):
        raise ValueError(f"{name} must be a 1D sequence of per-sample timestamps, not {type(forecast_as_of).__name__}")
    else:
        raw_seq = list(forecast_as_of)

    if len(raw_seq) == 0:
        raise ValueError(f"{name} cannot be empty")
    if expected_n_eval is not None and len(raw_seq) != int(expected_n_eval):
        raise ValueError(f"{name} length {len(raw_seq)} != expected n_eval={expected_n_eval}")
    parsed = [parse_timestamp_seconds(v) for v in raw_seq]
    return torch.tensor(parsed, dtype=torch.int64)


def _parse_sample_timestamps(
    ts_input: Any,
    *,
    expected_s: int,
    expected_n: int,
    expected_t: int,
    name: str,
    require_strictly_increasing: bool = False,
) -> tuple[Tensor, bool]:
    """Validate & parse (S, T) or (S, N, T) timestamps into int64 Tensor (S, N, T).

    Returns ``(ts_3d, is_shared_across_nodes)``. Refuses missing/None timestamps
    and never silently broadcasts arbitrary shapes.
    """
    if ts_input is None:
        raise ValueError(f"{name} is required and cannot be None (no index or regular-grid fallback)")
    if isinstance(ts_input, (str, bytes)):
        raise ValueError(f"{name} must have shape {(expected_s, expected_t)} or {(expected_s, expected_n, expected_t)}")

    # Normalize nested sequences / numpy / torch to Python list while preserving rank checking
    if isinstance(ts_input, Tensor):
        if ts_input.ndim not in (2, 3):
            raise ValueError(
                f"{name} must be 2D {(expected_s, expected_t)} or 3D {(expected_s, expected_n, expected_t)}, "
                f"got shape {tuple(ts_input.shape)}"
            )
        rows = ts_input.detach().cpu().tolist()
    elif hasattr(ts_input, "ndim"):
        if int(ts_input.ndim) not in (2, 3):
            raise ValueError(
                f"{name} must be 2D {(expected_s, expected_t)} or 3D {(expected_s, expected_n, expected_t)}, "
                f"got shape {tuple(ts_input.shape)}"
            )
        rows = ts_input.tolist()
    else:
        rows = list(ts_input)

    if len(rows) != expected_s:
        raise ValueError(f"{name} first dimension {len(rows)} != expected S={expected_s}")
    if expected_s == 0:
        raise ValueError(f"{name} cannot be empty")

    # Detect 2D vs 3D strictly
    first = rows[0]
    if isinstance(first, (str, bytes)) or not hasattr(first, "__len__"):
        raise ValueError(f"{name} has invalid rank; expected {(expected_s, expected_t)} or {(expected_s, expected_n, expected_t)}")
    first_list = list(first)
    if len(first_list) == 0:
        raise ValueError(f"{name} inner dimension cannot be empty")
    is_3d = hasattr(first_list[0], "__len__") and not isinstance(first_list[0], (str, bytes))

    if not is_3d:
        parsed_2d: list[list[int]] = []
        for s_i, row in enumerate(rows):
            r_list = list(row)
            if len(r_list) != expected_t:
                raise ValueError(
                    f"{name}[{s_i}] length {len(r_list)} != expected T={expected_t} "
                    f"(if timestamps vary per node, pass 3D shape {(expected_s, expected_n, expected_t)})"
                )
            p_row = [parse_timestamp_seconds(v) for v in r_list]
            if require_strictly_increasing and any(p_row[k] >= p_row[k + 1] for k in range(len(p_row) - 1)):
                raise ValueError(f"{name}[{s_i}] must be strictly increasing along horizon/time steps")
            parsed_2d.append(p_row)
        t2 = torch.tensor(parsed_2d, dtype=torch.int64)
        return t2.unsqueeze(1).expand(expected_s, expected_n, expected_t).clone(), True

    parsed_3d: list[list[list[int]]] = []
    for s_i, node_rows in enumerate(rows):
        n_list = list(node_rows)
        if len(n_list) != expected_n:
            raise ValueError(f"{name}[{s_i}] node count {len(n_list)} != N={expected_n}")
        node_parsed: list[list[int]] = []
        for n_i, row in enumerate(n_list):
            r_list = list(row)
            if len(r_list) != expected_t:
                raise ValueError(f"{name}[{s_i}][{n_i}] length {len(r_list)} != expected T={expected_t}")
            p_row = [parse_timestamp_seconds(v) for v in r_list]
            if require_strictly_increasing and any(p_row[k] >= p_row[k + 1] for k in range(len(p_row) - 1)):
                raise ValueError(f"{name}[{s_i}][{n_i}] must be strictly increasing along horizon/time steps")
            node_parsed.append(p_row)
        parsed_3d.append(node_parsed)
    return torch.tensor(parsed_3d, dtype=torch.int64), False


def validate_baseline_metadata(
    meta: dict,
    *,
    require_cadence: bool = True,
    require_daily_divisible: bool = True,
) -> dict:
    """Strictly validate target metadata and cadence; never silently guess channel 0 or 15m."""
    if not isinstance(meta, dict):
        raise ValueError("meta must be a dict")
    for key in ("N", "F", "T_in", "T_out"):
        if key not in meta or not _is_int_like(meta[key]) or int(meta[key]) <= 0:
            raise ValueError(f"Metadata missing or invalid positive integer {key!r}: {meta.get(key)!r}")

    F = int(meta["F"])
    feat_names = meta.get("feature_names")
    if not isinstance(feat_names, (list, tuple)) or len(feat_names) < F:
        raise ValueError(
            f"Metadata 'feature_names' must be a sequence with length >= F={F}, got {feat_names!r}"
        )

    if "target_feature" not in meta or not _is_int_like(meta["target_feature"]):
        raise ValueError("Metadata must explicitly declare integer 'target_feature' (no channel-0 fallback)")
    target_feature = int(meta["target_feature"])
    if not (0 <= target_feature < F):
        raise ValueError(f"target_feature={target_feature} out of bounds [0, {F})")

    target_name = meta.get("target_name")
    if not isinstance(target_name, str) or not target_name.strip():
        raise ValueError("Metadata must explicitly declare non-empty 'target_name'")
    if target_name != feat_names[target_feature]:
        raise ValueError(
            f"target_name={target_name!r} does not match feature_names[{target_feature}]={feat_names[target_feature]!r}"
        )

    target_unit = meta.get("target_unit")
    if not isinstance(target_unit, str) or not target_unit.strip():
        raise ValueError("Metadata must explicitly declare non-empty 'target_unit'")

    interval_min = meta.get("interval_min")
    if require_cadence:
        if not _is_int_like(interval_min) or int(interval_min) <= 0:
            raise ValueError(
                f"Metadata must explicitly declare positive integer 'interval_min' (no 15m default), got {interval_min!r}"
            )
        if require_daily_divisible and 1440 % int(interval_min) != 0:
            raise ValueError(
                f"interval_min={interval_min} must divide 1440 minutes/day for daily seasonal lag"
            )
    elif interval_min is not None and (not _is_int_like(interval_min) or int(interval_min) <= 0):
        raise ValueError(f"Invalid interval_min={interval_min!r}")

    out = dict(meta)
    out["target_feature"] = target_feature
    out["target_name"] = target_name
    out["target_unit"] = target_unit.strip()
    out["mape_eps"] = resolve_mape_eps(out)
    return out


def resolve_dataset_metadata(
    meta: dict,
    *,
    manifest: Optional[dict] = None,
    data_dir: Optional[str | Path] = None,
    dataset_id: Optional[str] = None,
) -> dict:
    """Validate explicit metadata or adapt verified legacy HCM-Sim builds.

    Fails loudly if cadence, unit, or feature identity cannot be verified from
    ``meta`` or its accompanying ``manifest.json``.
    """
    if not isinstance(meta, dict):
        raise ValueError("meta must be a dict")

    if manifest is None and data_dir is not None:
        mpath = Path(data_dir) / "manifest.json"
        if mpath.exists():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))

    resolved = dict(meta)
    traffic_meta = (manifest or {}).get("traffic_meta") if isinstance(manifest, dict) else None
    resolved_id = dataset_id or (manifest.get("dataset_id") if isinstance(manifest, dict) else None)

    has_explicit_target = all(k in resolved for k in ("target_feature", "target_name", "target_unit"))
    if has_explicit_target:
        if resolved.get("interval_min") is None and isinstance(traffic_meta, dict) and traffic_meta.get("interval_min") is not None:
            resolved["interval_min"] = int(traffic_meta["interval_min"])
        if "start_time" not in resolved and isinstance(traffic_meta, dict) and "start_time" in traffic_meta:
            resolved["start_time"] = traffic_meta["start_time"]
        if "is_regular_grid" not in resolved and isinstance(traffic_meta, dict) and "total_steps" in traffic_meta and "S" in resolved:
            resolved["is_regular_grid"] = (
                int(traffic_meta["total_steps"]) == int(resolved["S"]) + int(resolved["T_in"]) + int(resolved["T_out"]) - 1
            )
        resolved.setdefault("metadata_source", "explicit")
        return validate_baseline_metadata(resolved)

    # Explicit verified legacy adapter (HCM-Sim v1/v2 synthetic datasets only)
    feat_names = resolved.get("feature_names")
    is_hcm_sim_features = (
        isinstance(feat_names, list)
        and len(feat_names) >= 4
        and feat_names[:4] == ["congestion_ratio", "traffic_delay_s", "travel_time_s", "ff_ratio"]
    )
    if resolved.get("data_source") != "synthetic" or not is_hcm_sim_features:
        raise ValueError(
            "Dataset metadata lacks target_feature/target_name/target_unit and does not match verified "
            "HCM-Sim synthetic schema; provide explicit target metadata instead of silent channel-0 defaults."
        )

    interval_min = resolved.get("interval_min")
    if interval_min is None:
        if (
            isinstance(traffic_meta, dict)
            and traffic_meta.get("data_source") == "synthetic"
            and traffic_meta.get("simulator") == "hcm_sim_traffic_generator"
            and traffic_meta.get("interval_min") is not None
        ):
            interval_min = int(traffic_meta["interval_min"])
        else:
            raise ValueError(
                "Legacy HCM-Sim metadata lacks interval_min in both meta.json and manifest.json; "
                "refusing to silently assume 15-minute cadence."
            )

    if isinstance(traffic_meta, dict):
        if "start_time" in traffic_meta and "start_time" not in resolved:
            resolved["start_time"] = traffic_meta["start_time"]
        if "total_steps" in traffic_meta and "S" in resolved and "is_regular_grid" not in resolved:
            expected_total = int(resolved["S"]) + int(resolved["T_in"]) + int(resolved["T_out"]) - 1
            resolved["is_regular_grid"] = int(traffic_meta["total_steps"]) == expected_total

    if "is_regular_grid" not in resolved:
        # Synthetic HCM-Sim v1/v2 generator produces regular grid; mark explicitly when S matches or verified
        resolved["is_regular_grid"] = True

    adapter_label = resolved_id or f"hcm_sim_S{resolved.get('S', 'unknown')}"
    resolved.update(
        {
            "target_feature": 0,
            "target_name": "congestion_ratio",
            "target_unit": "ratio",
            "interval_min": int(interval_min),
            "metadata_source": f"legacy_adapter:{adapter_label}",
        }
    )
    return validate_baseline_metadata(resolved)


def _validate_cross_artifact_consistency(
    dataset_dict: dict,
    meta_raw: dict,
    vmeta: dict,
    manifest: Optional[dict],
    *,
    S: int,
    N: int,
    T_in: int,
    T_out: int,
) -> tuple[bool, Optional[str]]:
    """Enforce schema/version/target consistency across dataset, meta, and manifest."""
    ds_ver = dataset_dict.get("validity_schema_version")
    meta_ver = meta_raw.get("validity_schema_version")
    man_ver = manifest.get("validity_schema_version") if isinstance(manifest, dict) else None

    for ver in (ds_ver, meta_ver, man_ver):
        if ver is not None and ver != VALIDITY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported validity_schema_version {ver!r}; expected {VALIDITY_SCHEMA_VERSION!r}"
            )

    if isinstance(manifest, dict):
        if manifest.get("target_feature") is not None and int(manifest["target_feature"]) != int(vmeta["target_feature"]):
            raise ValueError(
                f"manifest target_feature={manifest['target_feature']} mismatches meta target_feature={vmeta['target_feature']}"
            )
        if manifest.get("target_name") is not None and manifest["target_name"] != vmeta["target_name"]:
            raise ValueError(
                f"manifest target_name={manifest['target_name']!r} mismatches meta target_name={vmeta['target_name']!r}"
            )
        if manifest.get("target_unit") is not None and manifest["target_unit"] != vmeta["target_unit"]:
            raise ValueError(
                f"manifest target_unit={manifest['target_unit']!r} mismatches meta target_unit={vmeta['target_unit']!r}"
            )
        for mk, mv in (("num_nodes", N), ("num_samples", S), ("t_in", T_in), ("t_out", T_out)):
            if manifest.get(mk) is not None and int(manifest[mk]) != mv:
                raise ValueError(f"manifest {mk}={manifest[mk]} mismatches dataset/meta {mv}")

    has_any_validity_decl = (
        "X_valid" in dataset_dict
        or "Y_valid" in dataset_dict
        or ds_ver is not None
        or meta_ver is not None
        or man_ver is not None
        or bool(meta_raw.get("has_validity_masks"))
        or bool(isinstance(manifest, dict) and manifest.get("has_validity_masks"))
    )
    if not has_any_validity_decl:
        return False, None

    if meta_raw.get("has_validity_masks") is False:
        raise ValueError("meta.json has has_validity_masks=False conflicting with validity schema declaration")
    if isinstance(manifest, dict) and manifest.get("has_validity_masks") is False:
        raise ValueError("manifest.json has has_validity_masks=False conflicting with validity schema declaration")

    if "X_valid" not in dataset_dict or "Y_valid" not in dataset_dict:
        raise ValueError(
            "Dataset/meta/manifest declares validity schema or partial masks, but 'X_valid' or 'Y_valid' is missing; "
            "refusing to fall back to legacy all-valid. Rebuild dataset with scripts/build_graph.py to emit both masks."
        )

    if ds_ver is not None and meta_ver is not None and ds_ver != meta_ver:
        raise ValueError(f"Schema mismatch between dataset ({ds_ver!r}) and meta ({meta_ver!r})")
    if meta_ver is not None and ds_ver is None:
        raise ValueError("meta declares validity_schema_version while dataset_dict omits validity_schema_version")
    if ds_ver is not None and "validity_schema_version" not in meta_raw:
        raise ValueError("dataset_dict declares validity_schema_version while meta omits validity_schema_version")
    if isinstance(manifest, dict):
        if man_ver is not None and (ds_ver != man_ver or meta_ver != man_ver):
            raise ValueError(
                f"Inconsistent validity_schema_version across dataset={ds_ver!r}, meta={meta_ver!r}, manifest={man_ver!r}"
            )
        if man_ver is None and (ds_ver is not None or meta_ver is not None):
            raise ValueError(
                "Dataset/meta declares validity_schema_version while manifest omits validity_schema_version"
            )

    return True, (ds_ver or meta_ver or man_ver or VALIDITY_SCHEMA_VERSION)


def resolve_dataset_contract(
    dataset_dict: dict,
    meta: dict,
    *,
    manifest: Optional[dict] = None,
    data_dir: Optional[str | Path] = None,
    dataset_id: Optional[str] = None,
) -> tuple[dict, Tensor, Tensor]:
    """Validate dataset schema/target metadata and extract explicit raw observation validity masks.

    Fail-closed: explicit ``X_valid`` and ``Y_valid`` masks are ALWAYS required.
    Self-declared manifest claims (such as ``observation_validity``, ``all_observations_valid``,
    ``zero_missing_rows``, or grid row counts) NEVER substitute for data-derived masks;
    datasets missing explicit masks must be rebuilt from verifiable source/generator data.
    """
    if not isinstance(dataset_dict, dict):
        raise ValueError("dataset_dict must be a dict")
    if "X" not in dataset_dict or "Y" not in dataset_dict:
        raise ValueError("dataset_dict must contain 'X' and 'Y'")

    if manifest is None and data_dir is not None:
        mpath = Path(data_dir) / "manifest.json"
        if mpath.exists():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))

    vmeta = resolve_dataset_metadata(meta, manifest=manifest, data_dir=data_dir, dataset_id=dataset_id)
    X_unflat = unflatten_history(dataset_dict["X"], vmeta)
    Y = dataset_dict["Y"]
    S, N, T_in, F = X_unflat.shape
    T_out = int(vmeta["T_out"])
    if N != int(vmeta["N"]) or T_in != int(vmeta["T_in"]) or F != int(vmeta["F"]):
        raise ValueError(f"X shape {tuple(X_unflat.shape)} mismatches meta N={vmeta['N']}, T_in={vmeta['T_in']}, F={vmeta['F']}")
    if Y.ndim != 3 or Y.shape != (S, N, T_out):
        raise ValueError(f"Y shape {tuple(Y.shape)} != expected {(S, N, T_out)}")
    if "S" in vmeta and int(vmeta["S"]) != S:
        raise ValueError(f"Sample count S={S} mismatches meta['S']={vmeta['S']}")

    use_explicit, resolved_ver = _validate_cross_artifact_consistency(
        dataset_dict, meta, vmeta, manifest, S=S, N=N, T_in=T_in, T_out=T_out
    )
    if use_explicit:
        xv = dataset_dict["X_valid"]
        yv = dataset_dict["Y_valid"]
        if not isinstance(xv, Tensor) or xv.dtype != torch.bool:
            raise ValueError(f"X_valid must be a torch.bool Tensor, got {type(xv).__name__} dtype={getattr(xv, 'dtype', None)}")
        if not isinstance(yv, Tensor) or yv.dtype != torch.bool:
            raise ValueError(f"Y_valid must be a torch.bool Tensor, got {type(yv).__name__} dtype={getattr(yv, 'dtype', None)}")
        if xv.shape != (S, N, T_in, F):
            raise ValueError(f"X_valid shape {tuple(xv.shape)} != expected {(S, N, T_in, F)}")
        if yv.shape != (S, N, T_out):
            raise ValueError(f"Y_valid shape {tuple(yv.shape)} != expected {(S, N, T_out)}")
        vmeta["validity_schema_version"] = resolved_ver
        vmeta["validity_source"] = f"explicit:{resolved_ver}"
        return vmeta, xv.detach().cpu().clone(), yv.detach().cpu().clone()

    raise ValueError(
        "Dataset lacks explicit 'X_valid' and 'Y_valid' observation validity masks. "
        "Refusing to infer validity from manifest claims, row counts, or finite values; "
        "rebuild the dataset from verifiable raw/generator data with explicit masks using: "
        "python scripts/build_graph.py --traffic-path <traffic_csv> --out-dir <new_out_dir>"
    )


# ══════════════════════════════════════════════════════════════════════════════
# CAUSAL HISTORICAL LABEL STORE & FORECAST CONTEXT
# ══════════════════════════════════════════════════════════════════════════════
class HistoricalLabelStore:
    """Canonical timestamp-indexed historical target store with causal + permission guard.

    Instances may ONLY be built via ``from_windowed_history`` or
    ``from_canonical_observations`` after supplying explicit ``valid_mask``,
    ``permitted_mask``, and ``history_policy``.
    """

    def __init__(
        self,
        *,
        interval_min: Optional[int] = None,
        _token: object = None,
        _provenance: Optional[dict[str, Any]] = None,
    ):
        if _token is not _STORE_FACTORY_TOKEN:
            raise PermissionError(
                "Direct HistoricalLabelStore instantiation is disallowed; use a permission-verified factory "
                "(from_windowed_history or from_canonical_observations)."
            )
        self.interval_min = interval_min
        self._factory_token = _token
        self._provenance = dict(_provenance or {})
        self._by_node: dict[int, dict[int, float]] = {}
        self._avail_by_node: dict[int, dict[int, int]] = {}
        self._ts_to_row: dict[int, int] = {}
        self._matrix_vals = None  # optional np.ndarray (U, N) float32/float64
        self._matrix_avail = None  # optional np.ndarray (U, N) int64 (publication/availability ts)

    @classmethod
    def from_canonical_observations(
        cls,
        timestamps: Sequence[Any],
        values: Tensor,
        *,
        valid_mask: Tensor,
        permitted_mask: Tensor,
        history_policy: str,
        available_timestamps: Optional[Any] = None,
        interval_min: Optional[int] = None,
        source_id: str = "canonical_observations",
    ) -> "HistoricalLabelStore":
        """Build canonical ``(T, N)`` store keyed strictly by measurement ``timestamps``.

        Optional ``available_timestamps`` (1D ``(T,)`` or 2D ``(T, N)``) is tracked
        separately as a release gate so seasonal lookup still indexes by measurement time.
        """
        if history_policy not in ALLOWED_HISTORY_POLICIES:
            raise ValueError(f"Unsupported history_policy {history_policy!r}")
        if values.ndim != 2:
            raise ValueError(f"Expected 2D (T, N) values, got {tuple(values.shape)}")
        if not isinstance(valid_mask, Tensor) or valid_mask.dtype != torch.bool or valid_mask.shape != values.shape:
            raise ValueError("valid_mask must be a torch.bool Tensor matching values shape (T, N)")
        if not isinstance(permitted_mask, Tensor) or permitted_mask.dtype != torch.bool or permitted_mask.shape != values.shape:
            raise ValueError("permitted_mask must be a torch.bool Tensor matching values shape (T, N)")

        ts_list = [parse_timestamp_seconds(t) for t in timestamps]
        if len(ts_list) != values.shape[0]:
            raise ValueError("timestamps length mismatch with values first dimension")
        if len(set(ts_list)) != len(ts_list):
            raise ValueError("Duplicate timestamps are not allowed in HistoricalLabelStore")

        avail_mat: Optional[list[list[int]]] = None
        if available_timestamps is not None:
            if isinstance(available_timestamps, (str, bytes)):
                raise ValueError("available_timestamps must have shape (T,) or (T, N)")
            if isinstance(available_timestamps, Tensor):
                if available_timestamps.ndim not in (1, 2):
                    raise ValueError(f"available_timestamps must be 1D (T,) or 2D (T, N), got {tuple(available_timestamps.shape)}")
                avail_rows = available_timestamps.detach().cpu().tolist()
            elif hasattr(available_timestamps, "ndim"):
                if int(available_timestamps.ndim) not in (1, 2):
                    raise ValueError(f"available_timestamps must be 1D (T,) or 2D (T, N), got {tuple(available_timestamps.shape)}")
                avail_rows = available_timestamps.tolist()
            else:
                avail_rows = list(available_timestamps)
            if len(avail_rows) != values.shape[0]:
                raise ValueError("available_timestamps length mismatch with values first dimension")
            first_a = avail_rows[0] if avail_rows else None
            is_2d_a = bool(avail_rows) and hasattr(first_a, "__len__") and not isinstance(first_a, (str, bytes))
            if is_2d_a:
                avail_mat = []
                for ti, row in enumerate(avail_rows):
                    r_list = list(row)
                    if len(r_list) != values.shape[1]:
                        raise ValueError(f"available_timestamps[{ti}] length {len(r_list)} != N={values.shape[1]}")
                    avail_mat.append([max(ts_list[ti], parse_timestamp_seconds(v)) for v in r_list])
            else:
                avail_1d = [max(ts_list[ti], parse_timestamp_seconds(v)) for ti, v in enumerate(avail_rows)]
                avail_mat = [[avail_1d[ti]] * values.shape[1] for ti in range(values.shape[0])]

        effective = valid_mask.detach().cpu() & permitted_mask.detach().cpu() & torch.isfinite(values.detach().cpu())
        vals_masked = torch.where(effective, values.detach().cpu().float(), torch.tensor(float("nan")))
        store = cls(
            interval_min=interval_min,
            _token=_STORE_FACTORY_TOKEN,
            _provenance={
                "history_policy": history_policy,
                "source_id": source_id,
                "valid_hash": _hash_bool_tensor(valid_mask),
                "permitted_hash": _hash_bool_tensor(permitted_mask),
                "has_available_timestamps": available_timestamps is not None,
            },
        )
        for ti, ts_s in enumerate(ts_list):
            for ni in range(values.shape[1]):
                if bool(effective[ti, ni]):
                    store._by_node.setdefault(ni, {})[ts_s] = float(vals_masked[ti, ni].item())
                    if avail_mat is not None:
                        store._avail_by_node.setdefault(ni, {})[ts_s] = int(avail_mat[ti][ni])
        return store

    @classmethod
    def from_windowed_history(
        cls,
        Y_history: Tensor,
        *,
        valid_mask: Tensor,
        permitted_mask: Tensor,
        target_timestamps: Any,
        history_policy: str,
        available_timestamps: Optional[Any] = None,
        interval_min: Optional[int] = None,
        source_id: str = "windowed_history",
    ) -> "HistoricalLabelStore":
        """Build canonical measurement-timestamp store from windowed history.

        Invalid (``~valid_mask``) and disallowed (``~permitted_mask``) entries are
        scrubbed to ``NaN`` BEFORE deduplication. Supports both shared ``(S, T_out)``
        and per-node ``(S, N, T_out)`` target measurement timestamps. Optional
        ``available_timestamps`` is stored separately as a cutoff release gate so
        seasonal lookup keys remain strictly measurement timestamps. When multiple
        permitted valid windows cover the same ``(ts, node)``, the smallest horizon
        step ``h`` (and earliest sample on tie) is chosen deterministically.
        """
        import numpy as np

        if history_policy not in ALLOWED_HISTORY_POLICIES:
            raise ValueError(f"Unsupported history_policy {history_policy!r}")
        if Y_history.ndim != 3:
            raise ValueError(f"Y_history must be 3D (S, N, T_out), got {tuple(Y_history.shape)}")
        if not isinstance(valid_mask, Tensor) or valid_mask.dtype != torch.bool or valid_mask.shape != Y_history.shape:
            raise ValueError("valid_mask must be a torch.bool Tensor matching Y_history shape (S, N, T_out)")
        if not isinstance(permitted_mask, Tensor) or permitted_mask.dtype != torch.bool or permitted_mask.shape != Y_history.shape:
            raise ValueError("permitted_mask must be a torch.bool Tensor matching Y_history shape (S, N, T_out)")

        S, N, T_out = Y_history.shape
        ts_3d, is_shared = _parse_sample_timestamps(
            target_timestamps,
            expected_s=S,
            expected_n=N,
            expected_t=T_out,
            name="target_timestamps",
            require_strictly_increasing=True,
        )
        if available_timestamps is not None:
            avail_parsed_3d, _ = _parse_sample_timestamps(
                available_timestamps,
                expected_s=S,
                expected_n=N,
                expected_t=T_out,
                name="available_timestamps",
                require_strictly_increasing=False,
            )
            avail_3d = torch.maximum(ts_3d, avail_parsed_3d)
        else:
            avail_3d = None

        # Scrub invalid/disallowed/non-finite values FIRST so masked data never enters store
        effective = valid_mask.detach().cpu() & permitted_mask.detach().cpu() & torch.isfinite(Y_history.detach().cpu())
        y_safe = torch.where(effective, Y_history.detach().cpu().float(), torch.tensor(float("nan"))).numpy()
        v_np = effective.numpy()

        store = cls(
            interval_min=interval_min,
            _token=_STORE_FACTORY_TOKEN,
            _provenance={
                "history_policy": history_policy,
                "source_id": source_id,
                "valid_hash": _hash_bool_tensor(valid_mask),
                "permitted_hash": _hash_bool_tensor(permitted_mask),
                "shared_node_timestamps": is_shared,
                "has_available_timestamps": available_timestamps is not None,
            },
        )

        if is_shared:
            ts_np = ts_3d[:, 0, :].numpy()  # (S, T_out) measurement timestamps
            # Priority order: iterate h=0..T_out-1, s=0..S-1 so (h, s) ascending puts highest priority FIRST
            y_prio = y_safe.transpose(2, 0, 1).reshape(T_out * S, N)
            v_prio = v_np.transpose(2, 0, 1).reshape(T_out * S, N)
            ts_prio = ts_np.T.reshape(T_out * S)

            unique_ts, inv = np.unique(ts_prio, return_inverse=True)
            U = len(unique_ts)
            mat = np.full((U, N), np.nan, dtype=np.float32)
            if avail_3d is not None:
                a_prio = avail_3d.numpy().transpose(2, 0, 1).reshape(T_out * S, N)
                avail_mat = np.full((U, N), np.iinfo(np.int64).max, dtype=np.int64)
            else:
                a_prio = None
                avail_mat = None

            for idx in range(T_out * S - 1, -1, -1):
                m_row = v_prio[idx]
                if m_row.any():
                    u_idx = inv[idx]
                    mat[u_idx, m_row] = y_prio[idx, m_row]
                    if avail_mat is not None and a_prio is not None:
                        avail_mat[u_idx, m_row] = a_prio[idx, m_row]

            store._matrix_vals = mat
            store._matrix_avail = avail_mat
            store._ts_to_row = {int(t): i for i, t in enumerate(unique_ts.tolist())}
            return store

        # Per-node measurement timestamps (S, N, T_out): populate _by_node deterministically with reverse (h, s) priority
        ts_3d_np = ts_3d.numpy()
        a_3d_np = avail_3d.numpy() if avail_3d is not None else None
        for h in range(T_out - 1, -1, -1):
            for s in range(S - 1, -1, -1):
                for n in range(N):
                    if v_np[s, n, h]:
                        m_ts = int(ts_3d_np[s, n, h])
                        store._by_node.setdefault(n, {})[m_ts] = float(y_safe[s, n, h])
                        if a_3d_np is not None:
                            store._avail_by_node.setdefault(n, {})[m_ts] = int(a_3d_np[s, n, h])
        return store

    def lookup_row(self, target_ts: int, *, forecast_as_of: int):
        """Fast row lookup keyed by measurement ``target_ts``, gating ``target_ts < forecast_as_of`` and ``avail_ts < forecast_as_of``."""
        import numpy as np

        cutoff = int(forecast_as_of)
        m_ts = int(target_ts)
        if m_ts >= cutoff:
            return None
        if self._matrix_vals is not None:
            row_idx = self._ts_to_row.get(m_ts)
            if row_idx is not None:
                vals = self._matrix_vals[row_idx]
                if self._matrix_avail is not None:
                    avails = self._matrix_avail[row_idx]
                    return np.where(avails < cutoff, vals, np.nan)
                return vals
        return None

    def lookup(self, target_ts: int, node_idx: int, *, forecast_as_of: int) -> tuple[float, bool]:
        """Causal lookup keyed strictly by measurement ``target_ts``; enforces ``target_ts < forecast_as_of`` and ``avail_ts < forecast_as_of``."""
        cutoff = int(forecast_as_of)
        m_ts = int(target_ts)
        if m_ts >= cutoff:
            return float("nan"), False
        ni = int(node_idx)
        if self._matrix_vals is not None:
            row_idx = self._ts_to_row.get(m_ts)
            if row_idx is not None:
                if self._matrix_avail is not None and int(self._matrix_avail[row_idx, ni]) >= cutoff:
                    return float("nan"), False
                val = float(self._matrix_vals[row_idx, ni])
                if math.isfinite(val):
                    return val, True
        node_map = self._by_node.get(ni)
        if not node_map or m_ts not in node_map:
            return float("nan"), False
        if self._avail_by_node:
            avail_map = self._avail_by_node.get(ni)
            if avail_map is not None and avail_map.get(m_ts, m_ts) >= cutoff:
                return float("nan"), False
        val = node_map[m_ts]
        if not math.isfinite(val):
            return float("nan"), False
        return val, True

    def fingerprint(self) -> str:
        import numpy as np

        h = hashlib.sha256()
        if self._matrix_vals is not None:
            for ts in sorted(self._ts_to_row):
                row_idx = self._ts_to_row[ts]
                row = self._matrix_vals[row_idx]
                h.update(f"{ts}:".encode("utf-8"))
                h.update(np.ascontiguousarray(row, dtype=np.float32).tobytes())
                if self._matrix_avail is not None:
                    h.update(np.ascontiguousarray(self._matrix_avail[row_idx], dtype=np.int64).tobytes())
        for n in sorted(self._by_node):
            avail_map = self._avail_by_node.get(n)
            for ts in sorted(self._by_node[n]):
                if avail_map is not None and ts in avail_map:
                    h.update(f"{n}:{ts}@{avail_map[ts]}={self._by_node[n][ts]:.6f}|".encode("utf-8"))
                else:
                    h.update(f"{n}:{ts}={self._by_node[n][ts]:.6f}|".encode("utf-8"))
        return h.hexdigest()[:16]


def _hash_bool_tensor(mask: Tensor) -> str:
    arr = mask.detach().cpu().to(torch.uint8).contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


@dataclass
class BaselineForecastContext:
    """Leak-isolated context passed into naive baseline predictors (no ``Y_eval``).

    Explicit temporal contract:
    - ``forecast_as_of`` ``(n_eval,)``: cutoff timestamp at which each forecast is issued;
      only input observations and historical labels with BOTH measurement and availability
      timestamp strictly ``< forecast_as_of[i]`` may enter prediction ``i``.
    - ``X_input_timestamps`` ``(n_eval, N, T_in)``: measurement timestamp of every input in ``X_eval``.
    - ``train_target_timestamps`` ``(n_train, N, T_out)``: measurement timestamp of every label in ``Y_train_obs``.
    - ``eval_target_timestamps`` ``(n_eval, N, T_out)``: horizon measurement target timestamps for seasonal lookup.
    """

    X_eval: Tensor
    M_x_eval: Tensor
    X_input_timestamps: Tensor
    Y_train_obs: Tensor
    M_train_y: Tensor
    train_target_timestamps: Tensor
    history_store: HistoricalLabelStore
    forecast_as_of: Tensor
    eval_target_timestamps: Tensor
    meta: dict
    history_policy: str
    X_available_timestamps: Optional[Tensor] = None
    train_available_timestamps: Optional[Tensor] = None
    availability_assumption: str = "observation_measured_ts_assumed_available_at_ts"
    mask_hashes: dict[str, str] = field(default_factory=dict)
    _context_token: Optional[object] = field(default=None, repr=False)


def _resolve_4d_or_3d_target_slice(
    mask: Tensor, *, S: int, N: int, T_in: int, F: int, target_ch: int, name: str
) -> Tensor:
    if not isinstance(mask, Tensor) or mask.dtype != torch.bool:
        raise ValueError(f"{name} must be a torch.bool Tensor, got {type(mask).__name__} dtype={getattr(mask, 'dtype', None)}")
    if mask.shape == (S, N, T_in, F):
        return mask[:, :, :, target_ch].detach().cpu()
    if mask.shape == (S, N, T_in):
        return mask.detach().cpu()
    raise ValueError(
        f"{name} must have shape {(S, N, T_in, F)} or {(S, N, T_in)} (no silent 2D mask expansion), got {tuple(mask.shape)}"
    )


def build_baseline_context(
    *,
    X_eval_raw: Tensor,
    X_input_timestamps: Any,
    Y_train_raw: Tensor,
    train_target_timestamps: Any,
    forecast_as_of: Sequence[Any] | Tensor,
    eval_target_timestamps: Any,
    meta: dict,
    M_x_valid: Tensor,
    M_y_valid: Tensor,
    M_x_access: Optional[Tensor] = None,
    M_train_access: Optional[Tensor] = None,
    Y_history: Optional[Tensor] = None,
    history_target_timestamps: Optional[Any] = None,
    M_history_access: Optional[Tensor] = None,
    X_available_timestamps: Optional[Any] = None,
    train_available_timestamps: Optional[Any] = None,
    history_available_timestamps: Optional[Any] = None,
    history_policy: str = "train_only",
) -> BaselineForecastContext:
    """Build a raw-unit, leak-isolated, self-checking ``BaselineForecastContext``.

    Enforces:
    - Mandatory explicit ``X_input_timestamps``, ``train_target_timestamps``,
      ``forecast_as_of``, and ``eval_target_timestamps`` (no regular-grid synthesis).
    - Immediate causal scrubbing of input observations with effective timestamp
      ``>= forecast_as_of`` right inside the context builder.
    - No ``dataset_dict``, no ``Y_eval``, and under ``train_only`` no non-train ``Y``.
    """
    vmeta = validate_baseline_metadata(meta, require_cadence=True, require_daily_divisible=False)
    if history_policy not in ALLOWED_HISTORY_POLICIES:
        raise ValueError(
            f"Unsupported history_policy {history_policy!r}; expected one of {sorted(ALLOWED_HISTORY_POLICIES)}"
        )
    if history_policy == "train_only" and Y_history is not None:
        raise ValueError("train_only policy forbids passing Y_history containing non-train samples")

    T_in = int(vmeta["T_in"])
    T_out = int(vmeta["T_out"])
    N = int(vmeta["N"])
    F_raw = int(vmeta["F"])
    target_ch = int(vmeta["target_feature"])

    X_eval_unflat = unflatten_history(X_eval_raw, vmeta)
    n_eval = int(X_eval_unflat.shape[0])
    if n_eval <= 0:
        raise ValueError("X_eval_raw cannot be empty")
    if X_eval_unflat.shape[1] != N or X_eval_unflat.shape[2] != T_in or X_eval_unflat.shape[3] != F_raw:
        raise ValueError(
            f"X_eval_raw shape {tuple(X_eval_unflat.shape)} mismatches meta (N={N}, T_in={T_in}, F={F_raw})"
        )

    if Y_train_raw is None or Y_train_raw.ndim != 3:
        raise ValueError(f"Y_train_raw must be 3D (n_train, N, T_out), got {None if Y_train_raw is None else tuple(Y_train_raw.shape)}")
    n_train = int(Y_train_raw.shape[0])
    if n_train <= 0:
        raise ValueError("Y_train_raw cannot be empty")
    if Y_train_raw.shape != (n_train, N, T_out):
        raise ValueError(f"Y_train_raw shape {tuple(Y_train_raw.shape)} != {(n_train, N, T_out)}")

    # Parse & normalize ALL explicit temporal contracts (never synthesize from regular grid)
    cutoff_1d = _parse_cutoff_vector(forecast_as_of, expected_n_eval=n_eval, name="forecast_as_of")
    x_meas_ts_3d, _ = _parse_sample_timestamps(
        X_input_timestamps, expected_s=n_eval, expected_n=N, expected_t=T_in,
        name="X_input_timestamps", require_strictly_increasing=False,
    )
    if X_available_timestamps is not None:
        x_avail_parsed, _ = _parse_sample_timestamps(
            X_available_timestamps, expected_s=n_eval, expected_n=N, expected_t=T_in,
            name="X_available_timestamps", require_strictly_increasing=False,
        )
        x_avail_ts_3d: Optional[Tensor] = torch.maximum(x_meas_ts_3d, x_avail_parsed)
        x_eff_ts_3d = x_avail_ts_3d
    else:
        x_avail_ts_3d = None
        x_eff_ts_3d = x_meas_ts_3d

    tr_meas_ts_3d, _ = _parse_sample_timestamps(
        train_target_timestamps, expected_s=n_train, expected_n=N, expected_t=T_out,
        name="train_target_timestamps", require_strictly_increasing=True,
    )
    if train_available_timestamps is not None:
        tr_avail_parsed, _ = _parse_sample_timestamps(
            train_available_timestamps, expected_s=n_train, expected_n=N, expected_t=T_out,
            name="train_available_timestamps", require_strictly_increasing=False,
        )
        tr_avail_ts_3d: Optional[Tensor] = torch.maximum(tr_meas_ts_3d, tr_avail_parsed)
    else:
        tr_avail_ts_3d = None

    eval_target_ts_3d, _ = _parse_sample_timestamps(
        eval_target_timestamps, expected_s=n_eval, expected_n=N, expected_t=T_out,
        name="eval_target_timestamps", require_strictly_increasing=True,
    )

    # 1. Input validity M_x_valid intersected with M_x_access AND causal (meas < forecast_as_of & avail < forecast_as_of)
    mx_valid_target = _resolve_4d_or_3d_target_slice(
        M_x_valid, S=n_eval, N=N, T_in=T_in, F=F_raw, target_ch=target_ch, name="M_x_valid"
    )
    if M_x_access is not None:
        mx_access_target = _resolve_4d_or_3d_target_slice(
            M_x_access, S=n_eval, N=N, T_in=T_in, F=F_raw, target_ch=target_ch, name="M_x_access"
        )
        mx_perm = mx_valid_target & mx_access_target
    else:
        mx_perm = mx_valid_target

    X_eval = X_eval_unflat.detach().cpu().float().clone()
    x_causal = x_eff_ts_3d < cutoff_1d[:, None, None]
    M_x_eval = mx_perm & torch.isfinite(X_eval[:, :, :, target_ch]) & x_causal
    # Scrub disallowed/invalid/future-input target entries right at construction
    X_eval[:, :, :, target_ch] = torch.where(M_x_eval, X_eval[:, :, :, target_ch], torch.tensor(float("nan")))

    # 2. Train target validity & permission (cutoff filtering per forecast_as_of[i] happens at forecast time)
    if not isinstance(M_y_valid, Tensor) or M_y_valid.dtype != torch.bool:
        raise ValueError("M_y_valid must be a torch.bool Tensor")
    if M_y_valid.shape != (n_train, N, T_out):
        raise ValueError(f"M_y_valid shape {tuple(M_y_valid.shape)} != {(n_train, N, T_out)}")
    mv_tr = M_y_valid.detach().cpu()

    if M_train_access is None:
        ma_tr = torch.ones((n_train, N, T_out), dtype=torch.bool)
    elif not isinstance(M_train_access, Tensor) or M_train_access.dtype != torch.bool or M_train_access.shape != (n_train, N, T_out):
        raise ValueError(f"M_train_access must have shape {(n_train, N, T_out)}, got {getattr(M_train_access, 'shape', None)}")
    else:
        ma_tr = M_train_access.detach().cpu()

    y_tr_raw = Y_train_raw.detach().cpu().float()
    m_tr_eff = mv_tr & ma_tr & torch.isfinite(y_tr_raw)
    Y_train_obs = torch.where(m_tr_eff, y_tr_raw, torch.tensor(float("nan")))

    # 3. Causal HistoricalLabelStore keyed strictly by measurement timestamps, gated separately by availability
    if history_policy == "train_only":
        if M_history_access is None:
            mh_perm_tr = ma_tr
        elif not isinstance(M_history_access, Tensor) or M_history_access.dtype != torch.bool or M_history_access.shape != (n_train, N, T_out):
            raise ValueError(f"M_history_access must have shape {(n_train, N, T_out)} under train_only")
        else:
            mh_perm_tr = M_history_access.detach().cpu() & ma_tr
        resolved_store = HistoricalLabelStore.from_windowed_history(
            Y_train_obs,
            valid_mask=mv_tr,
            permitted_mask=mh_perm_tr,
            target_timestamps=tr_meas_ts_3d,
            available_timestamps=tr_avail_ts_3d,
            history_policy="train_only",
            interval_min=vmeta.get("interval_min"),
            source_id=vmeta.get("validity_source", "train_only"),
        )
        hist_hash = _hash_bool_tensor(mv_tr & mh_perm_tr)
    else:
        if M_history_access is None:
            raise ValueError(
                f"history_policy={history_policy!r} requires an explicit M_history_access permission mask; "
                "refusing to implicitly grant access to validation/test labels."
            )
        if Y_history is None or Y_history.ndim != 3:
            raise ValueError(f"Explicit Y_history (S_hist, N, T_out) is required for history_policy={history_policy!r}")
        S_hist = int(Y_history.shape[0])
        if Y_history.shape != (S_hist, N, T_out):
            raise ValueError(f"Y_history shape {tuple(Y_history.shape)} != {(S_hist, N, T_out)}")
        if not isinstance(M_history_access, Tensor) or M_history_access.dtype != torch.bool or M_history_access.shape != (S_hist, N, T_out):
            raise ValueError(f"M_history_access must be torch.bool of shape {(S_hist, N, T_out)}")
        if history_target_timestamps is None:
            raise ValueError(f"history_target_timestamps is required for history_policy={history_policy!r}")
        hist_meas_ts_3d, _ = _parse_sample_timestamps(
            history_target_timestamps, expected_s=S_hist, expected_n=N, expected_t=T_out,
            name="history_target_timestamps", require_strictly_increasing=True,
        )
        if history_available_timestamps is not None:
            hist_avail_parsed, _ = _parse_sample_timestamps(
                history_available_timestamps, expected_s=S_hist, expected_n=N, expected_t=T_out,
                name="history_available_timestamps", require_strictly_increasing=False,
            )
            hist_avail_3d: Optional[Tensor] = torch.maximum(hist_meas_ts_3d, hist_avail_parsed)
        else:
            hist_avail_3d = None
        mh_perm_full = M_history_access.detach().cpu()
        y_hist_cpu = Y_history.detach().cpu().float()
        resolved_store = HistoricalLabelStore.from_windowed_history(
            y_hist_cpu,
            valid_mask=torch.isfinite(y_hist_cpu) & mh_perm_full,
            permitted_mask=mh_perm_full,
            target_timestamps=hist_meas_ts_3d,
            available_timestamps=hist_avail_3d,
            history_policy=history_policy,
            interval_min=vmeta.get("interval_min"),
            source_id=vmeta.get("validity_source", history_policy),
        )
        hist_hash = _hash_bool_tensor(mh_perm_full)

    if (
        X_available_timestamps is not None
        or train_available_timestamps is not None
        or history_available_timestamps is not None
    ):
        avail_note = "explicit_availability_timestamps_enforced"
    else:
        avail_note = "observation_measured_ts_assumed_available_at_ts"

    return BaselineForecastContext(
        X_eval=X_eval,
        M_x_eval=M_x_eval,
        X_input_timestamps=x_meas_ts_3d,
        Y_train_obs=Y_train_obs,
        M_train_y=m_tr_eff,
        train_target_timestamps=tr_meas_ts_3d,
        history_store=resolved_store,
        forecast_as_of=cutoff_1d,
        eval_target_timestamps=eval_target_ts_3d,
        meta=vmeta,
        history_policy=history_policy,
        X_available_timestamps=x_avail_ts_3d,
        train_available_timestamps=tr_avail_ts_3d,
        availability_assumption=avail_note,
        mask_hashes={
            "M_x_valid": _hash_bool_tensor(M_x_valid),
            "M_x_eval": _hash_bool_tensor(M_x_eval),
            "M_y_valid": _hash_bool_tensor(M_y_valid),
            "M_train_y": _hash_bool_tensor(m_tr_eff),
            "M_history": hist_hash,
        },
        _context_token=_CONTEXT_FACTORY_TOKEN,
    )


def derive_runner_access_masks(
    *,
    S: int,
    N: int,
    T_in: int,
    T_out: int,
    F: int,
    train_idx: Sequence[int],
    eval_idx: Sequence[int],
    M_x_valid: Tensor,
    M_y_valid: Tensor,
    M_x_access: Optional[Tensor] = None,
    M_train_access: Optional[Tensor] = None,
) -> dict[str, Tensor]:
    """Separate raw observation validity from split/scenario access masks for train & multi-seed runners.

    Returns explicit ``M_x`` (input validity & access), ``M_train_y`` (train-only label
    validity & access, ``False`` outside ``train_idx``), and ``M_eval_y`` (raw target
    validity on ``eval_idx`` only).
    """
    if not isinstance(M_x_valid, Tensor) or M_x_valid.dtype != torch.bool or M_x_valid.shape != (S, N, T_in, F):
        raise ValueError(f"M_x_valid must be torch.bool with shape {(S, N, T_in, F)}")
    if not isinstance(M_y_valid, Tensor) or M_y_valid.dtype != torch.bool or M_y_valid.shape != (S, N, T_out):
        raise ValueError(f"M_y_valid must be torch.bool with shape {(S, N, T_out)}")

    xv = M_x_valid.detach().cpu().clone()
    yv = M_y_valid.detach().cpu().clone()
    train_list = [int(i) for i in train_idx]
    eval_list = [int(i) for i in eval_idx]

    if M_x_access is None:
        mx_acc = torch.ones((S, N, T_in, F), dtype=torch.bool)
    else:
        if not isinstance(M_x_access, Tensor) or M_x_access.dtype != torch.bool:
            raise ValueError(f"M_x_access must be torch.bool Tensor, got {type(M_x_access).__name__}")
        mx_acc = _broadcast_sample_node_mask(M_x_access, (S, N, T_in, F), "M_x_access").detach().cpu().clone()
    M_x = xv & mx_acc

    ma_full = torch.zeros((S, N, T_out), dtype=torch.bool)
    if M_train_access is None:
        ma_full[train_list] = True
    else:
        if not isinstance(M_train_access, Tensor) or M_train_access.dtype != torch.bool:
            raise ValueError(f"M_train_access must be torch.bool Tensor, got {type(M_train_access).__name__}")
        mta_cpu = M_train_access.detach().cpu()
        if mta_cpu.shape[0] == S:
            full_acc = _broadcast_sample_node_mask(mta_cpu, (S, N, T_out), "M_train_access")
            ma_full[train_list] = full_acc[train_list]
        elif mta_cpu.shape[0] == len(train_list):
            tr_acc = _broadcast_sample_node_mask(mta_cpu, (len(train_list), N, T_out), "M_train_access")
            ma_full[train_list] = tr_acc
        else:
            raise ValueError(
                f"M_train_access first dimension {mta_cpu.shape[0]} must match S={S} or len(train_idx)={len(train_list)}"
            )
    M_train_y = yv & ma_full
    M_eval_y = yv[eval_list].clone()

    return {
        "M_x_valid": xv,
        "M_x_access": mx_acc,
        "M_x": M_x,
        "M_y_valid": yv,
        "M_train_access": ma_full,
        "M_train_y": M_train_y,
        "M_eval_y": M_eval_y,
    }


def derive_quantity_skew_masks(
    partition: dict,
    *,
    S: int,
    N: int,
    T_in: int,
    T_out: int,
    F: int,
    train_idx: Sequence[int],
    eval_idx: Sequence[int],
    M_x_valid: Tensor,
    M_y_valid: Tensor,
    requested_history_policy: Optional[str] = None,
) -> dict[str, Any]:
    """Combine scenario window access ``node_windows`` ``(S,N)`` with raw observation validity."""
    if not isinstance(M_x_valid, Tensor) or M_x_valid.dtype != torch.bool or M_x_valid.shape != (S, N, T_in, F):
        raise ValueError(f"M_x_valid must be torch.bool with shape {(S, N, T_in, F)}")
    if not isinstance(M_y_valid, Tensor) or M_y_valid.dtype != torch.bool or M_y_valid.shape != (S, N, T_out):
        raise ValueError(f"M_y_valid must be torch.bool with shape {(S, N, T_out)}")

    xv = M_x_valid.detach().cpu()
    yv = M_y_valid.detach().cpu()

    if "node_windows" in partition:
        M_win = torch.zeros((S, N), dtype=torch.bool)
        for v_str, s_list in partition["node_windows"].items():
            M_win[s_list, int(v_str)] = True
    else:
        M_win = torch.ones((S, N), dtype=torch.bool)

    M_x_access = M_win[:, :, None, None].expand(S, N, T_in, F).clone()
    M_x_eff = xv & M_x_access

    M_train_access = torch.zeros((S, N, T_out), dtype=torch.bool)
    M_train_access[list(train_idx)] = M_win[list(train_idx), :, None].expand(len(train_idx), N, T_out)
    M_train_y = yv & M_train_access

    # Held-out scoring validity comes strictly from raw target validity, NOT node_windows or isfinite(Y)
    M_eval_y = yv[list(eval_idx)].clone()

    has_ts_history = "timestamp_history_mask" in partition

    if requested_history_policy is not None and requested_history_policy not in ALLOWED_HISTORY_POLICIES:
        raise ValueError(f"Unsupported history_policy: {requested_history_policy!r}")

    policy = requested_history_policy or "train_only"
    if policy == "train_only":
        if has_ts_history:
            ts_mask = torch.as_tensor(partition["timestamp_history_mask"], dtype=torch.bool)
            if ts_mask.shape != (S, N, T_out):
                raise ValueError(f"timestamp_history_mask shape {tuple(ts_mask.shape)} != {(S, N, T_out)}")
            M_history_access = M_train_access.clone() & ts_mask
        else:
            M_history_access = M_train_access.clone()
    else:
        if not has_ts_history:
            raise ValueError(
                f"quantity_skew only defines window-level (S, N) node_windows, not an explicit timestamp-level history mask; "
                f"cannot open non-train labels under {policy!r} without partition['timestamp_history_mask']. "
                f"Use default 'train_only' or provide an explicit timestamp_history_mask."
            )
        M_history_access = torch.as_tensor(partition["timestamp_history_mask"], dtype=torch.bool)
        if M_history_access.shape != (S, N, T_out):
            raise ValueError(f"timestamp_history_mask shape {tuple(M_history_access.shape)} != {(S, N, T_out)}")

    M_history_y = yv & M_history_access

    return {
        "M_win": M_win,
        "M_x_valid": xv,
        "M_x_access": M_x_access,
        "M_x": M_x_eff,
        "M_y_valid": yv,
        "M_train_access": M_train_access,
        "M_train_y": M_train_y,
        "M_history_access": M_history_access,
        "M_history_y": M_history_y,
        "M_eval_y": M_eval_y,
        "history_policy": policy,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SHARED FALLBACK & BASELINE FORECASTERS (RAW UNITS ONLY)
# ══════════════════════════════════════════════════════════════════════════════
def _compute_means_pre_filtered(Y_train_obs: Tensor, M_train_y: Tensor) -> tuple[Tensor, float]:
    """Internal helper ONLY for callers that already verified all active valid labels < min(forecast_as_of)."""
    if Y_train_obs.ndim != 3 or M_train_y.shape != Y_train_obs.shape:
        raise ValueError("Y_train_obs and M_train_y must share shape (n_train, N, T_out)")
    valid = M_train_y.to(dtype=torch.bool) & torch.isfinite(Y_train_obs)
    if not bool(valid.any()):
        raise ValueError("No valid finite training labels available globally; cannot compute train-only fallback")

    y_f = Y_train_obs.float()
    global_mean = float(y_f[valid].mean().item())
    N = Y_train_obs.shape[1]
    node_means = torch.full((N,), float("nan"), dtype=torch.float32)
    for n in range(N):
        v_n = valid[:, n, :]
        if bool(v_n.any()):
            node_means[n] = float(y_f[:, n, :][v_n].mean().item())
    return node_means, global_mean


def compute_causal_train_means(
    Y_train_obs: Tensor,
    M_train_y: Tensor,
    *,
    train_target_timestamps: Any,
    forecast_as_of: Sequence[Any] | Tensor,
    M_train_access: Optional[Tensor] = None,
    train_available_timestamps: Optional[Any] = None,
    allow_empty: bool = False,
) -> tuple[Tensor, Tensor | float]:
    """Compute per-node and global train means strictly from permitted valid labels with ``meas_ts < forecast_as_of[i]`` and ``avail_ts < forecast_as_of[i]``.

    Requires explicit ``train_target_timestamps`` (shape ``(n_train, T_out)`` or
    ``(n_train, N, T_out)``) and ``forecast_as_of`` (shape ``(n_eval,)``). Never assumes
    monotonic indices or regular grids.
    """
    if not isinstance(Y_train_obs, Tensor) or Y_train_obs.ndim != 3:
        raise ValueError("Y_train_obs must be a 3D (n_train, N, T_out) Tensor")
    if not isinstance(M_train_y, Tensor) or M_train_y.dtype != torch.bool or M_train_y.shape != Y_train_obs.shape:
        raise ValueError("M_train_y must be a torch.bool Tensor matching Y_train_obs shape (n_train, N, T_out)")
    if M_train_access is not None:
        if not isinstance(M_train_access, Tensor) or M_train_access.dtype != torch.bool or M_train_access.shape != Y_train_obs.shape:
            raise ValueError("M_train_access must be a torch.bool Tensor matching Y_train_obs shape (n_train, N, T_out)")
    n_train, N, T_out = Y_train_obs.shape
    cutoff_1d = _parse_cutoff_vector(forecast_as_of, name="forecast_as_of")
    n_eval = int(cutoff_1d.shape[0])

    ts_meas_3d, is_shared = _parse_sample_timestamps(
        train_target_timestamps, expected_s=n_train, expected_n=N, expected_t=T_out,
        name="train_target_timestamps", require_strictly_increasing=True,
    )
    if train_available_timestamps is not None:
        ts_avail_3d, avail_shared = _parse_sample_timestamps(
            train_available_timestamps, expected_s=n_train, expected_n=N, expected_t=T_out,
            name="train_available_timestamps", require_strictly_increasing=False,
        )
        ts_eff_3d = torch.maximum(ts_meas_3d, ts_avail_3d)
        is_shared = is_shared and avail_shared
    else:
        ts_eff_3d = ts_meas_3d

    y_cpu = Y_train_obs.detach().cpu()
    valid = M_train_y.detach().cpu() & torch.isfinite(y_cpu)
    if M_train_access is not None:
        valid = valid & M_train_access.detach().cpu()
    if not bool(valid.any()):
        if not allow_empty:
            raise ValueError("No valid finite training labels available globally; cannot compute train-only fallback")
        return torch.full((n_eval, N), float("nan"), dtype=torch.float32), torch.full((n_eval,), float("nan"), dtype=torch.float32)

    max_active_train_ts = int(ts_eff_3d[valid].max().item())
    min_cutoff = int(cutoff_1d.min().item())

    if max_active_train_ts < min_cutoff:
        return _compute_means_pre_filtered(y_cpu, valid)

    if is_shared:
        # Shared timestamps across nodes: (n_train * T_out, N) vectorized prefix sums
        K = n_train * T_out
        ts_flat = ts_eff_3d[:, 0, :].reshape(K)
        order = torch.argsort(ts_flat, stable=True)
        ts_sorted = ts_flat[order]

        y_kn = y_cpu.permute(0, 2, 1).reshape(K, N)
        v_kn = valid.permute(0, 2, 1).reshape(K, N)
        y_safe = torch.where(v_kn, y_kn.to(torch.float64), torch.zeros((), dtype=torch.float64))

        y_sorted = y_safe[order]
        v_sorted = v_kn[order].to(torch.int64)
        cum_sum = torch.cumsum(y_sorted, dim=0)
        cum_cnt = torch.cumsum(v_sorted, dim=0)
        glob_cum_sum = cum_sum.sum(dim=1)
        glob_cum_cnt = cum_cnt.sum(dim=1)

        pos = torch.searchsorted(ts_sorted, cutoff_1d, right=False) - 1
        has_prev = pos >= 0
        safe_pos = pos.clamp(min=0)

        node_sums = torch.where(has_prev[:, None], cum_sum[safe_pos], torch.zeros((), dtype=torch.float64))
        node_cnts = torch.where(has_prev[:, None], cum_cnt[safe_pos], torch.zeros((), dtype=torch.int64))
        node_means_2d = torch.where(
            node_cnts > 0,
            (node_sums / node_cnts.clamp(min=1).to(torch.float64)).to(torch.float32),
            torch.tensor(float("nan"), dtype=torch.float32),
        )
        glob_sums = torch.where(has_prev, glob_cum_sum[safe_pos], torch.zeros((), dtype=torch.float64))
        glob_cnts = torch.where(has_prev, glob_cum_cnt[safe_pos], torch.zeros((), dtype=torch.int64))
        global_means_1d = torch.where(
            glob_cnts > 0,
            (glob_sums / glob_cnts.clamp(min=1).to(torch.float64)).to(torch.float32),
            torch.tensor(float("nan"), dtype=torch.float32),
        )
    else:
        # Per-node arbitrary timestamps: independent per-node prefix sum + global prefix sum
        node_means_2d = torch.full((n_eval, N), float("nan"), dtype=torch.float32)
        for n in range(N):
            ts_n = ts_eff_3d[:, n, :].reshape(-1)
            y_n = y_cpu[:, n, :].reshape(-1)
            v_n = valid[:, n, :].reshape(-1)
            if not bool(v_n.any()):
                continue
            ord_n = torch.argsort(ts_n, stable=True)
            ts_ns = ts_n[ord_n]
            y_ns = torch.where(v_n, y_n.to(torch.float64), torch.zeros((), dtype=torch.float64))[ord_n]
            v_ns = v_n[ord_n].to(torch.int64)
            cs = torch.cumsum(y_ns, dim=0)
            cc = torch.cumsum(v_ns, dim=0)
            pos_n = torch.searchsorted(ts_ns, cutoff_1d, right=False) - 1
            hp = pos_n >= 0
            sp = pos_n.clamp(min=0)
            sums_n = torch.where(hp, cs[sp], torch.zeros((), dtype=torch.float64))
            cnts_n = torch.where(hp, cc[sp], torch.zeros((), dtype=torch.int64))
            node_means_2d[:, n] = torch.where(
                cnts_n > 0,
                (sums_n / cnts_n.clamp(min=1).to(torch.float64)).to(torch.float32),
                torch.tensor(float("nan"), dtype=torch.float32),
            )

        ts_all = ts_eff_3d.reshape(-1)
        y_all = y_cpu.reshape(-1)
        v_all = valid.reshape(-1)
        ord_g = torch.argsort(ts_all, stable=True)
        ts_gs = ts_all[ord_g]
        y_gs = torch.where(v_all, y_all.to(torch.float64), torch.zeros((), dtype=torch.float64))[ord_g]
        v_gs = v_all[ord_g].to(torch.int64)
        gcs = torch.cumsum(y_gs, dim=0)
        gcc = torch.cumsum(v_gs, dim=0)
        pos_g = torch.searchsorted(ts_gs, cutoff_1d, right=False) - 1
        hpg = pos_g >= 0
        spg = pos_g.clamp(min=0)
        g_sums = torch.where(hpg, gcs[spg], torch.zeros((), dtype=torch.float64))
        g_cnts = torch.where(hpg, gcc[spg], torch.zeros((), dtype=torch.int64))
        global_means_1d = torch.where(
            g_cnts > 0,
            (g_sums / g_cnts.clamp(min=1).to(torch.float64)).to(torch.float32),
            torch.tensor(float("nan"), dtype=torch.float32),
        )

    if not allow_empty and not bool(torch.isfinite(global_means_1d).all()):
        bad = [i for i in range(n_eval) if not bool(torch.isfinite(global_means_1d[i]))]
        raise ValueError(
            f"No valid finite causal training labels strictly prior to forecast_as_of cutoff(s) "
            f"(eval positions {bad[:5]}, earliest cutoff_ts={int(cutoff_1d[bad[0]].item())}); "
            "refusing to leak future training labels."
        )

    return node_means_2d, global_means_1d


def _format_fallback_stats(
    counts: dict[str, int], total_elements: int, *, primary_key: str
) -> dict[str, Any]:
    denom = max(int(total_elements), 1)
    fractions = {k: float(v) / denom for k, v in counts.items()}
    return {
        "counts": dict(counts),
        "fractions": fractions,
        "total_elements": int(total_elements),
        "fallback_fraction": 1.0 - fractions.get(primary_key, 0.0),
    }


def persistence_forecast(
    X_eval: Tensor,
    M_x_eval: Tensor,
    *,
    X_input_timestamps: Any,
    Y_train_raw: Tensor,
    M_train_y: Tensor,
    train_target_timestamps: Any,
    forecast_as_of: Sequence[Any] | Tensor,
    t_out: int,
    target_feature: int,
    M_train_access: Optional[Tensor] = None,
    X_available_timestamps: Optional[Any] = None,
    train_available_timestamps: Optional[Any] = None,
    return_stats: bool = False,
    allow_unresolved: bool = False,
):
    """Repeat the latest valid, finite, available target-feature observation before ``forecast_as_of``.

    Self-filters ``X_eval`` inside the helper by ``X_input_timestamps < forecast_as_of``
    and ``X_available_timestamps < forecast_as_of`` (ordering the latest observation by
    measurement timestamp ``X_input_timestamps``). Always computes causal train-only fallback
    internally from ``Y_train_raw``, ``M_train_y``, and ``train_target_timestamps``; precomputed
    fallback tensors are never accepted.
    """
    if X_eval.ndim != 4:
        raise ValueError(f"persistence_forecast requires X_eval=(n_eval, N, T_in, F), got {tuple(X_eval.shape)}")
    if not isinstance(M_x_eval, Tensor) or M_x_eval.dtype != torch.bool:
        raise ValueError("M_x_eval is mandatory and must be a torch.bool Tensor")
    n_eval, N, T_in, F = X_eval.shape
    if n_eval <= 0:
        raise ValueError("X_eval cannot be empty")
    if not _is_int_like(target_feature) or not (0 <= target_feature < F):
        raise ValueError(f"target_feature={target_feature} out of bounds [0, {F})")
    if not _is_int_like(t_out) or t_out <= 0:
        raise ValueError(f"t_out must be positive integer, got {t_out!r}")

    if not isinstance(Y_train_raw, Tensor) or Y_train_raw.ndim != 3:
        raise ValueError("Y_train_raw is mandatory and must be a 3D (n_train, N, t_out) Tensor")
    if Y_train_raw.shape[0] <= 0 or Y_train_raw.shape[1] != N or Y_train_raw.shape[2] != int(t_out):
        raise ValueError(
            f"Y_train_raw must have non-empty shape (n_train, {N}, {int(t_out)}), got {tuple(Y_train_raw.shape)}"
        )
    if not isinstance(M_train_y, Tensor) or M_train_y.dtype != torch.bool or M_train_y.shape != Y_train_raw.shape:
        raise ValueError("M_train_y must be a torch.bool Tensor matching Y_train_raw shape")
    if M_train_access is not None:
        if not isinstance(M_train_access, Tensor) or M_train_access.dtype != torch.bool or M_train_access.shape != Y_train_raw.shape:
            raise ValueError("M_train_access must be a torch.bool Tensor matching Y_train_raw shape")

    cutoff_1d = _parse_cutoff_vector(forecast_as_of, expected_n_eval=n_eval, name="forecast_as_of")
    x_meas_ts_3d, _ = _parse_sample_timestamps(
        X_input_timestamps, expected_s=n_eval, expected_n=N, expected_t=T_in,
        name="X_input_timestamps", require_strictly_increasing=False,
    )
    if X_available_timestamps is not None:
        x_avail_parsed, _ = _parse_sample_timestamps(
            X_available_timestamps, expected_s=n_eval, expected_n=N, expected_t=T_in,
            name="X_available_timestamps", require_strictly_increasing=False,
        )
        x_avail_ts_3d = torch.maximum(x_meas_ts_3d, x_avail_parsed)
    else:
        x_avail_ts_3d = x_meas_ts_3d

    target_hist = X_eval[:, :, :, target_feature].detach().cpu().float()
    if M_x_eval.shape == (n_eval, N, T_in):
        mx_t = M_x_eval.detach().cpu().to(dtype=torch.bool)
    elif M_x_eval.shape == (n_eval, N, T_in, F):
        mx_t = M_x_eval[:, :, :, target_feature].detach().cpu().to(dtype=torch.bool)
    else:
        raise ValueError(f"M_x_eval shape {tuple(M_x_eval.shape)} incompatible with {(n_eval, N, T_in)}")

    # Helper self-enforces cutoff on BOTH measurement & availability timestamps; latest observation ordered by measurement ts
    valid = (
        mx_t
        & torch.isfinite(target_hist)
        & (x_meas_ts_3d < cutoff_1d[:, None, None])
        & (x_avail_ts_3d < cutoff_1d[:, None, None])
    )

    train_node_fallback, global_train_fallback = compute_causal_train_means(
        Y_train_raw,
        M_train_y,
        train_target_timestamps=train_target_timestamps,
        forecast_as_of=cutoff_1d,
        M_train_access=M_train_access,
        train_available_timestamps=train_available_timestamps,
        allow_empty=True,
    )

    if train_node_fallback.shape == (N,):
        tnf_2d = train_node_fallback.detach().cpu().float().view(1, N).expand(n_eval, N)
    elif train_node_fallback.shape == (n_eval, N):
        tnf_2d = train_node_fallback.detach().cpu().float()
    else:
        raise ValueError(
            f"Unexpected causal train_node_fallback shape {tuple(train_node_fallback.shape)} != ({N},) or {(n_eval, N)}"
        )

    if isinstance(global_train_fallback, Tensor):
        gt = global_train_fallback.detach().cpu().float()
        if gt.ndim == 0:
            gtf_2d = gt.view(1, 1).expand(n_eval, N)
        elif gt.shape == (n_eval,):
            gtf_2d = gt.view(n_eval, 1).expand(n_eval, N)
        else:
            raise ValueError(f"Unexpected causal global_train_fallback shape {tuple(gt.shape)} != () or ({n_eval},)")
    else:
        gtf_2d = torch.full((n_eval, N), float(global_train_fallback), dtype=torch.float32)

    # Pick the valid observation strictly before cutoff with the latest measurement timestamp (tie-break: largest step index)
    has_obs = valid.any(dim=2)  # (n_eval, N)
    min_ts_sentinel = torch.iinfo(torch.int64).min
    valid_ts = torch.where(valid, x_meas_ts_3d, torch.tensor(min_ts_sentinel, dtype=torch.int64))
    max_ts = valid_ts.max(dim=2, keepdim=True).values
    is_latest = valid & (x_meas_ts_3d == max_ts)
    idx_grid = torch.arange(T_in, dtype=torch.int64).view(1, 1, T_in).expand(n_eval, N, T_in)
    picked_idx = torch.where(is_latest, idx_grid, torch.tensor(-1, dtype=torch.int64)).max(dim=2).values.clamp(min=0)
    picked_obs = target_hist.gather(2, picked_idx.unsqueeze(-1)).squeeze(-1)

    val_2d = torch.empty((n_eval, N), dtype=torch.float32)
    branch = torch.empty((n_eval, N), dtype=torch.int64)  # 0=unresolved, 1=input, 2=node_mean, 3=global_mean

    val_2d[has_obs] = picked_obs[has_obs]
    branch[has_obs] = 1

    need_fb = ~has_obs
    if bool(need_fb.any()):
        node_fb_mask = torch.isfinite(tnf_2d)
        gtf_valid = torch.isfinite(gtf_2d)
        has_node_fb = need_fb & node_fb_mask
        has_global_fb = need_fb & (~node_fb_mask) & gtf_valid
        unresolved = need_fb & (~node_fb_mask) & (~gtf_valid)

        if bool(has_node_fb.any()):
            val_2d[has_node_fb] = tnf_2d[has_node_fb]
            branch[has_node_fb] = 2

        if bool(has_global_fb.any()):
            val_2d[has_global_fb] = gtf_2d[has_global_fb]
            branch[has_global_fb] = 3

        if bool(unresolved.any()):
            if not allow_unresolved:
                raise ValueError(
                    "No valid input observation strictly prior to forecast_as_of, "
                    "and no causal train-only fallback available prior to forecast_as_of"
                )
            val_2d[unresolved] = float("nan")
            branch[unresolved] = 0

    pred = val_2d.unsqueeze(-1).expand(n_eval, N, t_out).clone()
    if return_stats:
        counts = {
            "seasonal_lookup": 0,
            "persistence_input": int((branch == 1).sum().item()) * t_out,
            "node_train_mean": int((branch == 2).sum().item()) * t_out,
            "global_train_mean": int((branch == 3).sum().item()) * t_out,
        }
        stats = _format_fallback_stats(counts, n_eval * N * t_out, primary_key="persistence_input")
        stats["branch_codes"] = branch
        return pred, stats
    return pred


def mean_by_node_forecast(
    Y_train_obs: Tensor,
    M_train_y: Tensor,
    *,
    train_target_timestamps: Any,
    forecast_as_of: Sequence[Any] | Tensor,
    M_train_access: Optional[Tensor] = None,
    train_available_timestamps: Optional[Any] = None,
    n_eval: Optional[int] = None,
    return_stats: bool = False,
):
    """Forecast each node's causal train-only valid mean (< ``forecast_as_of``); unseen nodes use causal global mean."""
    cutoff_1d = _parse_cutoff_vector(forecast_as_of, expected_n_eval=n_eval, name="forecast_as_of")
    n_eval_resolved = int(cutoff_1d.shape[0])

    node_means, global_mean = compute_causal_train_means(
        Y_train_obs,
        M_train_y,
        train_target_timestamps=train_target_timestamps,
        forecast_as_of=cutoff_1d,
        M_train_access=M_train_access,
        train_available_timestamps=train_available_timestamps,
        allow_empty=False,
    )

    N, T_out = Y_train_obs.shape[1], Y_train_obs.shape[2]
    if node_means.shape == (N,):
        nm_2d = node_means.detach().cpu().float().view(1, N).expand(n_eval_resolved, N)
    elif node_means.shape == (n_eval_resolved, N):
        nm_2d = node_means.detach().cpu().float()
    else:
        raise ValueError(f"Unexpected node_means shape {tuple(node_means.shape)}")

    if isinstance(global_mean, Tensor):
        gm_2d = global_mean.detach().cpu().float().view(n_eval_resolved, 1).expand(n_eval_resolved, N)
    else:
        gm_2d = torch.full((n_eval_resolved, N), float(global_mean), dtype=torch.float32)

    use_node = torch.isfinite(nm_2d)
    glob_fin = torch.isfinite(gm_2d)
    if bool((~use_node & ~glob_fin).any()):
        raise ValueError("No valid finite causal training labels available prior to forecast_as_of")

    out_2d = torch.where(use_node, nm_2d, gm_2d)
    counts = {
        "seasonal_lookup": 0,
        "persistence_input": 0,
        "node_train_mean": int(use_node.sum().item()) * T_out,
        "global_train_mean": int((~use_node).sum().item()) * T_out,
    }
    pred = out_2d.unsqueeze(-1).expand(n_eval_resolved, N, T_out).clone()
    if return_stats:
        return pred, _format_fallback_stats(counts, n_eval_resolved * N * T_out, primary_key="node_train_mean")
    return pred


def seasonal_naive_forecast(
    *,
    history_store: HistoricalLabelStore,
    X_eval: Tensor,
    M_x_eval: Tensor,
    X_input_timestamps: Any,
    Y_train_raw: Tensor,
    M_train_y: Tensor,
    train_target_timestamps: Any,
    forecast_as_of: Sequence[Any] | Tensor,
    eval_target_timestamps: Any,
    target_feature: int,
    t_out: Optional[int] = None,
    M_train_access: Optional[Tensor] = None,
    X_available_timestamps: Optional[Any] = None,
    train_available_timestamps: Optional[Any] = None,
    return_stats: bool = False,
):
    """Per-(sample, node, horizon) seasonal 24h causal lookup with internally verified fallback.

    Looks up ``eval_target_timestamps - 86400s`` keyed by measurement timestamp in
    ``history_store``, enforcing both measurement ``source_ts < forecast_as_of`` and
    availability ``avail_ts < forecast_as_of``. Always computes causal persistence/train-mean
    fallback internally via ``persistence_forecast``; precomputed fallback tensors are rejected.
    """
    import numpy as np

    if not isinstance(history_store, HistoricalLabelStore) or getattr(history_store, "_factory_token", None) is not _STORE_FACTORY_TOKEN:
        raise PermissionError(
            "seasonal_naive_forecast requires a permission-verified HistoricalLabelStore created through "
            "HistoricalLabelStore.from_windowed_history or from_canonical_observations."
        )
    if X_eval.ndim != 4:
        raise ValueError(f"seasonal_naive_forecast requires X_eval=(n_eval, N, T_in, F), got {tuple(X_eval.shape)}")
    if not isinstance(Y_train_raw, Tensor) or Y_train_raw.ndim != 3:
        raise ValueError("Y_train_raw must be a 3D (n_train, N, T_out) Tensor")
    resolved_t_out = int(Y_train_raw.shape[2]) if t_out is None else int(t_out)
    n_eval, N = int(X_eval.shape[0]), int(X_eval.shape[1])

    cutoff_1d = _parse_cutoff_vector(forecast_as_of, expected_n_eval=n_eval, name="forecast_as_of")
    target_ts_3d, is_shared_targets = _parse_sample_timestamps(
        eval_target_timestamps,
        expected_s=n_eval,
        expected_n=N,
        expected_t=resolved_t_out,
        name="eval_target_timestamps",
        require_strictly_increasing=True,
    )

    fb_pred, fb_stats = persistence_forecast(
        X_eval,
        M_x_eval,
        X_input_timestamps=X_input_timestamps,
        Y_train_raw=Y_train_raw,
        M_train_y=M_train_y,
        train_target_timestamps=train_target_timestamps,
        forecast_as_of=cutoff_1d,
        t_out=resolved_t_out,
        target_feature=target_feature,
        M_train_access=M_train_access,
        X_available_timestamps=X_available_timestamps,
        train_available_timestamps=train_available_timestamps,
        return_stats=True,
        allow_unresolved=True,
    )

    cutoff_list = cutoff_1d.tolist()
    target_ts_np = target_ts_3d.numpy()

    pred_np = fb_pred.detach().cpu().float().numpy().copy()
    branch_np = fb_stats["branch_codes"].detach().cpu().numpy()
    hit_lookup = np.zeros((n_eval, N, resolved_t_out), dtype=bool)
    use_fast_matrix = is_shared_targets and history_store._matrix_vals is not None and not history_store._by_node

    for i in range(n_eval):
        cutoff_ts = int(cutoff_list[i])
        if use_fast_matrix:
            for h in range(resolved_t_out):
                target_ts = int(target_ts_np[i, 0, h])
                source_ts = target_ts - ONE_DAY_SECONDS
                if source_ts >= cutoff_ts:
                    continue
                row = history_store.lookup_row(source_ts, forecast_as_of=cutoff_ts)
                if row is not None:
                    fin = np.isfinite(row)
                    pred_np[i, fin, h] = row[fin]
                    hit_lookup[i, fin, h] = True
        else:
            for h in range(resolved_t_out):
                for n in range(N):
                    target_ts = int(target_ts_np[i, n, h])
                    source_ts = target_ts - ONE_DAY_SECONDS
                    if source_ts >= cutoff_ts:
                        continue
                    val, ok = history_store.lookup(source_ts, n, forecast_as_of=cutoff_ts)
                    if ok:
                        pred_np[i, n, h] = val
                        hit_lookup[i, n, h] = True

    if not np.isfinite(pred_np).all():
        raise ValueError(
            "Seasonal lookup missed and no valid input observation or causal train-only fallback prior to forecast_as_of exists"
        )

    pred = torch.from_numpy(pred_np)
    if return_stats:
        miss = ~hit_lookup
        b3 = np.broadcast_to(branch_np[:, :, None], (n_eval, N, resolved_t_out))
        counts = {
            "seasonal_lookup": int(hit_lookup.sum()),
            "persistence_input": int((miss & (b3 == 1)).sum()),
            "node_train_mean": int((miss & (b3 == 2)).sum()),
            "global_train_mean": int((miss & (b3 == 3)).sum()),
        }
        return pred, _format_fallback_stats(counts, n_eval * N * resolved_t_out, primary_key="seasonal_lookup")
    return pred


def naive_forecast(
    name: str,
    context: BaselineForecastContext,
    *,
    return_stats: bool = False,
):
    """Execute one non-learned reference baseline on a leak-isolated ``BaselineForecastContext``."""
    if not isinstance(context, BaselineForecastContext):
        raise TypeError(
            "naive_forecast requires a BaselineForecastContext created via build_baseline_context(...); "
            "direct raw Y tensors are no longer accepted."
        )
    if getattr(context, "_context_token", None) is not _CONTEXT_FACTORY_TOKEN:
        raise PermissionError(
            "naive_forecast requires a verified BaselineForecastContext created via build_baseline_context(...); "
            "direct instantiation is disallowed."
        )
    if (
        getattr(context, "X_input_timestamps", None) is None
        or getattr(context, "train_target_timestamps", None) is None
        or getattr(context, "forecast_as_of", None) is None
        or getattr(context, "eval_target_timestamps", None) is None
    ):
        raise ValueError(
            "BaselineForecastContext must include explicit X_input_timestamps, train_target_timestamps, "
            "forecast_as_of, and eval_target_timestamps."
        )

    vmeta = context.meta
    target_feature = int(vmeta["target_feature"])
    t_out = int(vmeta["T_out"])
    n_eval = context.X_eval.shape[0]

    if name == "persistence":
        pred, stats = persistence_forecast(
            context.X_eval,
            context.M_x_eval,
            X_input_timestamps=context.X_input_timestamps,
            Y_train_raw=context.Y_train_obs,
            M_train_y=context.M_train_y,
            train_target_timestamps=context.train_target_timestamps,
            forecast_as_of=context.forecast_as_of,
            t_out=t_out,
            target_feature=target_feature,
            X_available_timestamps=context.X_available_timestamps,
            train_available_timestamps=context.train_available_timestamps,
            return_stats=True,
            allow_unresolved=False,
        )
        stats.pop("branch_codes", None)
    elif name == "mean_by_node":
        pred, stats = mean_by_node_forecast(
            context.Y_train_obs,
            context.M_train_y,
            train_target_timestamps=context.train_target_timestamps,
            forecast_as_of=context.forecast_as_of,
            train_available_timestamps=context.train_available_timestamps,
            n_eval=n_eval,
            return_stats=True,
        )
    elif name == "seasonal_naive":
        interval_min = vmeta.get("interval_min")
        if not _is_int_like(interval_min) or 1440 % int(interval_min) != 0:
            raise ValueError(
                f"seasonal_naive requires interval_min dividing 1440 min/day for daily seasonal lag, got {interval_min!r}"
            )
        pred, stats = seasonal_naive_forecast(
            history_store=context.history_store,
            X_eval=context.X_eval,
            M_x_eval=context.M_x_eval,
            X_input_timestamps=context.X_input_timestamps,
            Y_train_raw=context.Y_train_obs,
            M_train_y=context.M_train_y,
            train_target_timestamps=context.train_target_timestamps,
            forecast_as_of=context.forecast_as_of,
            eval_target_timestamps=context.eval_target_timestamps,
            target_feature=target_feature,
            t_out=t_out,
            X_available_timestamps=context.X_available_timestamps,
            train_available_timestamps=context.train_available_timestamps,
            return_stats=True,
        )
    else:
        raise ValueError(f"Unknown naive baseline: {name!r}")

    if return_stats:
        stats.update(
            {
                "target_feature": target_feature,
                "target_name": vmeta["target_name"],
                "target_unit": vmeta["target_unit"],
                "interval_min": vmeta.get("interval_min"),
                "history_policy": context.history_policy,
                "metadata_source": vmeta.get("metadata_source", "explicit"),
                "availability_assumption": context.availability_assumption,
                "mask_hashes": dict(context.mask_hashes),
            }
        )
        return pred, stats
    return pred


def _infer_sample_node_dims(dataset_dict: Optional[dict], meta: dict) -> tuple[Optional[int], Optional[int], int, int]:
    S_len = None
    if isinstance(dataset_dict, dict):
        if "Y" in dataset_dict and hasattr(dataset_dict["Y"], "shape"):
            S_len = int(dataset_dict["Y"].shape[0])
        elif "X" in dataset_dict and hasattr(dataset_dict["X"], "shape"):
            S_len = int(dataset_dict["X"].shape[0])
    if S_len is None and _is_int_like(meta.get("S")):
        S_len = int(meta["S"])
    N = int(meta["N"]) if _is_int_like(meta.get("N")) else None
    T_in = int(meta["T_in"])
    T_out = int(meta["T_out"])
    return S_len, N, T_in, T_out


def extract_dataset_timestamps(dataset_dict: dict, meta: dict) -> dict[str, Any]:
    """Extract explicit input, cutoff (``forecast_as_of``), and target timestamps from a dataset.

    Refuses to fabricate regular-grid timestamps when the dataset omits real
    ``snapshot_timestamps_utc_s`` or explicit per-window timestamp tensors.
    """
    if not isinstance(dataset_dict, dict):
        raise ValueError("dataset_dict must be a dict containing verified timestamps")
    S_len, N, T_in, T_out = _infer_sample_node_dims(dataset_dict, meta)
    if S_len is None or S_len <= 0 or N is None or N <= 0:
        raise ValueError("Cannot extract timestamps without positive sample and node counts S and N")

    in_ts = None
    for key in ("input_timestamps_utc_s", "input_timestamps", "X_input_timestamps"):
        if key in dataset_dict:
            in_ts = dataset_dict[key]
            break

    tgt_ts = None
    for key in ("target_timestamps_utc_s", "target_timestamps"):
        if key in dataset_dict:
            tgt_ts = dataset_dict[key]
            break

    as_of_ts = None
    for key in ("forecast_as_of_utc_s", "forecast_as_of"):
        if key in dataset_dict:
            as_of_ts = dataset_dict[key]
            break

    origin_ts = None
    for key in ("origin_timestamps_utc_s", "origin_timestamps"):
        if key in dataset_dict:
            origin_ts = dataset_dict[key]
            break

    snaps_raw = None
    for key in ("snapshot_timestamps_utc_s", "snapshot_timestamps"):
        if key in dataset_dict:
            snaps_raw = dataset_dict[key]
            break

    timestamp_source = "explicit"
    if snaps_raw is not None:
        raw_list = snaps_raw.tolist() if hasattr(snaps_raw, "tolist") else list(snaps_raw)
        snap_list = [parse_timestamp_seconds(x) for x in raw_list]
        if len(snap_list) < S_len + T_in + T_out - 1:
            raise ValueError(
                f"snapshot_timestamps length {len(snap_list)} < S+T_in+T_out-1={S_len + T_in + T_out - 1}"
            )
        if any(snap_list[i] >= snap_list[i + 1] for i in range(len(snap_list) - 1)):
            raise ValueError("snapshot_timestamps must be strictly increasing")
        derived_in = [snap_list[s : s + T_in] for s in range(S_len)]
        derived_tgt = [snap_list[s + T_in : s + T_in + T_out] for s in range(S_len)]
        derived_as_of = [snap_list[s + T_in] for s in range(S_len)]
        if in_ts is None:
            in_ts = torch.tensor(derived_in, dtype=torch.int64)
        if tgt_ts is None:
            tgt_ts = torch.tensor(derived_tgt, dtype=torch.int64)
        if as_of_ts is None:
            if origin_ts is not None:
                parsed_origins = _parse_cutoff_vector(origin_ts, expected_n_eval=S_len, name="origin_timestamps")
                if not torch.equal(parsed_origins, torch.tensor(derived_as_of, dtype=torch.int64)):
                    raise ValueError(
                        "origin_timestamps_utc_s disagrees with snapshot_timestamps_utc_s[s + T_in]; "
                        "provide explicit forecast_as_of_utc_s if forecast cutoff differs from first target."
                    )
                as_of_ts = parsed_origins
            else:
                as_of_ts = torch.tensor(derived_as_of, dtype=torch.int64)
        timestamp_source = "snapshot_window_first_target_as_of"
    else:
        if as_of_ts is None and origin_ts is not None and in_ts is not None and tgt_ts is not None:
            as_of_ts = origin_ts

    if in_ts is None or tgt_ts is None or as_of_ts is None:
        missing = [
            name
            for name, val in (
                ("input_timestamps", in_ts),
                ("target_timestamps", tgt_ts),
                ("forecast_as_of", as_of_ts),
            )
            if val is None
        ]
        raise ValueError(
            f"Dataset lacks required explicit timestamps {missing} (and snapshot_timestamps_utc_s); "
            "refusing to fabricate regular-grid timestamps or run unverified causal baseline."
        )

    in_3d, in_shared = _parse_sample_timestamps(
        in_ts, expected_s=S_len, expected_n=N, expected_t=T_in, name="input_timestamps"
    )
    tgt_3d, tgt_shared = _parse_sample_timestamps(
        tgt_ts, expected_s=S_len, expected_n=N, expected_t=T_out, name="target_timestamps",
        require_strictly_increasing=True,
    )
    as_of_1d = _parse_cutoff_vector(as_of_ts, expected_n_eval=S_len, name="forecast_as_of")

    in_avail = None
    for key in ("input_available_timestamps_utc_s", "input_available_timestamps"):
        if key in dataset_dict:
            av_3d, av_shared = _parse_sample_timestamps(
                dataset_dict[key], expected_s=S_len, expected_n=N, expected_t=T_in, name=key
            )
            in_avail = av_3d[:, 0, :] if av_shared else av_3d
            break

    tgt_avail = None
    for key in ("target_available_timestamps_utc_s", "target_available_timestamps"):
        if key in dataset_dict:
            tav_3d, tav_shared = _parse_sample_timestamps(
                dataset_dict[key], expected_s=S_len, expected_n=N, expected_t=T_out, name=key
            )
            tgt_avail = tav_3d[:, 0, :] if tav_shared else tav_3d
            break

    return {
        "input_timestamps": in_3d[:, 0, :] if in_shared else in_3d,
        "forecast_as_of": as_of_1d,
        "target_timestamps": tgt_3d[:, 0, :] if tgt_shared else tgt_3d,
        "input_available_timestamps": in_avail,
        "target_available_timestamps": tgt_avail,
        "timestamp_source": timestamp_source,
        "availability_assumption": (
            "explicit_availability_timestamps_enforced"
            if (in_avail is not None or tgt_avail is not None)
            else "observation_measured_ts_assumed_available_at_ts"
        ),
    }


def predict_naive_baseline(
    variant_name: str,
    *,
    X_eval_raw: Tensor,
    X_input_timestamps: Any,
    Y_train_raw: Tensor,
    train_target_timestamps: Any,
    forecast_as_of: Sequence[Any] | Tensor,
    eval_target_timestamps: Any,
    meta: dict,
    M_x_valid: Tensor,
    M_y_valid: Tensor,
    M_x_access: Optional[Tensor] = None,
    M_train_access: Optional[Tensor] = None,
    Y_history: Optional[Tensor] = None,
    history_target_timestamps: Optional[Any] = None,
    M_history_access: Optional[Tensor] = None,
    X_available_timestamps: Optional[Any] = None,
    train_available_timestamps: Optional[Any] = None,
    history_available_timestamps: Optional[Any] = None,
    history_policy: str = "train_only",
    data_dir: Optional[str | Path] = None,
) -> tuple[Tensor, dict]:
    """Generate raw-unit naive baseline predictions with strict self-enforced causal cutoffs.

    Requires pre-sliced ``X_eval_raw``, ``X_input_timestamps``, ``Y_train_raw``,
    ``train_target_timestamps``, ``forecast_as_of``, and ``eval_target_timestamps``.
    Refuses ``dataset_dict``, ``Y_full``, ``Y_eval``, ``X_raw``, or index-only fallbacks.
    """
    if history_policy == "train_only" and Y_history is not None:
        raise ValueError("train_only policy forbids passing Y_history; pass permitted Y_train_raw only")
    resolved_meta = resolve_dataset_metadata(meta, data_dir=data_dir)
    ctx = build_baseline_context(
        X_eval_raw=X_eval_raw,
        X_input_timestamps=X_input_timestamps,
        Y_train_raw=Y_train_raw,
        train_target_timestamps=train_target_timestamps,
        forecast_as_of=forecast_as_of,
        eval_target_timestamps=eval_target_timestamps,
        meta=resolved_meta,
        M_x_valid=M_x_valid,
        M_y_valid=M_y_valid,
        M_x_access=M_x_access,
        M_train_access=M_train_access,
        Y_history=Y_history,
        history_target_timestamps=history_target_timestamps,
        M_history_access=M_history_access,
        X_available_timestamps=X_available_timestamps,
        train_available_timestamps=train_available_timestamps,
        history_available_timestamps=history_available_timestamps,
        history_policy=history_policy,
    )
    pred, diag = naive_forecast(variant_name, ctx, return_stats=True)
    diag["validity_source"] = resolved_meta.get("validity_source", "explicit")
    return pred, diag


def slice_by_sample_index(obj: Any, idx: Sequence[int]) -> Any:
    """Slice a tensor/ndarray/sequence along axis 0 while preserving caller index order."""
    if obj is None:
        return None
    idx_list = [int(i) for i in idx]
    if isinstance(obj, Tensor):
        return obj[idx_list].detach().cpu()
    if hasattr(obj, "ndim") and hasattr(obj, "__getitem__"):
        return obj[idx_list]
    return [obj[i] for i in idx_list]


def slice_causal_timestamps(
    ts_bundle: dict[str, Any],
    *,
    train_idx: Sequence[int],
    eval_idx: Sequence[int],
    include_history: bool = False,
) -> dict[str, Any]:
    """Slice an extracted timestamp bundle cleanly into train/eval prediction inputs."""
    out: dict[str, Any] = {
        "X_input_timestamps": slice_by_sample_index(ts_bundle["input_timestamps"], eval_idx),
        "train_target_timestamps": slice_by_sample_index(ts_bundle["target_timestamps"], train_idx),
        "forecast_as_of": slice_by_sample_index(ts_bundle["forecast_as_of"], eval_idx),
        "eval_target_timestamps": slice_by_sample_index(ts_bundle["target_timestamps"], eval_idx),
        "X_available_timestamps": slice_by_sample_index(ts_bundle.get("input_available_timestamps"), eval_idx),
        "train_available_timestamps": slice_by_sample_index(ts_bundle.get("target_available_timestamps"), train_idx),
    }
    if include_history:
        out["history_target_timestamps"] = ts_bundle["target_timestamps"]
        out["history_available_timestamps"] = ts_bundle.get("target_available_timestamps")
    return out


def evaluate_naive_baseline(
    variant_name: str,
    *,
    X_raw: Optional[Tensor] = None,
    X_eval_raw: Optional[Tensor] = None,
    Y_full: Optional[Tensor] = None,
    Y_train_raw: Optional[Tensor] = None,
    Y_eval: Optional[Tensor] = None,
    Y_history: Optional[Tensor] = None,
    Z: Tensor,
    train_idx: Sequence[int],
    eval_idx: Sequence[int],
    meta: dict,
    dataset_dict: Optional[dict] = None,
    X_input_timestamps: Optional[Any] = None,
    train_target_timestamps: Optional[Any] = None,
    forecast_as_of: Optional[Any] = None,
    eval_target_timestamps: Optional[Any] = None,
    history_target_timestamps: Optional[Any] = None,
    X_available_timestamps: Optional[Any] = None,
    train_available_timestamps: Optional[Any] = None,
    history_available_timestamps: Optional[Any] = None,
    M_x_valid: Optional[Tensor] = None,
    M_y_valid: Optional[Tensor] = None,
    M_x_access: Optional[Tensor] = None,
    M_train_access: Optional[Tensor] = None,
    M_history_access: Optional[Tensor] = None,
    M_history_valid: Optional[Tensor] = None,
    M_eval_y: Optional[Tensor] = None,
    history_policy: str = "train_only",
    data_dir: Optional[str | Path] = None,
) -> tuple[Tensor, dict, dict, dict]:
    """Unified leak-isolated prediction + scoring path shared by train, run_multi_seed, and eval_non_iid.

    Extracts/validates explicit timestamps upfront and slices ONLY eval ``X``,
    train ``Y``, masks, and timestamps before invoking ``predict_naive_baseline``.
    ``Y_eval`` is read strictly AFTER prediction returns.
    """
    if M_x_valid is None or M_y_valid is None:
        if dataset_dict is None:
            raise ValueError("M_x_valid and M_y_valid (or dataset_dict with explicit X_valid/Y_valid masks) are required")
        resolved_meta, xv_use, yv_use = resolve_dataset_contract(
            dataset_dict, meta, data_dir=data_dir
        )
    else:
        if not isinstance(M_x_valid, Tensor) or M_x_valid.dtype != torch.bool:
            raise ValueError(f"M_x_valid must be a torch.bool Tensor, got {type(M_x_valid).__name__} dtype={getattr(M_x_valid, 'dtype', None)}")
        if not isinstance(M_y_valid, Tensor) or M_y_valid.dtype != torch.bool:
            raise ValueError(f"M_y_valid must be a torch.bool Tensor, got {type(M_y_valid).__name__} dtype={getattr(M_y_valid, 'dtype', None)}")
        resolved_meta = resolve_dataset_metadata(meta, data_dir=data_dir)
        xv_use = M_x_valid
        yv_use = M_y_valid

    train_list = [int(i) for i in train_idx]
    eval_list = [int(i) for i in eval_idx]
    if not train_list:
        raise ValueError("train_idx cannot be empty")
    if not eval_list:
        raise ValueError("eval_idx cannot be empty")
    n_train = len(train_list)
    n_eval = len(eval_list)

    N = int(resolved_meta["N"])
    T_in = int(resolved_meta["T_in"])
    T_out = int(resolved_meta["T_out"])

    if (
        X_input_timestamps is None
        or train_target_timestamps is None
        or forecast_as_of is None
        or eval_target_timestamps is None
    ):
        if dataset_dict is None:
            raise ValueError(
                "X_input_timestamps, train_target_timestamps, forecast_as_of, and eval_target_timestamps "
                "are required (no regular-grid synthesis)"
            )
        ts_bundle = extract_dataset_timestamps(dataset_dict, resolved_meta)
        x_in_ts_eval = slice_by_sample_index(ts_bundle["input_timestamps"], eval_list)
        train_tgt_ts = slice_by_sample_index(ts_bundle["target_timestamps"], train_list)
        as_of_eval = slice_by_sample_index(ts_bundle["forecast_as_of"], eval_list)
        eval_tgt_ts = slice_by_sample_index(ts_bundle["target_timestamps"], eval_list)
        if X_available_timestamps is None and ts_bundle["input_available_timestamps"] is not None:
            X_available_timestamps = slice_by_sample_index(ts_bundle["input_available_timestamps"], eval_list)
        if train_available_timestamps is None and ts_bundle["target_available_timestamps"] is not None:
            train_available_timestamps = slice_by_sample_index(ts_bundle["target_available_timestamps"], train_list)
        if history_policy != "train_only":
            if history_target_timestamps is None:
                history_target_timestamps = ts_bundle["target_timestamps"]
            if history_available_timestamps is None:
                history_available_timestamps = ts_bundle["target_available_timestamps"]
    else:
        x_in_ts_eval = X_input_timestamps
        train_tgt_ts = train_target_timestamps
        as_of_eval = forecast_as_of
        eval_tgt_ts = eval_target_timestamps

    if X_eval_raw is not None:
        x_eval_slice = unflatten_history(X_eval_raw, resolved_meta).detach().cpu()
        if x_eval_slice.shape[0] != n_eval:
            raise ValueError(f"X_eval_raw length {x_eval_slice.shape[0]} != len(eval_idx)={n_eval}")
        mx_valid_eval = xv_use.detach().cpu() if xv_use.shape[0] == n_eval else xv_use[eval_list].detach().cpu()
        if M_x_access is not None:
            mx_access_eval = (
                M_x_access.detach().cpu() if M_x_access.shape[0] == n_eval else M_x_access[eval_list].detach().cpu()
            )
        else:
            mx_access_eval = None
    elif X_raw is not None:
        x_eval_slice = unflatten_history(X_raw, resolved_meta)[eval_list].detach().cpu()
        mx_valid_eval = xv_use.detach().cpu() if xv_use.shape[0] == n_eval and X_raw.shape[0] != n_eval else xv_use[eval_list].detach().cpu()
        if M_x_access is not None:
            mx_access_eval = (
                M_x_access.detach().cpu()
                if (M_x_access.shape[0] == n_eval and X_raw.shape[0] != n_eval)
                else M_x_access[eval_list].detach().cpu()
            )
        else:
            mx_access_eval = None
    else:
        raise ValueError("Either X_raw or X_eval_raw must be provided")

    if Y_train_raw is not None:
        y_train_only = Y_train_raw.detach().cpu()
        if y_train_only.shape[0] != n_train:
            raise ValueError(f"Y_train_raw length {y_train_only.shape[0]} != len(train_idx)={n_train}")
        yv_train_only = yv_use.detach().cpu() if yv_use.shape[0] == n_train else yv_use[train_list].detach().cpu()
    elif Y_full is not None:
        y_train_only = Y_full[train_list].detach().cpu()
        yv_train_only = (
            yv_use.detach().cpu() if (yv_use.shape[0] == n_train and Y_full.shape[0] != n_train) else yv_use[train_list].detach().cpu()
        )
    else:
        raise ValueError("Either Y_train_raw or Y_full must be provided")

    ma_train = (
        M_train_access[train_list].detach().cpu()
        if (M_train_access is not None and M_train_access.shape[0] != n_train)
        else (M_train_access.detach().cpu() if M_train_access is not None else None)
    )

    if history_policy == "train_only":
        mh_train = (
            M_history_access[train_list].detach().cpu()
            if (M_history_access is not None and M_history_access.shape[0] != n_train)
            else (M_history_access.detach().cpu() if M_history_access is not None else None)
        )
        pred, diag = predict_naive_baseline(
            variant_name,
            X_eval_raw=x_eval_slice,
            X_input_timestamps=x_in_ts_eval,
            Y_train_raw=y_train_only,
            train_target_timestamps=train_tgt_ts,
            forecast_as_of=as_of_eval,
            eval_target_timestamps=eval_tgt_ts,
            meta=resolved_meta,
            M_x_valid=mx_valid_eval,
            M_y_valid=yv_train_only,
            M_x_access=mx_access_eval,
            M_train_access=ma_train,
            M_history_access=mh_train,
            X_available_timestamps=X_available_timestamps,
            train_available_timestamps=train_available_timestamps,
            history_policy="train_only",
            data_dir=data_dir,
        )
    else:
        if M_history_access is None:
            raise ValueError(
                f"history_policy={history_policy!r} requires explicit M_history_access; "
                "refusing to open validation/test labels implicitly."
            )
        y_hist_src = Y_history if Y_history is not None else Y_full
        if y_hist_src is None:
            raise ValueError(f"history_policy={history_policy!r} requires permitted Y_history or Y_full")
        if history_target_timestamps is None:
            raise ValueError(f"history_policy={history_policy!r} requires explicit history_target_timestamps")
        mh_cpu = M_history_access.detach().cpu()
        if not isinstance(M_history_access, Tensor) or mh_cpu.dtype != torch.bool or mh_cpu.shape != y_hist_src.shape:
            raise ValueError(f"M_history_access must be torch.bool matching history shape {tuple(y_hist_src.shape)}")
        if M_history_valid is not None:
            if not isinstance(M_history_valid, Tensor) or M_history_valid.dtype != torch.bool or M_history_valid.shape != y_hist_src.shape:
                raise ValueError(f"M_history_valid must be torch.bool matching history shape {tuple(y_hist_src.shape)}")
            yv_hist_mask = M_history_valid.detach().cpu()
        elif yv_use.shape == y_hist_src.shape:
            yv_hist_mask = yv_use.detach().cpu()
        else:
            raise ValueError(
                f"history_policy={history_policy!r} requires explicit M_history_valid (or full-shape M_y_valid matching "
                f"{tuple(y_hist_src.shape)}); refusing to assume all historical labels are valid."
            )
        mh_eff_hist = mh_cpu & yv_hist_mask
        y_hist_masked = torch.where(mh_eff_hist, y_hist_src.detach().cpu().float(), torch.tensor(float("nan")))
        pred, diag = predict_naive_baseline(
            variant_name,
            X_eval_raw=x_eval_slice,
            X_input_timestamps=x_in_ts_eval,
            Y_train_raw=y_train_only,
            train_target_timestamps=train_tgt_ts,
            forecast_as_of=as_of_eval,
            eval_target_timestamps=eval_tgt_ts,
            meta=resolved_meta,
            M_x_valid=mx_valid_eval,
            M_y_valid=yv_train_only,
            M_x_access=mx_access_eval,
            M_train_access=ma_train,
            Y_history=y_hist_masked,
            history_target_timestamps=history_target_timestamps,
            M_history_access=mh_eff_hist,
            X_available_timestamps=X_available_timestamps,
            train_available_timestamps=train_available_timestamps,
            history_available_timestamps=history_available_timestamps,
            history_policy=history_policy,
            data_dir=data_dir,
        )

    # Evaluation targets are strictly isolated to scoring AFTER prediction completes
    if Y_eval is not None:
        true_eval = Y_eval.detach().cpu().float()
    elif Y_full is not None:
        true_eval = Y_full[eval_list].detach().cpu().float()
    else:
        raise ValueError("Either Y_eval or Y_full is required for post-prediction metric scoring")

    eval_mask = (
        M_eval_y.detach().cpu().to(dtype=torch.bool)
        if M_eval_y is not None
        else yv_use[eval_list].detach().cpu().to(dtype=torch.bool)
    )
    mape_eps = resolved_meta.get("mape_eps")
    test_metrics = compute_metrics(pred, true_eval, mape_eps=mape_eps, valid_mask=eval_mask)
    zone_metrics = compute_zone_stratified_metrics(
        pred, true_eval, Z.detach().cpu(), resolved_meta["zone_types"], valid_mask=eval_mask
    )
    return pred, test_metrics, zone_metrics, diag
