"""
utils/eval_protocol.py
=======================
Shared evaluation protocol cho Zone-Aware-GNN.

Mọi script (train.py, eval_non_iid.py, run_multi_seed.py) PHẢI dùng
module này để đảm bảo:
  1. Chronological split + purge gap (không temporal leakage)
  2. Normalization fit CHỈ trên train hợp lệ, được phép quan sát và hữu hạn
  3. Metrics tính trên dữ liệu đã inverse-transform và chọn phần tử target hợp lệ
  4. Zone-stratified metrics trên phần tử target hợp lệ

Không thay đổi kiến trúc model. Giữ tương thích X/Y/A/Z interface.
"""

from __future__ import annotations

import math
import subprocess
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from utils.normalizer import ZScoreNormalizer

# ── Constants ─────────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2
PURGE_GAP_DEFAULT = 35  # = T_in(12) + T_out(24) - 1

MAPE_EPS = 0.05

_UNIT_DEFAULT_MAPE_EPS = {
    "ratio": MAPE_EPS,
    "km/h": 1.0,
    "kmh": 1.0,
    "m/s": 0.5,
    "seconds": 1.0,
    "s": 1.0,
}


def resolve_mape_eps(
    meta: Optional[dict] = None,
    *,
    target_unit: Optional[str] = None,
    mape_eps: Optional[float] = None,
) -> Optional[float]:
    """Resolve unit-aware MAPE threshold so all models in a scenario match."""
    if mape_eps is not None:
        val = float(mape_eps)
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"mape_eps must be finite positive, got {mape_eps!r}")
        return val
    if meta is not None and "mape_eps" in meta:
        raw = meta["mape_eps"]
        if raw is None:
            return None
        val = float(raw)
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"meta['mape_eps'] must be finite positive or None, got {raw!r}")
        return val
    unit = target_unit if target_unit is not None else (meta.get("target_unit") if meta else None)
    if unit is None:
        return MAPE_EPS
    return _UNIT_DEFAULT_MAPE_EPS.get(str(unit).strip().lower(), None)


# ══════════════════════════════════════════════════════════════════════════════
# 1. CHRONOLOGICAL SPLIT WITH PURGE GAP
# ══════════════════════════════════════════════════════════════════════════════
def chronological_split(
    S: int,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    purge_gap: int = PURGE_GAP_DEFAULT,
) -> tuple[list[int], list[int], list[int]]:
    """
    Chia S mẫu theo thứ tự thời gian với purge gap giữa các tập.

    Purge gap = T_in + T_out - 1 loại bỏ các mẫu có cửa sổ trượt
    chồng lấp với tập liền trước, ngăn model thấy future data.

    Sơ đồ (S=637, T_in=12, T_out=24, gap=35):
      |←── train=445 ──→|← 35 →|← val=64 →|← 35 →|←── test=58 ──→|
       idx 0          444       480       543       578            636
    """
    n_train = int(S * train_ratio)
    n_val   = int(S * val_ratio)

    val_start  = n_train + purge_gap
    val_end    = val_start + n_val
    test_start = val_end + purge_gap

    if test_start >= S:
        raise ValueError(
            f"Dataset quá nhỏ ({S} mẫu) với purge_gap={purge_gap}. "
            f"Cần ít nhất {n_train + n_val + 2 * purge_gap + 1} mẫu."
        )

    train_idx = list(range(0, n_train))
    val_idx   = list(range(val_start, val_end))
    test_idx  = list(range(test_start, S))
    return train_idx, val_idx, test_idx


# ══════════════════════════════════════════════════════════════════════════════
# 2. NORMALIZATION — FIT ONLY ON VALID & PERMITTED TRAIN ELEMENTS
# ══════════════════════════════════════════════════════════════════════════════
def _expand_x_mask(x_slice: Tensor, x_valid_slice: Optional[Tensor]) -> Tensor:
    finite = torch.isfinite(x_slice)
    if x_valid_slice is None:
        return finite
    mask = x_valid_slice.to(device=x_slice.device, dtype=torch.bool)
    if mask.shape == x_slice.shape:
        return mask & finite
    if mask.shape == x_slice.shape[:-1]:
        return mask.unsqueeze(-1).expand_as(x_slice) & finite
    raise ValueError(
        f"x_valid train slice shape {tuple(mask.shape)} must match "
        f"{tuple(x_slice.shape)} or {tuple(x_slice.shape[:-1])}"
    )


def _expand_y_mask(y_slice: Tensor, y_valid_slice: Optional[Tensor]) -> Tensor:
    finite = torch.isfinite(y_slice)
    if y_valid_slice is None:
        return finite
    mask = y_valid_slice.to(device=y_slice.device, dtype=torch.bool)
    if mask.shape != y_slice.shape:
        raise ValueError(
            f"y_valid train slice shape {tuple(mask.shape)} must match {tuple(y_slice.shape)}"
        )
    return mask & finite


def _fit_zscore_masked(
    tensor: Tensor,
    valid_mask: Tensor,
    *,
    allow_global_fallback: bool = False,
    eps: float = 1e-8,
) -> ZScoreNormalizer:
    """Fit ZScoreNormalizer strictly over valid, finite elements (never NaN/hidden)."""
    if tensor.shape != valid_mask.shape:
        raise ValueError(f"Shape mismatch between tensor {tuple(tensor.shape)} and mask {tuple(valid_mask.shape)}")
    if tensor.dim() < 2:
        raise ValueError(f"Tensor phải có ít nhất 2 chiều, nhận được shape {tuple(tensor.shape)}")

    last_dim = tensor.shape[-1]
    x_flat = tensor.reshape(-1, last_dim).float()
    m_flat = valid_mask.reshape(-1, last_dim).to(dtype=torch.bool)

    if bool(m_flat.all()):
        norm = ZScoreNormalizer(eps=eps)
        norm.fit(tensor)
        return norm

    if not bool(m_flat.any()):
        raise ValueError("No valid finite training elements; cannot fit ZScoreNormalizer")

    global_vals = x_flat[m_flat]
    global_mean = global_vals.mean()
    global_std = global_vals.std() if global_vals.numel() >= 2 else torch.tensor(1.0, dtype=torch.float32)
    if float(global_std) < eps or not bool(torch.isfinite(global_std)):
        global_std = torch.tensor(1.0, dtype=torch.float32)

    means = torch.empty(last_dim, dtype=torch.float32, device=tensor.device)
    stds = torch.empty(last_dim, dtype=torch.float32, device=tensor.device)
    for d in range(last_dim):
        col_m = m_flat[:, d]
        if not bool(col_m.any()):
            if not allow_global_fallback:
                raise ValueError(
                    f"No valid finite training observations for feature dimension {d}; cannot fit ZScoreNormalizer"
                )
            means[d] = global_mean
            stds[d] = global_std
            continue
        vals = x_flat[col_m, d]
        means[d] = vals.mean()
        if vals.numel() < 2:
            stds[d] = 1.0
        else:
            sd = vals.std()
            stds[d] = sd if float(sd) >= eps else 1.0

    norm = ZScoreNormalizer(eps=eps)
    norm.mean = means
    norm.std = stds
    norm.fitted = True
    return norm


def fit_normalizers(
    X: Tensor,
    Y: Tensor,
    train_idx: list[int],
    *,
    x_valid: Optional[Tensor] = None,
    y_valid: Optional[Tensor] = None,
) -> tuple[ZScoreNormalizer, ZScoreNormalizer, Tensor, Tensor]:
    """
    Fit Z-Score normalizer chỉ trên train_idx (và phần tử hợp lệ, hữu hạn nếu có mask),
    transform toàn bộ dataset.

    Returns:
        x_normalizer, y_normalizer, X_norm, Y_norm
    """
    if not train_idx:
        raise ValueError("train_idx cannot be empty when fitting normalizers")

    X_tr = X[train_idx]
    Y_tr = Y[train_idx]
    x_valid_tr = x_valid[train_idx] if x_valid is not None else None
    y_valid_tr = y_valid[train_idx] if y_valid is not None else None

    x_mask = _expand_x_mask(X_tr, x_valid_tr)
    y_mask = _expand_y_mask(Y_tr, y_valid_tr)

    x_normalizer = _fit_zscore_masked(X_tr, x_mask, allow_global_fallback=False)
    y_normalizer = _fit_zscore_masked(Y_tr, y_mask, allow_global_fallback=True)

    X_norm = x_normalizer.transform(X)
    Y_norm = y_normalizer.transform(Y)

    return x_normalizer, y_normalizer, X_norm, Y_norm


# ══════════════════════════════════════════════════════════════════════════════
# 3. METRICS (SELECT VALID ELEMENTS BEFORE COMPUTATION)
# ══════════════════════════════════════════════════════════════════════════════
def _compute_masked_vector_metrics(
    p_valid: Tensor, t_valid: Tensor, mape_eps: Optional[float]
) -> tuple[float, float, float, float]:
    if not bool(torch.isfinite(p_valid).all()):
        raise ValueError("Non-finite prediction encountered at valid evaluation target")
    if not bool(torch.isfinite(t_valid).all()):
        raise ValueError("Non-finite target encountered at valid evaluation target")

    diff = p_valid - t_valid
    abs_err = diff.abs()
    mae = abs_err.mean().item()
    rmse = (diff ** 2).mean().sqrt().item()

    if mape_eps is not None and math.isfinite(float(mape_eps)):
        eps_mask = t_valid.abs() >= float(mape_eps)
        if int(eps_mask.sum().item()) > 0:
            mape = (abs_err[eps_mask] / t_valid[eps_mask].abs()).mean().item() * 100.0
        else:
            mape = float("nan")
    else:
        mape = float("nan")

    denom = t_valid.abs().sum().item()
    wape = abs_err.sum().item() / (denom + 1e-8) * 100.0
    return mae, rmse, mape, wape


def compute_metrics(
    pred: Tensor,
    true: Tensor,
    mape_eps: Optional[float] = MAPE_EPS,
    *,
    valid_mask: Optional[Tensor] = None,
    allow_empty: bool = False,
) -> dict:
    """
    pred, true: (S, N, T_out) — ĐÃ inverse-transform về đơn vị gốc.
    Chỉ chọn phần tử có ``valid_mask == True`` trước khi tính MAE/RMSE/MAPE/WAPE;
    không nhân mask để tránh ``NaN * 0`` hoặc làm sai mẫu số.
    """
    if pred.shape != true.shape:
        raise ValueError(f"pred shape {tuple(pred.shape)} != true shape {tuple(true.shape)}")

    if valid_mask is not None:
        if valid_mask.shape != true.shape:
            raise ValueError(f"valid_mask shape {tuple(valid_mask.shape)} != true shape {tuple(true.shape)}")
        valid = valid_mask.to(device=true.device, dtype=torch.bool)
    else:
        valid = torch.ones_like(true, dtype=torch.bool)

    n_valid = int(valid.sum().item())
    n_total = int(true.numel())
    eps_record = float(mape_eps) if (mape_eps is not None and math.isfinite(float(mape_eps))) else float("nan")

    if n_valid == 0:
        if not allow_empty:
            raise ValueError("No valid evaluation targets in valid_mask; cannot compute metrics")
        res = {
            "MAE": float("nan"),
            "RMSE": float("nan"),
            "MAPE": float("nan"),
            "WAPE": float("nan"),
            "valid_targets": 0,
            "total_targets": n_total,
            "mape_eps": eps_record,
            "status": "no_valid_targets",
        }
        if pred.ndim == 3 and pred.shape[2] > 1:
            for t in range(pred.shape[2]):
                res[f"MAE_{t+1}"] = float("nan")
                res[f"RMSE_{t+1}"] = float("nan")
                res[f"MAPE_{t+1}"] = float("nan")
                res[f"WAPE_{t+1}"] = float("nan")
                res[f"valid_targets_{t+1}"] = 0
        return res

    p_valid = pred[valid].float()
    t_valid = true[valid].float()
    mae, rmse, mape, wape = _compute_masked_vector_metrics(p_valid, t_valid, mape_eps)

    res = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "WAPE": wape,
        "valid_targets": n_valid,
        "total_targets": n_total,
        "mape_eps": eps_record,
        "status": "ok",
    }

    # Bóc tách theo Horizon (nếu đầu vào là 3D: Batch x Node x T_out)
    if pred.ndim == 3 and pred.shape[2] > 1:
        T_out = pred.shape[2]
        for t in range(T_out):
            vt = valid[:, :, t]
            nv_t = int(vt.sum().item())
            res[f"valid_targets_{t+1}"] = nv_t
            if nv_t == 0:
                res[f"MAE_{t+1}"] = float("nan")
                res[f"RMSE_{t+1}"] = float("nan")
                res[f"MAPE_{t+1}"] = float("nan")
                res[f"WAPE_{t+1}"] = float("nan")
            else:
                pt_v = pred[:, :, t][vt].float()
                tt_v = true[:, :, t][vt].float()
                m_t, r_t, mp_t, w_t = _compute_masked_vector_metrics(pt_v, tt_v, mape_eps)
                res[f"MAE_{t+1}"] = m_t
                res[f"RMSE_{t+1}"] = r_t
                res[f"MAPE_{t+1}"] = mp_t
                res[f"WAPE_{t+1}"] = w_t

    return res


def compute_zone_stratified_metrics(
    pred: Tensor,
    true: Tensor,
    Z: Tensor,
    zone_types: list[str],
    *,
    valid_mask: Optional[Tensor] = None,
) -> dict:
    """
    Tính MAE riêng cho từng zone type trên tập phần tử hợp lệ.
    pred, true: (S, N, T_out) — ĐÃ inverse-transform.
    Z: (N, K) — multi-hot zone label.
    """
    if pred.shape != true.shape:
        raise ValueError(f"pred shape {tuple(pred.shape)} != true shape {tuple(true.shape)}")
    if valid_mask is not None:
        if valid_mask.shape != true.shape:
            raise ValueError(f"valid_mask shape {tuple(valid_mask.shape)} != true shape {tuple(true.shape)}")
        valid = valid_mask.to(device=true.device, dtype=torch.bool)
    else:
        valid = torch.ones_like(true, dtype=torch.bool)

    results = {}
    Z_np = Z.cpu().numpy()

    def _masked_mae(p_sub: Tensor, t_sub: Tensor, v_sub: Tensor) -> float:
        if not bool(v_sub.any()):
            return float("nan")
        pv = p_sub[v_sub].float()
        tv = t_sub[v_sub].float()
        if not bool(torch.isfinite(pv).all()) or not bool(torch.isfinite(tv).all()):
            raise ValueError("Non-finite prediction or target in zone stratified metric")
        return (pv - tv).abs().mean().item()

    for k, zone in enumerate(zone_types):
        node_mask = Z_np[:, k] == 1
        if node_mask.sum() == 0:
            continue
        results[f"MAE_{zone}"] = _masked_mae(
            pred[:, node_mask, :], true[:, node_mask, :], valid[:, node_mask, :]
        )

    multi_mask = Z_np.sum(axis=1) > 1
    if multi_mask.sum() > 0:
        results["MAE_multi_zone"] = _masked_mae(
            pred[:, multi_mask, :], true[:, multi_mask, :], valid[:, multi_mask, :]
        )

    return results


# ══════════════════════════════════════════════════════════════════════════════
# 4. EVALUATE WITH INVERSE-TRANSFORM
# ══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def evaluate_with_inverse(
    model: nn.Module,
    loader: DataLoader,
    A: Tensor,
    Z: Tensor,
    y_normalizer: ZScoreNormalizer,
    device: str,
) -> tuple[Tensor, Tensor]:
    """
    Evaluate model, inverse-transform cả predictions và targets về đơn vị gốc.
    Buộc mọi script phải inverse-transform trước khi tính metrics.
    """
    model.eval()
    preds, trues = [], []
    for batch in loader:
        X_b = batch[0].to(device)
        Y_b = batch[1]
        T_b = batch[2].to(device)
        pred = model(X_b, Z, T_b, A)
        preds.append(pred.cpu())
        trues.append(Y_b)
    preds = torch.cat(preds)
    trues = torch.cat(trues)

    preds_real = y_normalizer.inverse_transform(preds)
    trues_real = y_normalizer.inverse_transform(trues)

    return preds_real, trues_real


# ══════════════════════════════════════════════════════════════════════════════
# 5. UTILITY
# ══════════════════════════════════════════════════════════════════════════════
def get_git_commit_hash() -> str:
    """Lấy git commit hash hiện tại."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"
