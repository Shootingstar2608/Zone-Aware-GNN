"""
benchmark/checkers/base.py
==========================
Hợp đồng kết quả (CheckResult) + DataLoader dùng chung cho 5 tiêu chí chất lượng dữ liệu:
  1. Completeness  — Tính đầy đủ (tỷ lệ thiếu dữ liệu)
  2. Validity      — Tính hợp lệ (dữ liệu nằm trong miền giá trị hợp lý)
  3. Consistency   — Tính nhất quán (đối chiếu giữa các thành phần trong dataset)
  4. Freshness     — Độ tươi mới (mức độ bao phủ thời gian)
  5. Source Reliability — Độ tin cậy nguồn (đánh giá từng nguồn OSRM/TomTom/OSM)

Đo lường trên dữ liệu đã xử lý:
  - data/processed/graph_dataset.pt  (tensors A, Z, X, Y, time_labels, ...)
  - data/processed/meta.json         (metadata: N, K, F, T_in, T_out, S, ...)
  - data/raw/zone_labels.csv         (zone labels gốc để đối chiếu)

Cách dùng:
    from benchmark.data_quality import DataQualityAssessor
    assessor = DataQualityAssessor(project_root=".")
    report = assessor.run_all()
    print(report["overall_score"])
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import torch

# ═══════════════════════════════════════════════════
# Data classes cho kết quả
# ═══════════════════════════════════════════════════

STATUS_MEASURED = "measured"
STATUS_NOT_EVALUATED = "not_evaluated"
STATUS_ERROR = "error"
_STATUSES = (STATUS_MEASURED, STATUS_NOT_EVALUATED, STATUS_ERROR)


def sub_measured(score: float, **details) -> dict:
    """A sub-check that was really measured. ``score`` must be in [0, 1]."""
    return {"status": STATUS_MEASURED, "score": round(float(score), 4), **details}


def sub_not_evaluated(reason: str, **details) -> dict:
    """A sub-check that could not be measured. It never receives a score."""
    return {"status": STATUS_NOT_EVALUATED, "score": None, "reason": reason, **details}


def to_numpy(x) -> np.ndarray:
    """torch.Tensor / ndarray / list -> ndarray. Checkers only work on numpy."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def declared_provenance(*metas) -> str | None:
    """First ``data_source`` declared by any of the given metadata dicts, else None."""
    for m in metas:
        if m and m.get("data_source"):
            return str(m["data_source"])
    return None


def _jsonable(o: Any) -> Any:
    """Convert numpy/pandas values to plain JSON types (NaN -> null)."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else f
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    return o


@dataclass
class CheckResult:
    """
    Result of one quality criterion.

    status == "measured"       -> score is a float in [0, 1]
    status == "not_evaluated"  -> score is None, ``reason`` says why
    status == "error"          -> score is None, ``reason`` holds the exception

    A criterion that could not be measured must NOT be given a score.
    The first five fields keep the old positional order for existing callers.
    """
    name: str
    score: float | None = None          # ∈ [0, 1] only when status == "measured"
    details: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    info: list = field(default_factory=list)
    status: str = STATUS_MEASURED
    reason: str = ""
    n_evaluated: int | None = None      # sub-checks that were measured
    n_total: int | None = None          # sub-checks that exist

    def __post_init__(self):
        if self.status not in _STATUSES:
            raise ValueError(f"unknown status {self.status!r}")
        if self.status == STATUS_MEASURED:
            if self.score is None or math.isnan(float(self.score)) or not 0.0 <= float(self.score) <= 1.0:
                raise ValueError(f"measured result needs a score in [0, 1], got {self.score!r}")
        else:
            if self.score is not None:
                raise ValueError("score must be None unless status == 'measured'")
            if not self.reason:
                raise ValueError("a result that is not measured needs a reason")

    @classmethod
    def not_evaluated(cls, name: str, reason: str, **kw) -> "CheckResult":
        return cls(name=name, score=None, status=STATUS_NOT_EVALUATED, reason=reason, **kw)

    @classmethod
    def error(cls, name: str, reason: str, **kw) -> "CheckResult":
        return cls(name=name, score=None, status=STATUS_ERROR, reason=reason, **kw)

    @classmethod
    def from_subchecks(cls, name: str, subchecks: dict, **kw) -> "CheckResult":
        """Mean of the measured sub-checks only; not_evaluated ones are excluded and counted."""
        parts = {k: v for k, v in subchecks.items() if isinstance(v, dict) and "status" in v}
        measured = [v["score"] for v in parts.values() if v["status"] == STATUS_MEASURED]
        if not measured:
            why = "; ".join(f"{k}: {v.get('reason', '')}" for k, v in parts.items())
            return cls.not_evaluated(name, f"no sub-check could be measured ({why})",
                                     details=subchecks, n_evaluated=0, n_total=len(parts), **kw)
        return cls(name=name, score=sum(measured) / len(measured), details=subchecks,
                   n_evaluated=len(measured), n_total=len(parts), **kw)

    def to_dict(self) -> dict:
        return _jsonable({
            "name": self.name, "status": self.status, "score": self.score,
            "reason": self.reason, "n_evaluated": self.n_evaluated, "n_total": self.n_total,
            "details": self.details, "warnings": self.warnings, "info": self.info,
        })


# ═══════════════════════════════════════════════════
# Helper: Load dữ liệu đã xử lý
# ═══════════════════════════════════════════════════

class DataLoader:
    """
    Load dữ liệu đã xử lý từ data/processed/.

    Các file được load:
      - graph_dataset.pt : chứa tensors A, Z, X, Y, time_labels, nodes, ...
      - meta.json        : metadata mô tả dataset (N, K, F, T_in, T_out, S)
      - zone_labels.csv  : file zone labels gốc để đối chiếu với tensor Z
    """

    def __init__(self, project_root: str = ".", canonical_csv: str | None = None,
                 include_pt: bool = False):
        self.root = project_root
        self.processed_dir = os.path.join(project_root, "data", "processed")
        self.raw_dir = os.path.join(project_root, "data", "raw")

        # Paths
        self.dataset_path = os.path.join(self.processed_dir, "graph_dataset.pt")
        self.meta_path = os.path.join(self.processed_dir, "meta.json")
        self.osrm_path = os.path.join(self.raw_dir, "hcm_osrm_dataset.csv")
        self.tomtom_path = os.path.join(self.raw_dir, "tomtom_traffic.csv")
        self.zone_path = os.path.join(self.raw_dir, "zone_labels.csv")

        # Loaded data (lazy — chỉ đọc file khi lần đầu truy cập)
        self._dataset = None
        self._meta = None
        self._df_zones = None

        # Optional HCM-Real canonical CSV (real timestamps + observation_status)
        self.canonical_csv = canonical_csv
        self.include_pt = include_pt or canonical_csv is None
        self._canonical_df = None

    # ── Kiểm tra file tồn tại ──

    @property
    def has_dataset(self) -> bool:
        """graph_dataset.pt có tồn tại không?"""
        return self.include_pt and os.path.exists(self.dataset_path)

    @property
    def has_meta(self) -> bool:
        """meta.json có tồn tại không?"""
        return self.include_pt and os.path.exists(self.meta_path)

    @property
    def has_raw_osrm(self) -> bool:
        return os.path.exists(self.osrm_path)

    @property
    def has_raw_tomtom(self) -> bool:
        return os.path.exists(self.tomtom_path)

    @property
    def has_raw_zone(self) -> bool:
        return os.path.exists(self.zone_path)

    @property
    def has_zones(self) -> bool:
        """zone_labels.csv có tồn tại không?"""
        return os.path.exists(self.zone_path)

    # ── Lazy loaders (chỉ đọc file 1 lần, cache lại) ──

    @property
    def dataset(self) -> dict:
        """Load graph_dataset.pt → dict chứa các tensors."""
        if self._dataset is None and self.has_dataset:
            self._dataset = torch.load(self.dataset_path, weights_only=False)
        return self._dataset

    @property
    def meta(self) -> dict:
        """Load meta.json → dict metadata."""
        if self._meta is None and self.has_meta:
            with open(self.meta_path, encoding="utf-8") as f:
                self._meta = json.load(f)
        return self._meta

    @property
    def df_zones(self) -> pd.DataFrame | None:
        """Load zone_labels.csv → DataFrame."""
        if self._df_zones is None and self.has_zones:
            self._df_zones = pd.read_csv(self.zone_path)
        return self._df_zones

    @property
    def raw_meta(self) -> dict | None:
        """Provenance sidecar of the raw synthetic traffic file (data_source, simulator, seed)."""
        path = os.path.join(self.raw_dir, "hcm_sim_traffic.meta.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return None

    @property
    def has_canonical(self) -> bool:
        return bool(self.canonical_csv) and os.path.exists(self.canonical_csv)

    @property
    def canonical_df(self) -> pd.DataFrame | None:
        """Canonical CSV as a DataFrame, or None when no canonical CSV was given."""
        if self._canonical_df is None and self.has_canonical:
            self._canonical_df = pd.read_csv(self.canonical_csv)
        return self._canonical_df

    def summary(self) -> dict:
        """Trả về tóm tắt các file dữ liệu đã xử lý có sẵn."""
        available = {
            "graph_dataset.pt": self.has_dataset,
            "meta.json": self.has_meta,
            "hcm_osrm_dataset.csv (raw)": self.has_raw_osrm,
            "tomtom_traffic.csv (raw)": self.has_raw_tomtom,
            "zone_labels.csv (raw)": self.has_raw_zone,
        }
        if self.canonical_csv:
            available[f"canonical CSV ({os.path.basename(self.canonical_csv)})"] = self.has_canonical
        return {"available": available}
