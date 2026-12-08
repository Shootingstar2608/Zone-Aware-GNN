"""
benchmark/checkers/consistency.py
=================================
Internal / cross-file consistency. Each sub-check is measured or not_evaluated.

  adjacency_row_norm  non-empty rows of A sum to 1 (build_graph row-normalises A)   [structural]
  zone_node_match     zone rows in tensor Z equal the rows of zone_labels.csv       [cross-file]
  cross_source        OSRM distance vs the length of the same OD pair in the second raw file

Removed on purpose (they measured nothing usable):
  * triangle inequality on row-normalised weights (not a metric; O(N^3) Python loop)
  * "asymmetry" (traffic graphs are directed; asymmetry alone is not an inconsistency)
  * congestion_ratio vs ff_ratio correlation (the two features are practically the same
    column, so a high correlation proves nothing)

Structural checks say nothing about whether a SOURCE is accurate; see SourceReliabilityChecker.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import CheckResult, declared_provenance, sub_measured, sub_not_evaluated, to_numpy

ZONE_COLS = ("commercial", "residential", "industrial", "school", "university",
             "hospital", "transport", "park")
KEY_ALIASES = (("origin", "destination"), ("src_name", "dst_name"), ("source", "target"))


class ConsistencyChecker:
    ROW_SUM_TOL = 1e-3          # |row sum - 1| allowed for a row-normalised A
    DISTANCE_REL_TOL = 0.25     # OD pair "agrees" when |d1 - d2| / max(d1, d2) <= this

    def check(self, loader) -> CheckResult:
        subs, warnings, info = {}, [], []
        if loader.has_dataset:
            ds = loader.dataset
            subs["adjacency_row_norm"] = (self._adjacency(ds["A"]) if "A" in ds
                                          else sub_not_evaluated("A not in dataset"))
            if getattr(loader, "has_zones", False):
                subs["zone_node_match"] = self._zone_node(ds, loader.df_zones)
            else:
                subs["zone_node_match"] = sub_not_evaluated("zone_labels.csv not found")
        subs["cross_source"] = self._cross_source(loader, warnings)
        if not loader.has_dataset and subs["cross_source"]["status"] != "measured":
            return CheckResult.not_evaluated(
                "Consistency", "no graph_dataset.pt and cross-source check not possible: "
                + subs["cross_source"].get("reason", ""), details=subs)
        return CheckResult.from_subchecks("Consistency", subs, warnings=warnings, info=info)

    def _adjacency(self, A) -> dict:
        A = to_numpy(A).astype(float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            return sub_not_evaluated(f"A is not square: shape {A.shape}")
        if not np.isfinite(A).all():
            return sub_not_evaluated("A has NaN/Inf (reported by Validity)")
        sums = A.sum(axis=1)
        nonempty = sums > 1e-8
        if not nonempty.any():
            return sub_not_evaluated("A has no non-zero row")
        ok = np.abs(sums[nonempty] - 1.0) <= self.ROW_SUM_TOL
        return sub_measured(float(ok.mean()), n_rows_checked=int(nonempty.sum()),
                            n_empty_rows=int((~nonempty).sum()),
                            row_sum_min=round(float(sums[nonempty].min()), 6),
                            row_sum_max=round(float(sums[nonempty].max()), 6),
                            mean_asymmetry=round(float(np.abs(A - A.T).mean()), 6))

    def _zone_node(self, ds, df_zones) -> dict:
        if "Z" not in ds or "nodes" not in ds:
            return sub_not_evaluated("dataset has no Z / nodes")
        Z = to_numpy(ds["Z"]).astype(float)
        nodes = list(ds["nodes"])
        cols = [c for c in ZONE_COLS if c in df_zones.columns]
        if not nodes or not cols:
            return sub_not_evaluated("no node, or zone_labels.csv has none of the zone columns")
        if len(cols) != Z.shape[1]:
            return sub_not_evaluated(f"zone_labels.csv has {len(cols)} zone columns, Z has {Z.shape[1]}")
        idx = df_zones.set_index("node") if "node" in df_zones.columns else df_zones
        idx = idx[~idx.index.duplicated()]
        matched, absent, differ = 0, [], []
        for i, name in enumerate(nodes):
            if name not in idx.index:
                absent.append(name)
            elif np.allclose(idx.loc[name, cols].to_numpy(dtype=float), Z[i], atol=1e-6):
                matched += 1
            else:
                differ.append(name)
        # a node missing from the CSV is a mismatch, not a node to skip
        return sub_measured(matched / len(nodes), n_nodes=len(nodes), n_matched=matched,
                            absent_in_csv=absent, differing=differ)

    @staticmethod
    def _keys(df):
        return next((p for p in KEY_ALIASES if p[0] in df.columns and p[1] in df.columns), None)

    def _cross_source(self, loader, warnings) -> dict:
        if not (loader.has_raw_osrm and loader.has_raw_tomtom):
            return sub_not_evaluated("raw files not found (hcm_osrm_dataset.csv and/or tomtom_traffic.csv)")
        try:
            osrm = pd.read_csv(loader.osrm_path)
            other = pd.read_csv(loader.tomtom_path)
        except Exception as e:      # unreadable file = cannot evaluate, not a score
            return sub_not_evaluated(f"cannot read raw files: {type(e).__name__}: {e}")
        k1, k2 = self._keys(osrm), self._keys(other)
        if k1 is None or k2 is None or "distance_m" not in osrm.columns or "length_m" not in other.columns:
            return sub_not_evaluated("raw files share no usable OD key / distance column",
                                     osrm_columns=list(osrm.columns), other_columns=list(other.columns))
        a = osrm.groupby(list(k1))["distance_m"].median().reset_index()
        b = other.groupby(list(k2))["length_m"].median().reset_index()
        a.columns, b.columns = ["src", "dst", "osrm_m"], ["src", "dst", "other_m"]
        j = a.merge(b, on=["src", "dst"])
        counts = {"n_osrm_pairs": len(a), "n_other_pairs": len(b), "n_joined_pairs": len(j)}
        if j.empty:
            return sub_not_evaluated("no OD pair appears in both raw files", **counts)
        denom = np.maximum(j["osrm_m"], j["other_m"])
        # two zero distances agree exactly; 0/0 must not become NaN ("disagreement")
        rel = ((j["osrm_m"] - j["other_m"]).abs() / denom.where(denom > 0, 1.0)).where(denom > 0, 0.0)
        agree = float((rel <= self.DISTANCE_REL_TOL).mean())
        extra = {**counts, "distance_rel_tol": self.DISTANCE_REL_TOL,
                 "median_rel_diff": round(float(rel.median()), 4)}
        prov = declared_provenance(getattr(loader, "raw_meta", None))
        if prov == "synthetic":
            return sub_not_evaluated(
                "second raw file is synthetic (data_source=synthetic): comparing it with OSRM is "
                "not an independent source check", synthetic_length_agreement=round(agree, 4), **extra)
        if prov is None:
            warnings.append("provenance of the second raw file is unknown (no sidecar metadata)")
        return sub_measured(agree, provenance=prov, **extra)
