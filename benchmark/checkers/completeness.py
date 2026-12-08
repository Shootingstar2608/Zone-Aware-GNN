"""
benchmark/checkers/completeness.py
==================================
Completeness of the processed tensors (graph_dataset.pt) and of the canonical
CSV. Every sub-check is either measured or not_evaluated (with a reason).

Missing observations over TIME are reported by FreshnessChecker (coverage);
this checker is about missing/non-finite VALUES and missing structure.

Sub-checks:
  required_keys     share of the required keys present in the dataset
  finite_values     mean over X, Y, A, Z of the share of finite elements
  shape_vs_meta     N / K / S in the tensors agree with meta.json
  zone_coverage     share of nodes with a finite zone row and >= 1 zone
  canonical_fields  non-null share of the metric fields of observed rows
"""

from __future__ import annotations

import numpy as np

from .base import CheckResult, sub_measured, sub_not_evaluated, to_numpy


class CompletenessChecker:
    REQUIRED_KEYS = ("A", "Z", "X", "Y", "time_labels", "nodes", "feature_names", "zone_types")
    CANONICAL_FIELDS = ("current_speed_kmh", "free_flow_speed_kmh", "current_travel_time_s",
                        "free_flow_travel_time_s", "congestion_ratio", "confidence")

    def check(self, loader) -> CheckResult:
        subs, warnings, info = {}, [], []
        if loader.has_dataset:
            self._processed(loader.dataset, loader.meta, subs, warnings, info)
        df = getattr(loader, "canonical_df", None)
        if df is not None:
            subs["canonical_fields"] = self._canonical_fields(df, warnings)
        if not subs:
            return CheckResult.not_evaluated(
                "Completeness", "no graph_dataset.pt and no canonical CSV to measure")
        return CheckResult.from_subchecks("Completeness", subs, warnings=warnings, info=info)

    def _processed(self, ds, meta, subs, warnings, info):
        missing = [k for k in self.REQUIRED_KEYS if k not in ds]
        subs["required_keys"] = sub_measured(1 - len(missing) / len(self.REQUIRED_KEYS),
                                             missing_keys=missing)
        if missing:
            warnings.append(f"Missing keys in dataset: {missing}")

        arrays = {k: to_numpy(ds[k]).astype(float) for k in ("X", "Y", "A", "Z") if k in ds}
        if not arrays:
            subs["finite_values"] = sub_not_evaluated("none of X, Y, A, Z is in the dataset")
        else:
            rates, shares = {}, []
            for k, a in arrays.items():
                rates[k] = {"nan": float(np.isnan(a).mean()), "inf": float(np.isinf(a).mean())}
                shares.append(1.0 - float((~np.isfinite(a)).mean()))
            zero_rates = {k: float((arrays[k] == 0).mean()) for k in ("X", "Y") if k in arrays}
            if zero_rates.get("X", 0) > 0.5:
                warnings.append(f"X has {zero_rates['X']:.1%} zeros: zeros may stand for missing data")
            subs["finite_values"] = sub_measured(float(np.mean(shares)), rates=rates, zero_rates=zero_rates)

        if not meta:
            subs["shape_vs_meta"] = sub_not_evaluated("meta.json not found")
        else:
            pairs = {}
            if "A" in arrays and "N" in meta:
                pairs["N"] = (int(arrays["A"].shape[0]), meta["N"])
            if "Z" in arrays and "K" in meta:
                pairs["K"] = (int(arrays["Z"].shape[1]), meta["K"])
            if "X" in arrays and "S" in meta:
                pairs["S"] = (int(arrays["X"].shape[0]), meta["S"])
            if not pairs:
                subs["shape_vs_meta"] = sub_not_evaluated("nothing to compare: need A/N, Z/K or X/S")
            else:
                bad = {k: {"dataset": a, "meta": b} for k, (a, b) in pairs.items() if a != b}
                subs["shape_vs_meta"] = sub_measured(1 - len(bad) / len(pairs), compared=sorted(pairs),
                                                     mismatches=bad)

        if "Z" in arrays and arrays["Z"].ndim == 2:
            Z = arrays["Z"]
            has_zone = np.isfinite(Z).all(axis=1) & (np.nan_to_num(Z).sum(axis=1) > 0)
            subs["zone_coverage"] = sub_measured(float(has_zone.mean()), n_nodes=int(Z.shape[0]),
                                                 n_zone_types=int(Z.shape[1]),
                                                 nodes_no_zone=int((~has_zone).sum()))
        else:
            subs["zone_coverage"] = sub_not_evaluated("Z (N x K) not in the dataset")

        if "X" in arrays and "A" in arrays:
            info.append(f"Dataset: {arrays['X'].shape[0]} samples, {arrays['A'].shape[0]} nodes")

    def _canonical_fields(self, df, warnings) -> dict:
        if "observation_status" not in df.columns:
            return sub_not_evaluated("canonical CSV lacks observation_status")
        cols = [c for c in self.CANONICAL_FIELDS if c in df.columns]
        absent = [c for c in self.CANONICAL_FIELDS if c not in df.columns]
        if absent:
            warnings.append(f"canonical CSV lacks metric columns: {absent}")
        if not cols:
            return sub_not_evaluated("canonical CSV has none of the metric columns", absent_fields=absent)
        obs = df[df["observation_status"] == "observed"]
        if obs.empty:
            return sub_not_evaluated("no observed row to check")
        cells = obs[cols]
        return sub_measured(int(cells.notna().sum().sum()) / cells.size, n_observed_rows=len(obs),
                            null_counts={c: int(obs[c].isna().sum()) for c in cols},
                            absent_fields=absent)
