"""
benchmark/checkers/validity.py
==============================
Are the values inside a plausible domain? Validity of an array = share of its
elements that are finite AND inside the configured range (NaN/Inf count as
invalid; there are no ad-hoc penalty multipliers). Anything that cannot be
evaluated is not_evaluated instead of being counted as valid.

Ranges live in the class constants below; change them there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import CheckResult, sub_measured, sub_not_evaluated, to_numpy


class ValidityChecker:
    FEATURE_RANGES = {
        "congestion_ratio": (0.0, 5.0),
        "traffic_delay_s": (0.0, 7200.0),
        "travel_time_s": (0.0, 10800.0),
        "ff_ratio": (0.5, 10.0),
    }
    # ASSUMPTION carried over from the old code: Y is congestion_ratio-like.
    TARGET_RANGE = (0.0, 5.0)
    # Physically defined canonical fields (congestion_ratio is left out on purpose:
    # its definition differs between DATA_CARD and the generator).
    CANONICAL_RANGES = {
        "current_speed_kmh": (0.0, 150.0), "free_flow_speed_kmh": (0.0, 150.0),
        "current_travel_time_s": (0.0, 10800.0), "free_flow_travel_time_s": (0.0, 10800.0),
        "confidence": (0.0, 1.0),
    }

    def check(self, loader) -> CheckResult:
        subs = {}
        if loader.has_dataset:
            ds = loader.dataset
            subs["X_features"] = self._x_features(ds)
            subs["adjacency"] = self._adjacency(ds["A"]) if "A" in ds else sub_not_evaluated("A not in dataset")
            subs["zone_tensor"] = self._zone(ds["Z"]) if "Z" in ds else sub_not_evaluated("Z not in dataset")
            subs["Y_target"] = self._target(ds["Y"]) if "Y" in ds else sub_not_evaluated("Y not in dataset")
        df = getattr(loader, "canonical_df", None)
        if df is not None:
            subs["canonical_ranges"] = self._canonical(df)
        if not subs:
            return CheckResult.not_evaluated("Validity", "no graph_dataset.pt and no canonical CSV to measure")
        return CheckResult.from_subchecks("Validity", subs)

    @staticmethod
    def _in_range(values: np.ndarray, lo: float, hi: float):
        finite = np.isfinite(values)
        below = int((finite & (values < lo)).sum())
        above = int((finite & (values > hi)).sum())
        return int(finite.sum()) - below - above, int(values.size - finite.sum()), below, above

    def _x_features(self, ds) -> dict:
        if "X" not in ds:
            return sub_not_evaluated("X not in dataset")
        X = to_numpy(ds["X"]).astype(float)
        names = list(ds["feature_names"]) if "feature_names" in ds else list(self.FEATURE_RANGES)
        F = len(names)
        if X.ndim != 3 or F == 0 or X.shape[2] % F:
            return sub_not_evaluated(f"X of shape {X.shape} cannot be split into {F} features")
        S, N, TF = X.shape
        Xr = X.reshape(S, N, TF // F, F)
        per, valid, total, unchecked = {}, 0, 0, []
        for i, name in enumerate(names):
            if name not in self.FEATURE_RANGES:
                unchecked.append(name)
                continue
            lo, hi = self.FEATURE_RANGES[name]
            f = Xr[..., i]
            ok, nonfinite, below, above = self._in_range(f, lo, hi)
            per[name] = {"range": [lo, hi], "n_elements": int(f.size), "n_nonfinite": nonfinite,
                         "below_min": below, "above_max": above,
                         "valid_rate": ok / f.size if f.size else None}
            valid += ok
            total += int(f.size)
        if total == 0:
            return sub_not_evaluated("no feature has a configured range", unchecked_features=unchecked)
        return sub_measured(valid / total, features=per, unchecked_features=unchecked)

    def _adjacency(self, A) -> dict:
        A = to_numpy(A).astype(float)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            return sub_not_evaluated(f"A is not a square matrix: shape {list(A.shape)}", shape=list(A.shape))
        in_range = np.isfinite(A) & (A >= -1e-6) & (A <= 1 + 1e-6)
        diag = np.diag(A)
        no_loop = np.isfinite(diag) & (np.abs(diag) <= 1e-6)
        return sub_measured(float(np.mean([1.0, in_range.mean(), no_loop.mean()])), is_square=True,
                            in_01_rate=float(in_range.mean()), self_loop_free_rate=float(no_loop.mean()))

    def _zone(self, Z) -> dict:
        Z = to_numpy(Z).astype(float)
        binary = np.isfinite(Z) & ((Z == 0) | (Z == 1))
        return sub_measured(float(binary.mean()), n_elements=int(Z.size),
                            n_not_binary=int((~binary).sum()))

    def _target(self, Y) -> dict:
        Y = to_numpy(Y).astype(float)
        if Y.size == 0:
            return sub_not_evaluated("Y is empty")
        lo, hi = self.TARGET_RANGE
        ok, nonfinite, below, above = self._in_range(Y, lo, hi)
        return sub_measured(ok / Y.size, range=[lo, hi], n_nonfinite=nonfinite,
                            n_below_min=below, n_above_max=above,
                            note="assumes Y is congestion_ratio-like")

    def _canonical(self, df) -> dict:
        if "observation_status" not in df.columns:
            return sub_not_evaluated("canonical CSV lacks observation_status")
        obs = df[df["observation_status"] == "observed"]
        cols = [c for c in self.CANONICAL_RANGES if c in obs.columns]
        if obs.empty or not cols:
            return sub_not_evaluated("no observed row or no metric column to check")
        per, valid, total = {}, 0, 0
        for c in cols:
            vals = pd.to_numeric(obs[c], errors="coerce").to_numpy(dtype=float)
            lo, hi = self.CANONICAL_RANGES[c]
            ok, nonfinite, below, above = self._in_range(vals, lo, hi)
            per[c] = {"range": [lo, hi], "n_nonfinite": nonfinite, "below_min": below, "above_max": above}
            valid += ok
            total += vals.size
        return sub_measured(valid / total, n_observed_rows=len(obs), fields=per)
