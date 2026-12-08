"""
benchmark/checkers/freshness.py
===============================
Freshness = how well the data covers the time axis, measured from REAL
timestamps. Anything that cannot be measured is reported as ``not_evaluated``
with a reason; it never receives a score.

Sub-checks (each one is either measured or not_evaluated):
  coverage           observed rows / (rows - road_closed rows)        [canonical CSV]
  continuity         share of sliding windows (T_in + T_out) whose every
                     snapshot is fully observed                       [canonical CSV]
  cadence            share of timestamps aligned to the declared interval
  age                data age vs a configured limit (needs as_of + max_age_hours)
  hour_dow_coverage  variety of hour-of-day / day-of-week             [processed .pt]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import CheckResult, sub_measured, sub_not_evaluated, to_numpy

_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
_TIME_AXIS_CHECKS = ("coverage", "continuity", "cadence", "age")


def _run_lengths(flags) -> list[int]:
    """Lengths of consecutive True runs, e.g. [T, T, F, T] -> [2, 1]."""
    runs, cur = [], 0
    for f in flags:
        if f:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


class FreshnessChecker:
    """
    interval_min   declared sampling interval in minutes (never guessed from the data)
    window_len     T_in + T_out, in snapshots (e.g. 12 + 24 = 36)
    as_of          evaluation time (UTC); fixed by the caller so reports are reproducible
    max_age_hours  newest observation may be at most this old at ``as_of``
    """

    def __init__(self, interval_min: int | None = None, window_len: int | None = None,
                 as_of=None, max_age_hours: float | None = None):
        self.interval_min = interval_min
        self.window_len = window_len
        self.max_age_hours = max_age_hours
        if as_of is not None:
            as_of = pd.Timestamp(as_of)
            as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
        self.as_of = as_of

    # ── entry point ─────────────────────────────────────────────

    def check(self, loader) -> CheckResult:
        df = getattr(loader, "canonical_df", None)
        has_pt = bool(getattr(loader, "has_dataset", False))
        if df is None and not has_pt:
            return CheckResult.not_evaluated(
                "Freshness", "no canonical CSV and no graph_dataset.pt to measure")

        subs, warnings, info = {}, [], []
        if df is not None:
            subs.update(self._canonical_checks(df, warnings))
        else:
            why = ("processed tensors carry no timestamps; "
                   "pass a canonical CSV to measure the time axis")
            subs.update({k: sub_not_evaluated(why) for k in _TIME_AXIS_CHECKS})
            meta = getattr(loader, "meta", None) or {}
            if meta.get("interval_min") and meta.get("S"):
                t_total = meta["S"] + meta.get("T_in", 0) + meta.get("T_out", 0) - 1
                info.append(f"Declared (NOT measured) span: {t_total} steps x "
                            f"{meta['interval_min']} min = {t_total * meta['interval_min'] / 60:.1f} h")
        if has_pt:
            subs["hour_dow_coverage"] = self._hour_dow(loader.dataset)
        return CheckResult.from_subchecks("Freshness", subs, warnings=warnings, info=info)

    # ── canonical CSV ───────────────────────────────────────────

    def _canonical_checks(self, df: pd.DataFrame, warnings: list) -> dict:
        need = {"timestamp_utc", "node_id", "observation_status"}
        lacking = sorted(need - set(df.columns))
        if lacking:
            why = f"canonical CSV lacks columns: {', '.join(lacking)}"
            return {k: sub_not_evaluated(why) for k in _TIME_AXIS_CHECKS}

        ts = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
        n_bad = int(ts.isna().sum())
        if n_bad:
            warnings.append(f"{n_bad} rows have an unparseable timestamp_utc and were ignored")
        df = df.assign(_ts=ts)[ts.notna()]
        if df.empty:
            return {k: sub_not_evaluated("no row has a valid timestamp_utc") for k in _TIME_AXIS_CHECKS}

        return {
            "coverage": self._coverage(df),
            "continuity": self._continuity(df),
            "cadence": self._cadence(df, warnings),
            "age": self._age(df),
        }

    def _coverage(self, df: pd.DataFrame) -> dict:
        st = df["observation_status"]
        n_total = len(df)
        counts = {
            "n_rows": n_total,
            "n_observed": int((st == "observed").sum()),
            "n_road_closed": int((st == "road_closed").sum()),
            "n_missing": int((st == "missing").sum()),
            "n_invalid_payload": int((st == "invalid_payload").sum()),
        }
        denom = n_total - counts["n_road_closed"]       # road_closed has no traffic metrics by design
        if denom <= 0:
            return sub_not_evaluated("every row is road_closed", **counts)
        per_node = {}
        for node, g in df.groupby("node_id"):
            d = len(g) - int((g["observation_status"] == "road_closed").sum())
            per_node[str(node)] = (round(int((g["observation_status"] == "observed").sum()) / d, 4)
                                   if d > 0 else None)
        return sub_measured(counts["n_observed"] / denom,
                            denominator="rows excluding road_closed", per_node=per_node, **counts)

    def _continuity(self, df: pd.DataFrame) -> dict:
        interval = self.interval_min
        if interval is None:
            return sub_not_evaluated("interval_min not declared; cannot build the expected time grid")
        observed = df[df["observation_status"] == "observed"]
        # nodes that never produce traffic metrics (always road_closed) cannot be required
        required = sorted(observed["node_id"].unique())
        if not required:
            return sub_not_evaluated("no observed row at all")
        per_ts = (observed[observed["node_id"].isin(required)]
                  .groupby("_ts")["node_id"].nunique())
        complete_ts = per_ts[per_ts == len(required)].index
        grid = pd.date_range(df["_ts"].min(), df["_ts"].max(), freq=f"{interval}min")
        flags = np.asarray(grid.isin(complete_ts), dtype=bool)
        runs = _run_lengths(flags)
        extra = {
            "interval_min": interval, "required_nodes": required,
            "n_snapshots": len(flags), "n_complete_snapshots": int(flags.sum()),
            "n_runs": len(runs), "longest_run": max(runs, default=0),
        }
        w = self.window_len
        if w is None:
            return sub_not_evaluated("window_len (T_in + T_out) not provided", **extra)
        n_windows = len(flags) - w + 1
        if n_windows <= 0:
            return sub_not_evaluated(f"timeline has fewer than window_len={w} snapshots", **extra)
        c = np.concatenate(([0], np.cumsum(flags)))
        good = int(((c[w:] - c[:-w]) == w).sum())
        return sub_measured(good / n_windows, window_len=w, n_windows=n_windows,
                            n_complete_windows=good, **extra)

    def _cadence(self, df: pd.DataFrame, warnings: list) -> dict:
        uniq = df["_ts"].drop_duplicates().sort_values()
        steps = uniq.diff().dropna().dt.total_seconds() / 60
        n_dup = int(df.duplicated(["_ts", "node_id"]).sum())
        if n_dup:
            warnings.append(f"{n_dup} duplicate (timestamp_utc, node_id) keys")
        extra = {"n_unique_timestamps": len(uniq),
                 "modal_step_min": float(steps.mode().iloc[0]) if len(steps) else None,
                 "n_duplicate_keys": n_dup}
        interval = self.interval_min
        if interval is None:
            return sub_not_evaluated(
                "interval_min not declared (inferring it from the same data would be circular)", **extra)
        secs = ((uniq - _EPOCH) // pd.Timedelta(seconds=1)).to_numpy()
        aligned = (secs % (interval * 60)) == 0
        return sub_measured(float(aligned.mean()), interval_min=interval,
                            n_misaligned=int((~aligned).sum()), **extra)

    def _age(self, df: pd.DataFrame) -> dict:
        if self.as_of is None or self.max_age_hours is None:
            return sub_not_evaluated("as_of and max_age_hours not configured")
        obs = df[df["observation_status"] == "observed"]
        if obs.empty:
            return sub_not_evaluated("no observed row at all")
        newest = obs["_ts"].max()
        age_h = (self.as_of - newest).total_seconds() / 3600
        if age_h < 0:
            return sub_not_evaluated(f"as_of is earlier than the newest observation ({newest.isoformat()})")
        return sub_measured(1.0 if age_h <= self.max_age_hours else 0.0, age_hours=round(age_h, 2),
                            max_age_hours=self.max_age_hours, newest_observation=newest.isoformat())

    # ── processed .pt ───────────────────────────────────────────

    def _hour_dow(self, ds: dict) -> dict:
        if "hour" not in ds or "dow" not in ds:
            return sub_not_evaluated("graph_dataset.pt has no 'hour'/'dow' tensors")
        hours = set(int(h) for h in np.unique(to_numpy(ds["hour"])))
        dows = set(int(d) for d in np.unique(to_numpy(ds["dow"])))
        return sub_measured((len(hours) / 24 + len(dows) / 7) / 2,
                            hour_coverage=len(hours) / 24, dow_coverage=len(dows) / 7,
                            missing_hours=sorted(set(range(24)) - hours))
