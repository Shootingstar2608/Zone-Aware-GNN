"""
benchmark/checkers/source_reliability.py
========================================
Reliability of the SOURCE, measured only from source-level evidence: the
source's own confidence, retrieval failures and persistent closure flags in
the canonical CSV.

It deliberately does NOT use graph symmetry, low variance or label entropy:
those are properties of the processed data, not evidence that a source is right.
Synthetic data is reported as synthetic: there is no external source to assess.
Processed tensors do not keep source-level evidence, so a .pt alone is not_evaluated.

Sub-checks (canonical CSV):
  confidence          share of observed rows with confidence >= min_confidence
  retrieval_errors    1 - failed attempts / attempts
  persistent_closure  share of nodes that are NOT road_closed for >= persistent_closure_share
                      of their retrieved rows
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import CheckResult, declared_provenance, sub_measured, sub_not_evaluated

FAILURE_REASONS = ("api_timeout", "api_http_error", "network_error", "invalid_payload")


class SourceReliabilityChecker:
    def __init__(self, min_confidence: float = 0.5, persistent_closure_share: float = 0.95):
        self.min_confidence = min_confidence                    # = build threshold of the canonical pipeline
        self.persistent_closure_share = persistent_closure_share

    def check(self, loader) -> CheckResult:
        df = getattr(loader, "canonical_df", None)
        if df is None:
            prov = declared_provenance(getattr(loader, "meta", None), getattr(loader, "raw_meta", None))
            if prov == "synthetic":
                reason = ("dataset is synthetic (data_source=synthetic): produced by a generator, "
                          "there is no external source to assess")
            else:
                reason = ("no source-level evidence (confidence, status, errors): processed tensors do "
                          "not keep it; pass the canonical CSV")
            return CheckResult.not_evaluated("Source Reliability", reason, details={"provenance": prov})
        warnings = []
        subs = {"confidence": self._confidence(df), "retrieval_errors": self._errors(df),
                "persistent_closure": self._closure(df, warnings)}
        return CheckResult.from_subchecks("Source Reliability", subs, warnings=warnings)

    def _confidence(self, df) -> dict:
        if not {"observation_status", "confidence"} <= set(df.columns):
            return sub_not_evaluated("canonical CSV lacks observation_status / confidence")
        conf = pd.to_numeric(df.loc[df["observation_status"] == "observed", "confidence"],
                             errors="coerce").dropna()
        if conf.empty:
            return sub_not_evaluated("no observed row with a confidence value")
        return sub_measured(float((conf >= self.min_confidence).mean()), min_confidence=self.min_confidence,
                            n_rows=int(len(conf)), mean=round(float(conf.mean()), 4),
                            min=round(float(conf.min()), 4), p05=round(float(conf.quantile(0.05)), 4))

    def _errors(self, df) -> dict:
        if not {"observation_status", "missing_reason"} <= set(df.columns):
            return sub_not_evaluated("canonical CSV lacks observation_status / missing_reason")
        reason = df["missing_reason"].fillna("")
        failed = int(reason.isin(FAILURE_REASONS).sum())
        answered = int(df["observation_status"].isin(["observed", "road_closed"]).sum())
        attempts = answered + failed     # 'not_collected' rows were never attempted
        if attempts == 0:
            return sub_not_evaluated("no attempted retrieval in the data")
        by_reason = {r: int((reason == r).sum()) for r in FAILURE_REASONS}
        return sub_measured(1 - failed / attempts, n_attempts=attempts, n_failed=failed,
                            failures_by_reason=by_reason,
                            n_not_collected=int((reason == "not_collected").sum()))

    def _closure(self, df, warnings) -> dict:
        if not {"node_id", "observation_status"} <= set(df.columns):
            return sub_not_evaluated("canonical CSV lacks node_id / observation_status")
        retrieved = df[df["observation_status"].isin(["observed", "road_closed"])]
        if retrieved.empty:
            return sub_not_evaluated("no retrieved row")
        share = (retrieved["observation_status"] == "road_closed").groupby(retrieved["node_id"]).mean()
        persistent = sorted(share[share >= self.persistent_closure_share].index.astype(str))
        if persistent:
            warnings.append(f"Nodes persistently road_closed (no traffic metrics): {persistent}")
        return sub_measured(1 - len(persistent) / len(share), n_nodes=int(len(share)),
                            persistent_closure_nodes=persistent,
                            persistent_closure_share=self.persistent_closure_share)
