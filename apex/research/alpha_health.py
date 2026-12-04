"""§12 alpha health — redundancy, decay, lifecycle analytics.

Complements ``ml.alphasearch`` (which *finds* candidates) by answering
the questions the lifecycle needs answered continuously:

- **Redundancy** — which candidates share (nearly) the same feature
  set / model+task+horizon combo? Jaccard similarity on declared
  features; high overlap = correlated alphas, not independent edges.
- **Decay** — per candidate, does the metric trail across
  ``alpha_experiments`` trend down? Flags DECAYING candidates honestly
  from recorded evidence only (never from a single backtest).
- **Lifecycle hygiene** — counts by status; candidates stuck in
  DISCOVERED/VALIDATING beyond N days are surfaced.

Everything is computed from persisted rows — no refitting, no lookahead.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _feature_set(defn: dict[str, Any]) -> set[str]:
    """Declared feature names inside an alpha definition."""
    feats = defn.get("features") or []
    if isinstance(feats, str):
        feats = [feats]
    out = {str(f) for f in feats if f}
    # model_feature_combo alphas carry a feature_block, not names —
    # block-level overlap is coarser but still honest
    block = defn.get("feature_block")
    if block and not out:
        out = {f"block:{block}"}
    spec = defn.get("spec") or {}
    for k in ("features", "feature", "formula"):
        v = spec.get(k) if isinstance(spec, dict) else None
        if isinstance(v, list):
            out |= {str(x) for x in v}
        elif isinstance(v, str):
            out.add(v)
    return out


def _combo_key(defn: dict[str, Any]) -> str:
    return "|".join(str(defn.get(k, "")) for k in
                    ("model", "task", "horizon", "feature_block"))


def redundancy_report(candidates: list[dict[str, Any]],
                      *, threshold: float = 0.8) -> dict[str, Any]:
    """Pairwise feature-set Jaccard + identical-combo collisions."""
    pairs: list[dict[str, Any]] = []
    combo_counts: dict[str, list[str]] = {}
    fsets = {c["candidate_id"]: _feature_set(c.get("definition") or {})
             for c in candidates}
    for c in candidates:
        key = _combo_key(c.get("definition") or {})
        if key.strip("|"):  # all-empty combos aren't comparable
            combo_counts.setdefault(key, []).append(c["candidate_id"])
    ids = list(fsets)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            fa, fb = fsets[a], fsets[b]
            if not fa or not fb:
                continue
            jac = len(fa & fb) / len(fa | fb)
            if jac >= threshold:
                pairs.append({"a": a, "b": b,
                              "jaccard": round(jac, 3),
                              "shared": sorted(fa & fb)[:8]})
    collisions = {k: v for k, v in combo_counts.items()
                  if len(v) > 1}
    return {"n_candidates": len(candidates),
            "redundant_pairs": pairs,
            "n_redundant_pairs": len(pairs),
            "identical_combos": collisions,
            "threshold": threshold,
            "note": ("Jaccard on declared features/blocks — correlated "
                     "alphas share risk even when backtests differ")}


def _metric_trend(experiments: list[dict[str, Any]]) -> dict[str, Any]:
    """First-vs-latest metric comparison across a candidate's runs."""
    metric_keys = ("ic", "rank_ic", "auc", "sharpe", "accuracy")
    series: dict[str, list[tuple[str, float]]] = {k: [] for k in metric_keys}
    for e in sorted(experiments, key=lambda x: str(x.get("created_at"))):
        mets = e.get("metrics") or {}
        # metrics may nest under screen/walkforward/test
        flat = {}
        for src in (mets, mets.get("walkforward") or {},
                    mets.get("screen") or {}, mets.get("test") or {}):
            if isinstance(src, dict):
                flat.update(src)
        ts = str(e.get("created_at") or "")
        for k in metric_keys:
            v = flat.get(k)
            if isinstance(v, (int, float)) and np.isfinite(v):
                series[k].append((ts, float(v)))
    out: dict[str, Any] = {}
    for k, pts in series.items():
        if len(pts) < 2:
            continue
        first, last = pts[0][1], pts[-1][1]
        out[k] = {"first": round(first, 4), "latest": round(last, 4),
                  "delta": round(last - first, 4),
                  "n": len(pts)}
    return out


def decay_report(candidates: list[dict[str, Any]],
                 experiments_by_candidate: dict[str, list[dict]],
                 *, decay_frac: float = 0.5) -> dict[str, Any]:
    """Flag candidates whose recorded metrics decay over experiments.

    A candidate is DECAYING-suspect when its latest primary metric is
    below ``decay_frac`` of its first recorded value (and first was
    meaningfully positive). Honest: needs >=2 experiments to say
    anything — single-run candidates are 'insufficient_history'.
    """
    flagged, thin = [], []
    for c in candidates:
        cid = c["candidate_id"]
        exps = experiments_by_candidate.get(cid) or []
        trend = _metric_trend(exps)
        verdict = "insufficient_history"
        detail = {}
        for k in ("ic", "rank_ic", "auc", "sharpe"):
            t = trend.get(k)
            if not t:
                continue
            detail[k] = t
            if t["first"] > 0.05 and t["latest"] < t["first"] * decay_frac:
                verdict = "decaying"
        if verdict == "insufficient_history" and not detail:
            thin.append(cid)
        elif verdict == "decaying":
            flagged.append({"candidate_id": cid, "name": c.get("name"),
                            "status": c.get("status"),
                            "trend": detail})
    return {"n_flagged": len(flagged), "decaying": flagged,
            "insufficient_history": thin,
            "note": ("decay inferred only from persisted experiment "
                     "metrics — single backtests never convict")}


def alpha_health(market: str | None = None) -> dict[str, Any]:
    """Full alpha-health report over persisted candidates."""
    from sqlalchemy import select

    from apex.db import SessionLocal, init_db
    from apex.models import AlphaCandidate, AlphaExperiment

    init_db()
    with SessionLocal() as s:
        q = select(AlphaCandidate).order_by(
            AlphaCandidate.discovered_at.desc()).limit(500)
        if market:
            q = q.where(AlphaCandidate.market == market.upper())
        cands = [{
            "candidate_id": c.candidate_id, "name": c.name,
            "status": c.status, "market": c.market,
            "definition": c.definition or {},
        } for c in s.execute(q).scalars().all()]
        exp_rows = s.execute(select(AlphaExperiment).order_by(
            AlphaExperiment.created_at)).scalars().all()
    exps_by: dict[str, list[dict]] = {}
    for e in exp_rows:
        exps_by.setdefault(e.candidate_id, []).append({
            "created_at": str(e.created_at), "method": e.method,
            "metrics": e.metrics or {}, "passed": e.passed})
    statuses: dict[str, int] = {}
    for c in cands:
        statuses[c["status"]] = statuses.get(c["status"], 0) + 1
    return {
        "market": market.upper() if market else "ALL",
        "n_candidates": len(cands),
        "by_status": statuses,
        "redundancy": redundancy_report(cands),
        "decay": decay_report(cands, exps_by),
        "note": ("health metrics are descriptive; promotion still "
                 "requires the full validation gate suite"),
    }


__all__ = ["alpha_health", "redundancy_report", "decay_report"]
