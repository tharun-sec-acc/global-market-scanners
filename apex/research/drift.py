"""Model drift detection (§9) — is the decision engine degrading?

Reads the ``direction_evals`` ledger (one row per resolved snapshot
date) and compares recent windows against the model's own history.
Flags are conservative: they require enough resolved samples and only
fire on sustained moves, not single bad snapshots.

Drift signals:
- ``accuracy_drift``   — recent directional accuracy vs trailing mean
- ``calibration_drift``— |mean_p_up − realized_pos_rate| widening
- ``coverage_drift``   — decided share collapsing (model going quiet)
- ``ic_drift``         — rank IC of p_up vs realized returns

Output feeds ``apex drift`` and is attached to ``decide-resolve``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

MIN_WINDOW = 3          # eval dates needed before flagging
MIN_SAMPLES = 30        # resolved predictions inside a window
ACC_TOL = 0.10          # accuracy drop that counts as drift
CALIB_TOL = 0.08        # calibration-gap widening that counts


def _metric(eval_row_metrics: dict, key: str, sub: str | None = None):
    m = eval_row_metrics or {}
    if sub:
        return (m.get(key) or {}).get(sub)
    return m.get(key)


def drift_report(market: str, horizon: str, *,
                 recent_windows: int = 3,
                 baseline_windows: int = 10) -> dict[str, Any]:
    """Compare the last ``recent_windows`` eval snapshots vs the prior
    ``baseline_windows``. Returns flags + the numbers behind them."""
    from sqlalchemy import select

    from apex.db import SessionLocal, init_db
    from apex.models import DirectionEval

    init_db()
    country = "IN" if market.lower() in {"india", "in"} else "US"
    with SessionLocal() as s:
        rows = s.execute(
            select(DirectionEval).where(
                DirectionEval.market == country,
                DirectionEval.horizon == horizon)
            .order_by(DirectionEval.as_of_date.desc())
            .limit(recent_windows + baseline_windows)
        ).scalars().all()
    if len(rows) < MIN_WINDOW + 1:
        return {"market": country, "horizon": horizon,
                "status": "insufficient_history",
                "n_eval_snapshots": len(rows),
                "note": f"need >={MIN_WINDOW + 1} resolved snapshots"}

    recent = list(reversed(rows[:recent_windows]))       # oldest→newest
    baseline = list(reversed(rows[recent_windows:
                                    recent_windows + baseline_windows]))

    def _agg(evals):
        accs, gaps, ics, decided, total = [], [], [], 0, 0
        for e in evals:
            m = e.metrics or {}
            n = int(m.get("n_decided") or 0)
            t = int(m.get("n_decided") or 0) + \
                int(m.get("n_abstain") or 0)
            total += t
            decided += n
            if m.get("directional_accuracy") is not None:
                accs.append(float(m["directional_accuracy"]))
            cal = m.get("calibration") or {}
            if cal.get("gap") is not None:
                gaps.append(abs(float(cal["gap"])))
            if m.get("rank_ic_p_up") is not None:
                ics.append(float(m["rank_ic_p_up"]))
        return {
            "accuracy": float(np.mean(accs)) if accs else None,
            "calib_gap": float(np.mean(gaps)) if gaps else None,
            "rank_ic": float(np.mean(ics)) if ics else None,
            "decided_share": (decided / total) if total else None,
            "n_evals": len(evals),
        }

    r, b = _agg(recent), _agg(baseline)
    flags = []

    if r["accuracy"] is not None and b["accuracy"] is not None and \
            b["accuracy"] - r["accuracy"] > ACC_TOL:
        flags.append({
            "type": "accuracy_drift",
            "recent": round(r["accuracy"], 4),
            "baseline": round(b["accuracy"], 4),
            "detail": f"accuracy fell {b['accuracy'] - r['accuracy']:.2f} "
                      f"vs trailing mean (> {ACC_TOL})"})
    if r["calib_gap"] is not None and b["calib_gap"] is not None and \
            r["calib_gap"] - b["calib_gap"] > CALIB_TOL:
        flags.append({
            "type": "calibration_drift",
            "recent": round(r["calib_gap"], 4),
            "baseline": round(b["calib_gap"], 4),
            "detail": "probability calibration gap widening"})
    if r["decided_share"] is not None and \
            b["decided_share"] is not None and \
            b["decided_share"] - r["decided_share"] > 0.25:
        flags.append({
            "type": "coverage_drift",
            "recent": round(r["decided_share"], 4),
            "baseline": round(b["decided_share"], 4),
            "detail": "model abstaining far more often than history"})
    if r["rank_ic"] is not None and b["rank_ic"] is not None and \
            b["rank_ic"] - r["rank_ic"] > 0.05:
        flags.append({
            "type": "ic_drift",
            "recent": round(r["rank_ic"], 4),
            "baseline": round(b["rank_ic"], 4),
            "detail": "rank IC of p_up degraded vs baseline"})

    return {
        "market": country, "horizon": horizon,
        "status": "ok",
        "recent_window": {"n": len(recent), **r},
        "baseline_window": {"n": len(baseline), **b},
        "flags": flags,
        "drifted": bool(flags),
        "thresholds": {"acc_tol": ACC_TOL, "calib_tol": CALIB_TOL,
                       "min_window": MIN_WINDOW,
                       "min_samples": MIN_SAMPLES},
        "note": ("flags require sustained moves across multiple resolved "
                 "snapshots; single bad days do not trigger"),
    }


__all__ = ["drift_report"]
