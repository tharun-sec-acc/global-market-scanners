"""Point-in-time fundamentals panel over ``FundamentalSnapshot`` history.

The snapshot table is append-only: every ``snapshot_security`` run stores
the metrics *as they were retrievable then*, with ``retrieved_at`` (and
``filed_at`` when the connector knows the filing date) recording when the
data became knowable. This module reconstructs "what did we know about
each security on date D" — the PIT join that honest multi-date factor ICs
need.

Availability rule (documented, conservative):
- A snapshot is visible at ``as_of`` iff ``filed_at <= as_of`` when
  ``filed_at`` is set, else ``retrieved_at <= as_of``.
- When several snapshots qualify, the one with the latest *availability*
  timestamp wins — i.e. most recently filed/known data, not the newest
  period_end (period_end is backward-looking; availability is what matters).

Caveats:
- yfinance ``info`` snapshots carry ``metric_set='current_v1'`` with
  ``period_end = retrieval date`` — they are PIT w.r.t. *retrieval*, not
  w.r.t. fiscal period. True fiscal-period PIT needs statement-level
  ``filed_at`` population (see KNOWN_LIMITATIONS).
- Survivorship: the securities table is current-state; delisted names are
  absent — panels are PIT in time but not in universe membership.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from apex.models import FundamentalSnapshot, Security


def _avail_ts(snap: FundamentalSnapshot) -> datetime:
    """When this snapshot's contents became knowable."""
    ts = snap.filed_at or snap.retrieved_at
    return ts.replace(tzinfo=None) if ts.tzinfo else ts


def snapshot_asof(
    session: Session,
    security_id: str,
    as_of: date | datetime,
    *,
    metric_set: str | None = None,
) -> dict[str, Any] | None:
    """Latest snapshot for one security knowable at ``as_of``.

    Returns ``{"metrics": {...}, "period_end": ..., "available_at": ...,
    "filed_at": ..., "retrieved_at": ...}`` or ``None``.
    """
    cutoff = (as_of if isinstance(as_of, datetime)
              else datetime(as_of.year, as_of.month, as_of.day))
    if cutoff.tzinfo:
        cutoff = cutoff.replace(tzinfo=None)
    q = select(FundamentalSnapshot).where(
        FundamentalSnapshot.security_id == security_id)
    if metric_set:
        q = q.where(FundamentalSnapshot.metric_set == metric_set)
    rows = session.execute(q).scalars().all()
    best: FundamentalSnapshot | None = None
    best_ts: datetime | None = None
    for r in rows:
        ts = _avail_ts(r)
        if ts <= cutoff and (best_ts is None or ts > best_ts):
            best, best_ts = r, ts
    if best is None:
        return None
    return {
        "metrics": dict(best.metrics),
        "period_end": best.period_end.isoformat() if best.period_end else None,
        "available_at": best_ts.isoformat() if best_ts else None,
        "filed_at": best.filed_at.isoformat() if best.filed_at else None,
        "retrieved_at": best.retrieved_at.isoformat()
        if best.retrieved_at else None,
        "metric_set": best.metric_set,
        "source": best.source,
    }


def panel_asof(
    session: Session,
    as_of: date | datetime,
    *,
    country: str | None = None,
    metric_set: str | None = None,
    active_only: bool = True,
) -> dict[str, dict[str, Any]]:
    """Cross-section at ``as_of``: ``{symbol: {metric: value}}``.

    One row per security — the latest snapshot knowable at that date.
    """
    cutoff = (as_of if isinstance(as_of, datetime)
              else datetime(as_of.year, as_of.month, as_of.day))
    if cutoff.tzinfo:
        cutoff = cutoff.replace(tzinfo=None)

    sq = select(Security.security_id, Security.symbol, Security.country)
    if country:
        sq = sq.where(Security.country == country)
    if active_only:
        from apex.models import ListingStatus
        sq = sq.where(Security.status == ListingStatus.ACTIVE)
    secs = {
        sid: {"symbol": sym, "country": cty}
        for sid, sym, cty in session.execute(sq).all()
    }

    # Pull all snapshots once; pick per-security latest visible in Python —
    # snapshot counts are modest and this keeps the PIT rule in one place.
    fq = select(FundamentalSnapshot)
    if metric_set:
        fq = fq.where(FundamentalSnapshot.metric_set == metric_set)
    snaps = session.execute(fq).scalars().all()

    latest: dict[str, tuple[datetime, FundamentalSnapshot]] = {}
    for r in snaps:
        if r.security_id not in secs:
            continue
        ts = _avail_ts(r)
        if ts > cutoff:
            continue
        cur = latest.get(r.security_id)
        if cur is None or ts > cur[0]:
            latest[r.security_id] = (ts, r)

    out: dict[str, dict[str, Any]] = {}
    for sid, (ts, snap) in latest.items():
        meta = secs[sid]
        metrics = dict(snap.metrics)
        metrics["_available_at"] = ts.isoformat()
        metrics["_period_end"] = snap.period_end.isoformat() \
            if snap.period_end else None
        out[meta["symbol"]] = metrics
    return out


def build_panel(
    session: Session,
    dates: list[date],
    *,
    country: str | None = None,
    metric_set: str | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """``{as_of_iso: panel_asof(...)}`` for each date — feed to
    ``factor_research`` factor construction."""
    return {
        d.isoformat(): panel_asof(session, d, country=country,
                                  metric_set=metric_set)
        for d in dates
    }


def coverage_report(
    session: Session,
    *,
    country: str | None = None,
) -> dict[str, Any]:
    """How much PIT history actually exists — honest data-availability view."""
    q = select(FundamentalSnapshot)
    rows = session.execute(q).scalars().all()
    by_sec: dict[str, list[FundamentalSnapshot]] = {}
    for r in rows:
        by_sec.setdefault(r.security_id, []).append(r)
    n_multi = sum(1 for v in by_sec.values() if len(v) > 1)
    first = min((_avail_ts(r) for r in rows), default=None)
    last = max((_avail_ts(r) for r in rows), default=None)
    return {
        "n_snapshots": len(rows),
        "n_securities_with_history": len(by_sec),
        "n_securities_multi_snapshot": n_multi,
        "earliest_available": first.isoformat() if first else None,
        "latest_available": last.isoformat() if last else None,
        "note": ("snapshots accrue from worker runs; a PIT panel needs "
                 ">=2 dates per security to span time — currently "
                 f"{n_multi} securities have multi-date history"),
    }


__all__ = [
    "snapshot_asof", "panel_asof", "build_panel", "coverage_report",
]
