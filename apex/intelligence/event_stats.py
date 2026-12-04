"""Event-type outcome statistics — do disclosed events predict returns?

For each tracked ``EventType`` we measure market-adjusted abnormal
returns in the ``horizon_days`` trading days AFTER each event's
``published_at`` (never a later revision timestamp). Methodology
matches ``apex.analysis.event_study``: AR = security return −
benchmark return over the same dates (``^NSEI`` for IN, ``SPY`` for
US). Market-wide noise types (policy, sector, geopolitical,
commodity) are excluded — they are context, not company catalysts.

Results persist to ``event_type_stats``. ``usable`` requires
``n_evaluated >= min_n`` AND post-window coverage — thin samples are
kept but flagged unusable so ``decide()`` and the API abstain
honestly instead of trading noise.

Honesty rules:
- An event only counts when BOTH the security and benchmark have
  returns for the post window; partial windows are reported, not
  silently filled.
- Cross-sectional dependence (events cluster in time) is NOT
  corrected — t-stats are descriptive, flagged in ``params``.
- Materiality subsets are reported separately
  (``mean_mat_car_post``) but never replace the full-sample stat.
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select

from apex.db import SessionLocal, init_db
from apex.logging import get_logger
from apex.models import (
    Event,
    EventSecurity,
    EventType,
    EventTypeStats,
    Security,
)

log = get_logger("apex.intelligence.event_stats")

# company-specific catalysts only — market-wide context types excluded
TRACKED_TYPES: tuple[EventType, ...] = (
    EventType.ORDER_WIN, EventType.CONTRACT_AWARD, EventType.NEW_CUSTOMER,
    EventType.CAPACITY_EXPANSION, EventType.NEW_FACILITY,
    EventType.PRODUCT_LAUNCH, EventType.REGULATORY_APPROVAL,
    EventType.GOVERNMENT_TENDER, EventType.MA_ACTIVITY,
    EventType.FUNDRAISING, EventType.DEBT_REDUCTION,
    EventType.PROMOTER_BUY, EventType.PROMOTER_SELL,
    EventType.INSIDER_BUY, EventType.INSIDER_SELL,
    EventType.BULK_DEAL, EventType.BLOCK_DEAL,
    EventType.OWNERSHIP_CHANGE, EventType.SHARE_PLEDGE,
    EventType.PLEDGE_REDUCTION, EventType.MGMT_CHANGE,
    EventType.AUDITOR_RESIGNATION, EventType.LITIGATION,
    EventType.REGULATORY_ACTION, EventType.EARNINGS_SURPRISE,
    EventType.MARGIN_EXPANSION, EventType.MARGIN_CONTRACTION,
    EventType.CASHFLOW_DETERIORATION, EventType.SUPPLY_CHAIN,
)

BENCH = {"IN": "^NSEI", "US": "SPY"}

# an event needs at least this share of horizon post-window days with
# overlapping security+benchmark returns to count as evaluated
MIN_WINDOW_COVERAGE = 0.5
HIGH_MATERIALITY = 0.5


def _returns(df: pd.DataFrame) -> pd.Series:
    """Close-to-close returns indexed by normalized date."""
    if df.empty or "close" not in df.columns or "date" not in df.columns:
        return pd.Series(dtype=float)
    d = df[["date", "close"]].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None) \
        .dt.normalize()
    d = d.set_index("date").sort_index()
    return d["close"].pct_change().dropna()


def _post_ar(sec_ret: pd.Series, bench_ret: pd.Series,
             event_dt: datetime, horizon: int) -> list[float]:
    """Abnormal returns for trading days AFTER the event date.

    Window = the ``horizon`` security-calendar trading days strictly
    after the first trading day >= event date. Only days where BOTH
    series have returns count.
    """
    if sec_ret.empty or bench_ret.empty:
        return []
    cal = sec_ret.index
    d = pd.Timestamp(event_dt).tz_localize(None).normalize()
    idx = int(np.searchsorted(cal.values, np.datetime64(d), side="left"))
    if idx >= len(cal):
        return []
    # days idx+1 .. idx+horizon (post-event; day idx return spans the
    # event day's close-to-close which we exclude — publication timing
    # within the day is unknown, so t0 itself is ambiguous)
    hi = min(idx + horizon + 1, len(cal))
    dates = cal[idx + 1:hi]
    if len(dates) == 0:
        return []
    ar = (sec_ret.reindex(dates) - bench_ret.reindex(dates)).dropna()
    return [float(x) for x in ar.values]


def _load_cached(store: dict, country: str, symbol: str) -> pd.Series:
    key = (country, symbol)
    if key not in store:
        from apex.analysis import prices as price_store
        df = price_store.load(country, symbol)
        store[key] = _returns(df)
    return store[key]


def compute_market_stats(
    country: str,
    *,
    horizon_days: int = 10,
    lookback_days: int = 270,
    min_n: int = 15,
    min_window_coverage: float = MIN_WINDOW_COVERAGE,
    session=None,
) -> dict[str, Any]:
    """Measure & persist per-event-type post-event returns for ``country``.

    Returns a summary dict; rows are upserted into ``event_type_stats``.
    """
    country = country.upper()
    init_db()
    own = session is None
    s = session or SessionLocal()
    try:
        cutoff = datetime.now(timezone.utc).replace(tzinfo=None) \
            - timedelta(days=lookback_days)
        rows = s.execute(
            select(Event, Security)
            .join(EventSecurity, EventSecurity.event_id == Event.event_id)
            .join(Security, Security.security_id
                  == EventSecurity.security_id)
            .where(
                Security.country == country,
                Event.published_at >= cutoff,
                Event.event_type.in_(list(TRACKED_TYPES)),
            )
        ).all()

        bench_sym = BENCH.get(country)
        bench_df = _load_frame(country, bench_sym) if bench_sym \
            else pd.DataFrame()
        if bench_df.empty and bench_sym:
            # same fallback as ml.datasets.benchmark_series — fetch once
            # and persist so later runs (and decide()) reuse it
            try:
                bench_df = _fetch_and_save(country, bench_sym)
            except Exception as exc:  # noqa: BLE001
                log.warning("bench_fetch_failed", bench=bench_sym,
                            error=str(exc)[:200])
        bench_ret = _returns(bench_df)

        # group: (event_type, yf_symbol) -> list[(event_dt, materiality)]
        grouped: dict[tuple[str, str], list[tuple]] = defaultdict(list)
        for ev, sec in rows:
            # one observation per (event, security) link — an event
            # touching N securities contributes N cross-sectional obs
            et = ev.event_type.value if hasattr(ev.event_type, "value") \
                else str(ev.event_type)
            yfs = getattr(sec, "yf_symbol", None) or sec.symbol
            dt = ev.published_at or ev.event_date
            if dt is None:
                continue
            if isinstance(dt, str):
                dt = pd.to_datetime(dt).to_pydatetime()
            grouped[(et, yfs)].append(
                (dt, float(ev.materiality or 0.0), sec.symbol))

        ret_cache: dict = {}
        # per-type accumulators
        cars: dict[str, list[float]] = defaultdict(list)
        mat_cars: dict[str, list[float]] = defaultdict(list)
        n_obs: dict[str, int] = defaultdict(int)
        n_eval: dict[str, int] = defaultdict(int)
        n_skip_cov: dict[str, int] = defaultdict(int)
        n_events_seen: dict[str, int] = defaultdict(int)

        for (et, yfs), evs in grouped.items():
            sec_ret = _load_cached(ret_cache, country, yfs)
            if sec_ret.empty:
                continue
            for dt, mat, _sym in evs:
                n_events_seen[et] += 1
                ars = _post_ar(sec_ret, bench_ret, dt, horizon_days)
                need = max(3, int(math.ceil(horizon_days
                                            * min_window_coverage)))
                if len(ars) < need:
                    n_skip_cov[et] += 1
                    n_obs[et] += len(ars)
                    continue
                car = float(sum(ars))
                cars[et].append(car)
                n_obs[et] += len(ars)
                n_eval[et] += 1
                if mat >= HIGH_MATERIALITY:
                    mat_cars[et].append(car)

        # upsert per type
        upserted = 0
        for et in sorted(set(n_events_seen) | set(cars)):
            c = cars.get(et, [])
            mc = mat_cars.get(et, [])
            n = len(c)
            mean_car = float(np.mean(c)) if n else None
            std = float(np.std(c, ddof=1)) if n >= 2 else None
            t_stat = (mean_car / (std / math.sqrt(n))) \
                if (mean_car is not None and std) else None
            hit = float(np.mean(np.asarray(c) > 0)) if n else None
            usable = (n_eval.get(et, 0) >= min_n
                      and (n_events_seen.get(et, 0) == 0
                           or n_eval.get(et, 0)
                           / max(n_events_seen.get(et, 0), 1)
                           >= min_window_coverage))
            row = s.execute(
                select(EventTypeStats).where(
                    EventTypeStats.market == country,
                    EventTypeStats.event_type == et,
                    EventTypeStats.horizon_days == horizon_days,
                    EventTypeStats.lookback_days == lookback_days,
                )
            ).scalar_one_or_none()
            if row is None:
                row = EventTypeStats(
                    market=country, event_type=et,
                    horizon_days=horizon_days,
                    lookback_days=lookback_days)
                s.add(row)
            row.n_events = int(n_events_seen.get(et, 0))
            row.n_evaluated = int(n_eval.get(et, 0))
            row.n_obs = int(n_obs.get(et, 0))
            row.mean_car_post = round(mean_car, 5) if mean_car is not None \
                else None
            row.car_std = round(std, 5) if std is not None else None
            row.t_stat = round(t_stat, 3) if t_stat is not None else None
            row.hit_rate = round(hit, 4) if hit is not None else None
            row.mean_mat_car_post = round(float(np.mean(mc)), 5) \
                if mc else None
            row.usable = bool(usable)
            row.min_n = min_n
            row.params = {
                "model": "market_adjusted (sec ret - bench ret)",
                "bench": bench_sym,
                "window": "trading days strictly after event date",
                "min_window_coverage": min_window_coverage,
                "high_materiality": HIGH_MATERIALITY,
                "caveat": ("cross-sectional dependence not corrected; "
                           "t-stat descriptive only"),
            }
            row.computed_at = datetime.now(timezone.utc).replace(
                tzinfo=None)
            upserted += 1
        s.commit()
        log.info("event_stats_computed", market=country,
                 horizon=horizon_days, types=upserted)
        return {"market": country, "horizon_days": horizon_days,
                "lookback_days": lookback_days, "types": upserted,
                "bench": bench_sym}
    finally:
        if own:
            s.close()


def _load_frame(country: str, symbol: str) -> pd.DataFrame:
    from apex.analysis import prices as price_store
    return price_store.load(country, symbol)


def _fetch_and_save(country: str, symbol: str) -> pd.DataFrame:
    """Fetch benchmark bars via yfinance and persist to the price store."""
    from apex.analysis import prices as price_store
    df = price_store.fetch_yf(symbol, period="5y")
    if not df.empty:
        price_store.save(country, symbol, df)
    return df


def latest_stats(country: str, *, horizon_days: int = 10,
                 lookback_days: int = 270,
                 session=None) -> dict[str, Any]:
    """All persisted stats for a market+window (usable first)."""
    country = country.upper()
    init_db()
    own = session is None
    s = session or SessionLocal()
    try:
        rows = s.execute(
            select(EventTypeStats).where(
                EventTypeStats.market == country,
                EventTypeStats.horizon_days == horizon_days,
                EventTypeStats.lookback_days == lookback_days,
            ).order_by(EventTypeStats.event_type)
        ).scalars().all()
        out = []
        for r in rows:
            out.append({
                "event_type": r.event_type, "n_events": r.n_events,
                "n_evaluated": r.n_evaluated, "n_obs": r.n_obs,
                "mean_car_post": r.mean_car_post, "car_std": r.car_std,
                "t_stat": r.t_stat, "hit_rate": r.hit_rate,
                "mean_mat_car_post": r.mean_mat_car_post,
                "usable": r.usable, "min_n": r.min_n,
                "computed_at": r.computed_at.isoformat()
                if r.computed_at else None,
            })
        return {"market": country, "horizon_days": horizon_days,
                "lookback_days": lookback_days,
                "n_types": len(out),
                "n_usable": sum(1 for r in out if r["usable"]),
                "stats": out}
    finally:
        if own:
            s.close()


def symbol_event_context(
    country: str,
    symbol: str,
    *,
    recent_days: int = 10,
    horizon_days: int = 10,
    lookback_days: int = 270,
    session=None,
) -> dict[str, Any]:
    """Recent events + measured type-level effects for one symbol.

    Used by ``decide()`` as evidence context — NEVER a direction vote
    on its own (type-level stats are cross-sectional averages, not
    symbol-specific predictions).
    """
    country = country.upper()
    init_db()
    own = session is None
    s = session or SessionLocal()
    try:
        cutoff = datetime.now(timezone.utc).replace(tzinfo=None) \
            - timedelta(days=recent_days)
        rows = s.execute(
            select(Event.event_type, Event.materiality, Event.headline,
                   Event.published_at)
            .join(EventSecurity, EventSecurity.event_id == Event.event_id)
            .join(Security, Security.security_id
                  == EventSecurity.security_id)
            .where(
                Security.country == country,
                Security.symbol == symbol.upper(),
                Event.published_at >= cutoff,
                Event.event_type.in_(list(TRACKED_TYPES)),
            )
            .order_by(Event.published_at.desc())
        ).all()
        recent: dict[str, list[dict]] = defaultdict(list)
        for et, mat, head, dt in rows[:30]:
            name = et.value if hasattr(et, "value") else str(et)
            recent[name].append({
                "materiality": mat, "headline": (head or "")[:120],
                "at": dt.isoformat() if dt else None})

        stats_rows = s.execute(
            select(EventTypeStats).where(
                EventTypeStats.market == country,
                EventTypeStats.horizon_days == horizon_days,
                EventTypeStats.lookback_days == lookback_days,
            )
        ).scalars().all()
        measured = {r.event_type: {
            "n_evaluated": r.n_evaluated, "mean_car_post": r.mean_car_post,
            "t_stat": r.t_stat, "hit_rate": r.hit_rate, "usable": r.usable,
        } for r in stats_rows}
        return {
            "symbol": symbol.upper(), "market": country,
            "recent_days": recent_days,
            "recent": {k: v for k, v in recent.items()},
            "n_recent": sum(len(v) for v in recent.values()),
            "measured": {t: m for t, m in measured.items()
                         if t in recent},
            "stats_available": len(measured),
        }
    finally:
        if own:
            s.close()
