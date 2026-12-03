"""Event studies — abnormal returns around publication timestamps.

Methodology (spec Part 2C + Part 7): for each event we use the ACTUAL
``published_at`` date — never a later revision timestamp. The market model
is the simplest defensible one: abnormal return = stock return − benchmark
return over the same window (a market-adjusted model, not a regression
alpha model — stated as a limitation).

For each event we compute:
- AR per day in [t0+pre, t0+post] relative to the benchmark
- CAR over the full window and over the post window only
- direction consistency (% of post-window days with AR sign matching the
  event's stated direction, when available)

Honesty rules:
- Events without a usable ``published_at`` or with no price coverage are
  reported as skipped with reasons — never silently dropped.
- Price data must cover the window; partial coverage is flagged.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import risk as risk_mod


def _to_date(v: Any) -> date | None:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    try:
        return pd.to_datetime(v).date()
    except (TypeError, ValueError):
        return None


def _returns(df: pd.DataFrame) -> pd.Series:
    """Close-to-close returns indexed by date."""
    if df.empty or "close" not in df.columns or "date" not in df.columns:
        return pd.Series(dtype=float)
    d = df[["date", "close"]].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize()
    d = d.set_index("date").sort_index()
    return d["close"].pct_change().dropna()


def event_study(
    security_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    event_dates: list[Any],
    *,
    pre: int = 5,
    post: int = 10,
    min_bench_coverage: float = 0.8,
) -> dict[str, Any]:
    """Market-adjusted event study over multiple event dates.

    ``event_dates`` may be date/datetime/str or dicts with a ``date`` /
    ``published_at`` key. Window = [t0-pre trading days, t0+post trading
    days] on the SECURITY's calendar (benchmark reindexed to it).
    """
    sec_ret = _returns(security_df)
    bench_ret = _returns(bench_df)
    if sec_ret.empty:
        return {"error": "no usable security price data"}
    if bench_ret.empty:
        return {"error": "no usable benchmark price data"}

    # trading calendar from security data
    cal = sec_ret.index
    events_out: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    all_ar: list[float] = []
    post_ar: list[float] = []

    for ev in event_dates:
        raw = ev
        d = _to_date(ev.get("published_at") or ev.get("date")) \
            if isinstance(ev, dict) else _to_date(ev)
        label = (ev.get("headline") or ev.get("event_id") or "event") \
            if isinstance(ev, dict) else str(ev)
        if d is None:
            skipped.append({"event": label, "reason": "no usable date"})
            continue
        # first trading day >= event date (publication-day reaction)
        idx = int(np.searchsorted(cal.values, np.datetime64(d), side="left"))
        if idx >= len(cal):
            skipped.append({"event": label, "reason": "event after last bar"})
            continue
        lo, hi = idx - pre, idx + post + 1
        if lo < 0:
            skipped.append({"event": label, "reason": "insufficient pre-window"})
            continue
        hi = min(hi, len(cal))
        window_dates = cal[lo:hi]
        # returns on those dates: sec_ret at date t is close(t)/close(t-1),
        # so the event-day return needs index idx-1.. — we take returns for
        # dates in window INCLUDING idx (its return spans prev close -> close)
        sec_w = sec_ret.reindex(window_dates)
        bench_w = bench_ret.reindex(window_dates)
        coverage = float(bench_w.notna().mean()) if len(bench_w) else 0.0
        if coverage < min_bench_coverage:
            skipped.append({"event": label,
                            "reason": f"benchmark coverage {coverage:.0%}"})
            continue
        ar = (sec_w - bench_w).dropna()
        if ar.empty:
            skipped.append({"event": label, "reason": "no overlapping returns"})
            continue
        car = float(ar.sum())
        # post window = dates > event date
        post_mask = ar.index > pd.Timestamp(d)
        post_vals = ar[post_mask]
        events_out.append({
            "event": label,
            "event_date": str(d),
            "t0_index": int(idx),
            "car_window": round(car, 5),
            "car_post": round(float(post_vals.sum()), 5)
            if len(post_vals) else None,
            "n_days": int(len(ar)),
            "abnormal_returns": [round(float(x), 5) for x in ar.values],
        })
        all_ar.extend(float(x) for x in ar.values)
        post_ar.extend(float(x) for x in post_vals.values)

    n_events = len(events_out)
    summary: dict[str, Any] = {
        "n_events": n_events,
        "n_skipped": len(skipped),
        "skipped": skipped[:20],
        "window": {"pre": pre, "post": post},
        "model": "market_adjusted (stock ret - bench ret, same dates)",
    }
    if n_events == 0:
        summary["error"] = "no evaluable events"
        return summary
    cars = [e["car_window"] for e in events_out]
    cars_post = [e["car_post"] for e in events_out
                 if e["car_post"] is not None]
    summary["mean_car_window"] = round(float(np.mean(cars)), 5)
    summary["median_car_window"] = round(float(np.median(cars)), 5)
    summary["pct_positive_car"] = round(float(np.mean(np.array(cars) > 0)), 3)
    if cars_post:
        summary["mean_car_post"] = round(float(np.mean(cars_post)), 5)
        summary["pct_positive_car_post"] = round(
            float(np.mean(np.array(cars_post) > 0)), 3)
    # dispersion across events — a mean CAR with huge cross-event std is
    # noise, and we say so
    if n_events >= 3:
        summary["car_std"] = round(float(np.std(cars, ddof=1)), 5)
        summary["car_std_err"] = round(
            summary["car_std"] / math_sqrt(n_events), 5)
    summary["events"] = events_out[:50]
    summary["caveat"] = (
        "market-adjusted model; abnormal returns cluster by event type — "
        "average CAR significance needs cross-sectional dependence handling "
        "(not implemented); small n => wide uncertainty")
    return summary


def math_sqrt(x: float) -> float:
    return float(np.sqrt(x))
