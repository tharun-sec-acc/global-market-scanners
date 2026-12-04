"""§11 — recommendation-POLICY backtest.

Replays every persisted decide() snapshot day-by-day, re-applies the
briefing qualification gates, and measures what the *policy* actually
delivered: pick forward returns vs honest baselines, rec-days vs
no-rec-days, and the gated policy vs the same engine without gates.

Baselines per day (all point-in-time, from stored bars only):
- ``pick``      — the gated briefing recommendation (or none)
- ``top_raw``   — highest p_up UP row with NO gates (abstention-off)
- ``up_mean``   — equal-weight mean forward return of all UP rows
- ``all_mean``  — equal-weight mean of every decided row (market proxy)

Honesty rules: days whose forward window isn't fully covered by stored
prices are skipped (marked ``unresolved``); nothing is fabricated.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

HORIZON_BARS = {"5d": 5, "10d": 10, "20d": 20, "60d": 60,
                "90d": 90, "126d": 126, "252d": 252}


def _forward_return(market: str, symbol: str, as_of: str,
                    n_bars: int) -> float | None:
    """Close-to-close forward return over ``n_bars`` trading days."""
    from apex.analysis import prices as price_store
    try:
        df = price_store.load(market, symbol)
    except Exception:  # noqa: BLE001
        return None
    if df is None or df.empty or "close" not in df.columns:
        return None
    df = df.sort_values("date").reset_index(drop=True)
    day = pd.Timestamp(as_of)
    # first bar on/after as_of = entry; need n_bars after it
    pos = int((df["date"] >= day).idxmax()) if (df["date"] >= day).any() \
        else len(df)
    after = df.iloc[pos:]
    if len(after) < n_bars + 1:
        return None
    entry = float(after["close"].iloc[0])
    exit_ = float(after["close"].iloc[n_bars])
    if not entry or not np.isfinite(entry):
        return None
    return exit_ / entry - 1.0


def _rows_for_day(s, country: str, horizon: str, day) -> list[dict]:
    from apex.models import DirectionPrediction
    from sqlalchemy import select
    recs = s.execute(select(DirectionPrediction).where(
        DirectionPrediction.market == country,
        DirectionPrediction.horizon == horizon,
        DirectionPrediction.as_of_date == day)).scalars().all()
    out = []
    for r in recs:
        ev = r.evidence if isinstance(r.evidence, dict) else {}
        q = ev.get("quantitative") if isinstance(
            ev.get("quantitative"), dict) else {}
        out.append({
            "symbol": r.symbol, "direction": r.direction,
            "p_up": r.p_up, "expected_return": r.expected_return,
            "expected_volatility": q.get("expected_volatility"),
            "expected_shortfall_q05": q.get("expected_shortfall_q05"),
            "confidence": q.get("confidence"),
            "uncertainty": r.uncertainty,
            "member_spread": r.member_spread,
            "n_members": r.n_members,
            "data_freshness": ev.get("data_freshness") or {},
            "as_of": str(day),
        })
    return out


def _briefing_verdict(rows: list[dict], horizon: str,
                      cfg=None) -> dict[str, Any]:
    """Re-apply gates without liquidity lookup (price-load heavy)."""
    from apex.research import briefing as br
    cfg = cfg or br.BriefingConfig(horizon=horizon)
    payload = {"market": "US", "horizon": horizon,
               "regime": "", "decisions": rows, "meta": {}}
    return br.build_briefing(payload, market="US", cfg=cfg,
                             liquidity=False, persist=False)


def policy_eval(market: str = "US", horizon: str = "20d", *,
                limit_days: int | None = None) -> dict[str, Any]:
    """Replay persisted snapshots → policy-vs-baseline report."""
    from sqlalchemy import select

    from apex.db import SessionLocal, init_db
    from apex.models import DirectionPrediction

    init_db()
    country = "IN" if market.lower() in {"india", "in"} else "US"
    n_bars = HORIZON_BARS.get(horizon)
    if n_bars is None:
        return {"error": f"unsupported horizon {horizon!r}"}

    with SessionLocal() as s:
        days = s.execute(select(DirectionPrediction.as_of_date).where(
            DirectionPrediction.market == country,
            DirectionPrediction.horizon == horizon)
            .distinct().order_by(DirectionPrediction.as_of_date)
        ).scalars().all()
        if limit_days:
            days = days[-limit_days:]
        day_rows = {str(d): _rows_for_day(s, country, horizon, d)
                    for d in days}

    rec_days, no_rec_days = [], []
    unresolved = 0
    series = {"pick": [], "top_raw": [], "up_mean": [], "all_mean": []}
    excess = []

    for day, rows in sorted(day_rows.items()):
        if not rows:
            continue
        b = _briefing_verdict(rows, horizon)
        decided = [r for r in rows if r.get("direction") != "ABSTAIN"]

        # forward returns for every decided row (one price load each)
        fret = {}
        for r in decided:
            fr = _forward_return(country, r["symbol"], day, n_bars)
            if fr is not None:
                fret[r["symbol"]] = fr
        if not fret:
            unresolved += 1
            continue

        ups = [r for r in decided if r.get("direction") == "UP"]
        up_rets = [fret[r["symbol"]] for r in ups
                   if r["symbol"] in fret]
        all_rets = list(fret.values())

        pick_sym = (b.get("recommendation") or {}).get("symbol")
        pick_ret = fret.get(pick_sym) if pick_sym else None
        if pick_ret is not None:
            rec_days.append({"day": day, "symbol": pick_sym,
                             "ret": pick_ret})
            series["pick"].append(pick_ret)
            if all_rets:
                excess.append(pick_ret - float(np.mean(all_rets)))
        else:
            no_rec_days.append(day)

        # no-gate variant: best p_up among UP rows
        raw = [r for r in ups if r.get("p_up") is not None]
        if raw:
            top = max(raw, key=lambda r: r["p_up"])
            if top["symbol"] in fret:
                series["top_raw"].append(fret[top["symbol"]])
        if up_rets:
            series["up_mean"].append(float(np.mean(up_rets)))
        if all_rets:
            series["all_mean"].append(float(np.mean(all_rets)))

    def _stats(xs: list[float]) -> dict[str, float | int | None]:
        if not xs:
            return {"n": 0, "mean": None, "hit_rate": None,
                    "sharpe": None}
        a = np.asarray(xs, dtype=float)
        sd = float(a.std())
        return {"n": len(xs), "mean": round(float(a.mean()), 5),
                "hit_rate": round(float((a > 0).mean()), 4),
                "sharpe": round(float(a.mean() / sd), 4)
                if sd > 0 else None}

    gated = _stats(series["pick"])
    raw = _stats(series["top_raw"])
    return {
        "market": country, "horizon": horizon,
        "days_evaluated": len(day_rows), "unresolved_days": unresolved,
        "rec_days": len(rec_days), "no_rec_days": len(no_rec_days),
        "recommendation_rate": round(
            len(rec_days) / max(1, len(rec_days) + len(no_rec_days)), 4),
        "gated_policy": gated,
        "ungated_top_p_up": raw,
        "baselines": {"up_mean": _stats(series["up_mean"]),
                      "all_mean": _stats(series["all_mean"])},
        "mean_pick_excess_vs_universe": (
            round(float(np.mean(excess)), 5) if excess else None),
        "picks": rec_days[:50],
        "disclaimer": ("policy backtest on persisted decide snapshots; "
                       "forward returns from stored prices; unresolved "
                       "windows excluded — not investment advice"),
    }
