"""§20 — hypothetical portfolios built from decide() rankings.

Takes the latest immutable ``direction_predictions`` UP slate for a
market+horizon, applies universe constraints (sector cap, optional
liquidity floor), then runs the ``analysis.portfolio`` weighting
comparison and persists an append-only ``PortfolioSimulation``.

Honesty rules:
- weights come from realised-return covariance on stored bars —
  estimation error is reported (condition number, caveats), never
  hidden;
- sector cap is enforced at *selection* time as a count cap
  (``ceil(top_n * sector_cap)`` names per sector) — documented
  approximation before weights exist;
- no live trading, no expected-return guarantees.
"""
from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pandas as pd


def select_universe(
    rows: list[dict[str, Any]],
    top_n: int,
    *,
    sector_cap: float | None = None,
    sector_of: dict[str, str] | None = None,
    score_key: str = "p_up",
) -> list[dict[str, Any]]:
    """Top-N UP decisions by score, optionally sector-capped.

    ``sector_cap`` is a max *count* fraction per sector:
    ``ceil(top_n * sector_cap)`` names — a selection-time proxy for the
    weight cap, applied before covariance weighting exists.
    """
    sector_of = sector_of or {}
    cands = [r for r in rows
             if r.get("direction") == "UP"
             and r.get(score_key) is not None]
    cands.sort(key=lambda r: r[score_key] or 0, reverse=True)
    if not sector_cap:
        return cands[:top_n]
    per_sector_max = max(1, math.ceil(top_n * sector_cap))
    counts: dict[str, int] = {}
    out = []
    for r in cands:
        sec = sector_of.get(r["symbol"], "unknown")
        if counts.get(sec, 0) >= per_sector_max:
            continue
        counts[sec] = counts.get(sec, 0) + 1
        out.append(r)
        if len(out) >= top_n:
            break
    return out


def _returns_panel(country: str, symbols: list[str]
                   ) -> tuple[pd.DataFrame, dict[str, float]]:
    """Close-price returns + median dollar-volume per symbol."""
    from apex.analysis import prices as price_store

    frames: dict[str, pd.Series] = {}
    dollar_vol: dict[str, float] = {}
    for sym in symbols:
        df = price_store.load(country, sym)
        if df.empty or "close" not in df.columns:
            continue
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        d = d.sort_values("date").set_index("date")
        frames[sym] = d["close"].astype(float)
        if "volume" in d.columns:
            dv = (d["close"] * d["volume"]).rolling(20,
                                                    min_periods=10).median()
            last = dv.dropna()
            if len(last):
                dollar_vol[sym] = float(last.iloc[-1])
    px = pd.DataFrame(frames).sort_index()
    return px.pct_change().dropna(how="all"), dollar_vol


def _sector_map(country: str, symbols: list[str]) -> dict[str, str]:
    try:
        from sqlalchemy import select
        from apex.db import SessionLocal
        from apex.models import Security
        out: dict[str, str] = {}
        with SessionLocal() as s:
            for sym, sec in s.execute(select(
                    Security.symbol, Security.sector).where(
                    Security.country == country,
                    Security.symbol.in_(symbols))).all():
                out[sym] = sec or "unknown"
        return out
    except Exception:  # noqa: BLE001
        return {}


def _sector_exposure(weights: dict[str, float],
                     sector_of: dict[str, str]) -> dict[str, float]:
    exp: dict[str, float] = {}
    for sym, w in weights.items():
        sec = sector_of.get(sym, "unknown")
        exp[sec] = exp.get(sec, 0.0) + float(w or 0.0)
    return {k: round(v, 4) for k, v in
            sorted(exp.items(), key=lambda kv: -kv[1])}


def _benchmark_perf(country: str, rets: pd.DataFrame,
                    weights: dict[str, float],
                    min_obs: int = 60) -> dict[str, Any]:
    """Chosen scheme vs market benchmark over the aligned window."""
    from apex.analysis import portfolio as pf
    from apex.analysis import prices as price_store
    from apex.analysis import risk as risk_mod

    bench = "^NSEI" if country == "IN" else "SPY"
    bdf = price_store.load(country, bench)
    if bdf.empty:
        bdf = price_store.fetch_yf(bench, period="5y")
    if bdf.empty:
        return {"benchmark": bench, "error": "no benchmark series"}
    b = bdf.copy()
    b["date"] = pd.to_datetime(b["date"])
    b = b.sort_values("date").set_index("date")["close"].astype(float)
    bret = b.pct_change()
    pr = pf.portfolio_returns(weights, rets).dropna()
    common = pr.index.intersection(bret.dropna().index)
    if len(common) < min_obs:
        return {"benchmark": bench,
                "error": f"only {len(common)} aligned obs"}
    p, bb = pr.loc[common], bret.loc[common]
    pp, bp = risk_mod.performance(p.values), risk_mod.performance(bb.values)
    keys = ("cagr", "sharpe", "max_drawdown", "ann_volatility")
    return {"benchmark_name": bench, "n_obs": int(len(common)),
            "portfolio": {k: pp.get(k) for k in keys},
            "benchmark_perf": {k: bp.get(k) for k in keys}}


def build_portfolio(
    market: str,
    *,
    horizon: str = "20d",
    top_n: int = 10,
    scheme: str = "risk_parity",
    sector_cap: float | None = 0.30,
    min_dollar_vol: float | None = None,
    as_of: date | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Decide rankings -> constrained hypothetical portfolio."""
    from sqlalchemy import select

    from apex.analysis import portfolio as pf
    from apex.db import SessionLocal, init_db
    from apex.models import DirectionPrediction, PortfolioSimulation

    init_db()
    country = "IN" if market.lower() in {"india", "in"} else "US"

    with SessionLocal() as s:
        q = select(DirectionPrediction).where(
            DirectionPrediction.market == country,
            DirectionPrediction.horizon == horizon,
            DirectionPrediction.direction == "UP")
        if as_of:
            q = q.where(DirectionPrediction.as_of_date == as_of)
        else:
            from sqlalchemy import func
            latest_d = select(func.max(DirectionPrediction.as_of_date)
                              ).where(
                DirectionPrediction.market == country,
                DirectionPrediction.horizon == horizon).scalar_subquery()
            q = q.where(DirectionPrediction.as_of_date == latest_d)
        preds = s.execute(q.order_by(
            DirectionPrediction.p_up.desc())).scalars().all()
        rows = [{"symbol": r.symbol, "direction": r.direction,
                 "p_up": r.p_up, "p_down": r.p_down,
                 "expected_return": r.expected_return,
                 "as_of": str(r.as_of_date)} for r in preds]
        snap_date = preds[0].as_of_date if preds else None

    if not rows:
        return {"error": "no UP direction_predictions — run `apex decide`",
                "market": country, "horizon": horizon}

    symbols_all = [r["symbol"] for r in rows]
    sector_of = _sector_map(country, symbols_all)
    chosen = select_universe(rows, top_n, sector_cap=sector_cap,
                             sector_of=sector_of)
    symbols = [r["symbol"] for r in chosen]
    if len(symbols) < 2:
        return {"error": "fewer than 2 eligible UP symbols after "
                         "constraints", "market": country}

    rets, dollar_vol = _returns_panel(country, symbols)
    if rets.empty or rets.notna().sum().max() < 60:
        return {"error": "insufficient aligned price history",
                "market": country, "symbols": symbols}

    # optional liquidity floor on median dollar volume
    dropped_liq: list[str] = []
    if min_dollar_vol is not None:
        keep = [s for s in symbols
                if dollar_vol.get(s, 0.0) >= min_dollar_vol]
        dropped_liq = sorted(set(symbols) - set(keep))
        if len(keep) >= 2:
            symbols = keep
            rets = rets[[c for c in rets.columns if c in keep]]

    caps: dict[str, float] = {}
    try:
        from apex.analysis import fundamentals as fm
        from apex.models import Security
        with SessionLocal() as s:
            for sym in symbols:
                sec = s.execute(select(Security).where(
                    Security.symbol == sym,
                    Security.country == country)).scalar_one_or_none()
                if sec is not None:
                    snap = fm.latest_snapshot(sec.security_id) or {}
                    if snap.get("market_cap"):
                        caps[sym] = snap["market_cap"]
    except Exception:  # noqa: BLE001
        pass

    comparison = pf.compare_weightings(symbols, rets, caps=caps or None)
    scheme_row = comparison["schemes"].get(scheme) or {}
    weights = scheme_row.get("weights") or {}
    if not weights:
        return {"error": f"scheme {scheme!r} unavailable",
                "available": sorted(comparison["schemes"])}

    exposure = _sector_exposure(weights, sector_of)
    breaches = {sec: w for sec, w in exposure.items()
                if sector_cap and w > sector_cap + 1e-6}
    bench = _benchmark_perf(country, rets, weights)

    # turnover vs previous simulation of same market+horizon
    turnover_prev = None
    prev_syms: list[str] = []
    try:
        with SessionLocal() as s:
            prev = s.execute(select(PortfolioSimulation).where(
                PortfolioSimulation.market == country,
                PortfolioSimulation.horizon == horizon,
                PortfolioSimulation.as_of_date < (snap_date or date.today()),
            ).order_by(PortfolioSimulation.as_of_date.desc())
                .limit(1)).scalar_one_or_none()
            if prev is not None and prev.weights:
                prev_syms = prev.symbols or []
                turnover_prev = pf.turnover(prev.weights, weights)
    except Exception:  # noqa: BLE001
        pass

    payload = {
        "market": country, "horizon": horizon, "scheme": scheme,
        "as_of": str(snap_date) if snap_date else None,
        "universe": {"n_up_candidates": len(rows),
                     "n_selected": len(symbols),
                     "dropped_liquidity": dropped_liq,
                     "sector_cap": sector_cap},
        "weights": weights,
        "sector_exposure": exposure,
        "sector_cap_breaches": breaches,
        "concentration": pf.concentration(weights),
        "liquidity": {s: round(dollar_vol[s], 0)
                      for s in symbols if s in dollar_vol},
        "benchmark": bench,
        "scheme_metrics": {k: scheme_row.get(k)
                           for k in ("cagr", "sharpe", "max_drawdown",
                                     "ann_volatility", "caveat")},
        "comparison_summary": {
            name: {"sharpe": (row.get("sharpe")),
                   "cagr": row.get("cagr")}
            for name, row in comparison["schemes"].items()
            if isinstance(row, dict) and "weights" in row},
        "turnover_vs_prev": turnover_prev,
        "disclaimer": ("hypothetical portfolio from model rankings — "
                       "research only, no live trading"),
    }

    out = dict(payload)
    out["symbols"] = symbols
    if persist and snap_date is not None:
        try:
            with SessionLocal() as s:
                existing = s.execute(select(PortfolioSimulation).where(
                    PortfolioSimulation.as_of_date == snap_date,
                    PortfolioSimulation.market == country,
                    PortfolioSimulation.horizon == horizon,
                    PortfolioSimulation.scheme == scheme)).scalar_one_or_none()
                if existing is None:
                    s.add(PortfolioSimulation(
                        as_of_date=snap_date, market=country,
                        horizon=horizon, scheme=scheme, top_n=top_n,
                        symbols=symbols, weights=weights,
                        sector_exposure=exposure,
                        metrics={"scheme": scheme_row,
                                 "benchmark": bench},
                        turnover_vs_prev=(
                            turnover_prev or {}).get(
                                "one_way_turnover")
                        if isinstance(turnover_prev, dict) else None,
                        payload=payload))
                    s.commit()
                    out["persisted"] = True
                else:
                    out["persisted"] = "already_exists"
        except Exception as exc:  # noqa: BLE001
            out["persisted"] = {"error": str(exc)[:200]}
    return out


__all__ = ["select_universe", "build_portfolio"]
