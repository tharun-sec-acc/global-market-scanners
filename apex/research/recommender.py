"""Recommendation engine — turns zoo predictions into ranked,
explained, invalidation-aware opportunities.

Pipeline (``recommend_market``):
1. ``datasets.build_dataset`` — features + labels for the task.
2. ``ensemble.predict_latest`` — train member models on history
   (excluding the label-embargoed tail), score the latest cross-section.
3. Enrich each top pick: latest close, ATR-based invalidation, latest
   fundamentals snapshot, technical signal state, upcoming events
   (catalysts), and the ensemble's own validation badge.

Honesty contract: a recommendation is a *research output*, not advice.
Every row carries ``invalidation`` (what would break the thesis) and
``validation`` (the OOS metrics backing the models used). Symbols are
ranked within their own market only — never cross-market compared.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.ml import datasets as ds_mod
from apex.ml import ensemble as ens
from apex.ml import zoo

log = get_logger("apex.research.recommender")

DEFAULT_MODELS = ["hgb_clf", "rf_clf", "lgbm_clf", "et_clf"]
TASK_HORIZON_DAYS = {"5d": 7, "10d": 14, "20d": 28, "60d": 84, "120d": 168}


def _latest_prices(country: str, symbols: list[str]) -> dict[str, dict]:
    """Latest close + ATR14 from the price store."""
    from apex.analysis import prices as price_store
    from apex.analysis import technical as tech

    out = {}
    for sym in symbols:
        df = price_store.load(country, sym)
        if df.empty or len(df) < 20:
            continue
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
        d = d.sort_values("date")
        last = d.iloc[-1]
        atr14 = float(tech.atr(d.tail(60), 14).iloc[-1]) \
            if len(d) >= 20 else None
        out[sym] = {
            "close": float(last["close"]),
            "date": str(pd.Timestamp(last["date"]).date()),
            "atr14": atr14,
            "atr_pct": round(atr14 / float(last["close"]), 4)
            if atr14 else None,
            "ret_21d": float(d["close"].iloc[-1]
                             / d["close"].iloc[-22] - 1)
            if len(d) > 22 else None,
        }
    return out


def _fundamentals_for(country: str, symbols: list[str]) -> dict[str, dict]:
    """Latest stored fundamentals snapshot per symbol."""
    from apex.analysis import fundamentals as fm
    from apex.models import Security

    out = {}
    with SessionLocal() as s:
        secs = s.execute(
            select(Security).where(Security.country == country,
                                   Security.symbol.in_(symbols))
        ).scalars().all()
        for sec in secs:
            snap = fm.latest_snapshot(sec.security_id)
            if snap:
                keep = {k: snap.get(k) for k in (
                    "pe_ratio", "pb_ratio", "ev_ebitda", "roe",
                    "profit_margin", "revenue_growth", "earnings_growth",
                    "debt_equity", "fcf", "dividend_yield", "beta",
                    "market_cap")}
                out[sec.symbol] = {k: v for k, v in keep.items()
                                   if v is not None}
    return out


def _catalysts(country: str, symbols: list[str],
               days_ahead: int = 30) -> dict[str, list[dict]]:
    """Upcoming events per symbol from the events table."""
    from apex.models import Event, EventSecurity, Security

    out: dict[str, list[dict]] = {}
    horizon = date.today() + timedelta(days=days_ahead)
    with SessionLocal() as s:
        secs = {sec.symbol: sec.security_id for sec in s.execute(
            select(Security).where(Security.country == country,
                                   Security.symbol.in_(symbols))
        ).scalars().all()}
        if not secs:
            return out
        rows = s.execute(
            select(Event, EventSecurity)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .where(EventSecurity.security_id.in_(secs.values()))
            .where(Event.event_date.isnot(None))
            .where(Event.event_date >= date.today())
            .where(Event.event_date <= horizon)
            .order_by(Event.event_date)
        ).all()
        inv = {v: k for k, v in secs.items()}
        for ev_, _es in rows:
            sym = inv.get(_es.security_id)
            if not sym:
                continue
            out.setdefault(sym, []).append({
                "date": ev_.event_date.isoformat()
                if ev_.event_date else None,
                "type": ev_.event_type.value if ev_.event_type else None,
                "headline": (ev_.headline or "")[:160],
                "materiality": round(ev_.materiality or 0.0, 3),
            })
    return out


def recommend_market(
    market: str,
    *,
    task: str = "C_outperform",
    horizon: str = "20d",
    top_n: int = 20,
    models: list[str] | None = None,
    limit: int = 60,
    ensemble_rule: str = "weighted",
    min_score: float | None = None,
) -> dict[str, Any]:
    """Ranked recommendations for one market.

    ``task``: C_outperform (default — P(beat benchmark)) or
    A_rank/B_return/D_downside/E_trend. ``horizon`` in sessions-days
    (5d/10d/20d/60d/120d) for tasks that accept it.
    """
    country = "IN" if market.lower() in {"india", "in"} else "US"
    model_names = models or DEFAULT_MODELS
    horizon_days = TASK_HORIZON_DAYS.get(horizon, 28)

    ds = ds_mod.build_dataset(country, task, horizon=horizon,
                              limit=limit)
    if "error" in ds:
        return ds

    pred = ens.predict_latest(
        ds, model_names, kind="classification", rule=ensemble_rule,
        holdout_bars=horizon_days)  # embargo labels near 'now'
    if "error" in pred:
        return pred

    top = pred["top"][:top_n]
    if min_score is not None:
        top = [r for r in top if r["score"] >= min_score]
    symbols = [r["symbol"] for r in top]

    prices = _latest_prices(country, symbols)
    funds = _fundamentals_for(country, symbols)
    cats = _catalysts(country, symbols)

    picks = []
    for r in top:
        sym = r["symbol"]
        px = prices.get(sym, {})
        close = px.get("close")
        atr = px.get("atr14")
        invalidation = None
        if close and atr:
            invalidation = {
                "stop_price": round(close - 2.0 * atr, 2),
                "basis": "close − 2×ATR14 (structural)",
                "atr_pct": px.get("atr_pct"),
            }
        picks.append({
            **r,
            "price": px,
            "fundamentals": funds.get(sym, {}),
            "catalysts": cats.get(sym, []),
            "invalidation": invalidation,
            "thesis": _thesis(sym, r, funds.get(sym, {}),
                              cats.get(sym, [])),
        })

    # validation badge: ensemble members' last registry metrics
    badge = _validation_badge(model_names)

    out = {
        "market": country, "task": task, "horizon": horizon,
        "generated_at": pd.Timestamp.now().isoformat(),
        "ensemble": {"rule": ensemble_rule, "members": pred["members"],
                     "latest_date": pred["latest_date"],
                     "n_scored": pred["n_symbols_scored"]},
        "validation": badge,
        "dataset": {"n_rows": ds["n_rows"], "n_symbols": ds["n_symbols"],
                    "date_range": ds["date_range"]},
        "recommendations": picks,
        "disclaimer": ("research output from statistical models — not "
                       "investment advice; past OOS metrics do not "
                       "guarantee future results"),
    }

    # canonical persistence (§26): rankings + full snapshot + member
    # scores. Best-effort — a DB failure must not kill the run.
    try:
        from apex.ml import contracts as _c
        latest = pd.Timestamp(pred["latest_date"]).date()
        out["persistence"] = {
            "rankings": _c.snapshot_rankings(out, as_of=latest),
            "snapshot": _c.snapshot_recommendation(out, as_of=latest),
            "ensemble_preds": _c.record_ensemble_predictions(
                _ens_pred_rows(pred, country, task, horizon),
                as_of=latest),
        }
    except Exception as exc:  # noqa: BLE001
        out["persistence"] = {"error": str(exc)[:200]}
    return out


def _ens_pred_rows(pred: dict, market: str, task: str,
                   horizon: str) -> list[dict]:
    """Flatten predict_latest top rows into ensemble_predictions records."""
    rows: list[dict] = []
    members = pred.get("members") or []
    for r in pred.get("top") or []:
        for m in members:
            key = f"p_{m}"
            if key in r:
                rows.append({"market": market, "symbol": r["symbol"],
                             "task": task, "horizon": horizon,
                             "model_name": m, "proba": r[key],
                             "score": r[key]})
        rows.append({"market": market, "symbol": r["symbol"],
                     "task": task, "horizon": horizon,
                     "model_name": "__ensemble__",
                     "score": r.get("score"), "rule": pred.get("rule", "")})
    return rows


def _thesis(sym: str, row: dict, fund: dict, cats: list) -> str:
    """Human-readable 'why' — assembled from the evidence we actually
    have, never invented."""
    bits = [f"ensemble score {row['score']:.3f}"]
    if fund.get("revenue_growth") and fund["revenue_growth"] > 0.15:
        bits.append(f"revenue growth {fund['revenue_growth']:.0%}")
    if fund.get("profit_margin") and fund["profit_margin"] > 0.15:
        bits.append(f"margin {fund['profit_margin']:.0%}")
    if fund.get("pe_ratio") and 0 < fund["pe_ratio"] < 20:
        bits.append(f"PE {fund['pe_ratio']:.1f}")
    if fund.get("roe") and fund["roe"] > 0.15:
        bits.append(f"ROE {fund['roe']:.0%}")
    if cats:
        bits.append(f"{len(cats)} upcoming event(s)")
    if row.get("ret_21d") is not None:
        bits.append(f"21d momentum {row['ret_21d']:+.1%}")
    return "; ".join(bits) if len(bits) > 1 else bits[0]


def _validation_badge(model_names: list[str]) -> dict[str, Any]:
    """Latest walk-forward/split metrics per member from the registry."""
    from apex.ml import evaluate as evl

    out = {}
    for rec in evl.list_registry(limit=200):
        name = rec.get("model_name") or rec.get("model")
        if name in model_names and name not in out:
            test = (rec.get("results") or {}).get("test") or {}
            out[name] = {
                "auc": test.get("auc"),
                "accuracy": test.get("accuracy"),
                "n": test.get("n"),
                "evaluated_at": rec.get("ts"),
            }
    return {"models": out,
            "note": "metrics are from the most recent registry eval — "
                    "rerun zoo-compare/wf-eval for current numbers"}


__all__ = ["recommend_market", "DEFAULT_MODELS"]
