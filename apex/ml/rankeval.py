"""Cross-sectional ranking evaluation (§8.7/§10).

The product ranks stocks against each other per date — so metrics must
be computed *within each date's cross-section*, then averaged. A model
can have great RMSE and useless ranking; these metrics measure the
thing the engine actually sells.

Input contract — a long frame with one row per (date, symbol):

    date      prediction date (any parseable)
    symbol    security identifier
    score     model score (higher = more attractive)
    ret       realized forward return over the horizon (same for all
              symbols in a date is fine — it just won't discriminate)

All functions return honest dicts; empty/degenerate input returns
``{"error": ...}`` or NaN-free empty metrics — never raises.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    need = {"date", "symbol", "score", "ret"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    out["ret"] = pd.to_numeric(out["ret"], errors="coerce")
    return out.dropna(subset=["score", "ret"])


def daily_rank_ic(df: pd.DataFrame, *, method: str = "spearman"
                  ) -> pd.Series:
    """Per-date cross-sectional rank IC (Spearman by default)."""
    d = _prep(df)
    ics = {}
    for day, g in d.groupby("date"):
        if len(g) < 5 or g["score"].nunique() < 2 \
                or g["ret"].nunique() < 2:
            continue
        if method == "pearson":
            ic = g["score"].corr(g["ret"])
        else:
            ic = g["score"].corr(g["ret"], method="spearman")
        if np.isfinite(ic):
            ics[day] = float(ic)
    return pd.Series(ics).sort_index()


def ndcg_at_k(df: pd.DataFrame, k: int = 10) -> dict[str, Any]:
    """Mean NDCG@k across dates (gain = rank of realized return).

    Graded relevance: rel = rank percentile of ret within the date's
    cross-section (top stock gets rel=1, bottom rel=0). DCG uses
    2^rel - 1 gains; IDCG is the ideal ordering.
    """
    d = _prep(df)
    vals = []
    for day, g in d.groupby("date"):
        n = len(g)
        if n < max(k, 5):
            continue
        rel = g["ret"].rank(pct=True).values  # 0..1, higher ret → higher
        order = np.argsort(-g["score"].values, kind="mergesort")
        gains = (2 ** rel[order[:k]] - 1)
        discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
        dcg = float((gains * discounts).sum())
        ideal = np.sort(rel)[::-1][:k]
        idcg = float(((2 ** ideal - 1)
                      * discounts[:len(ideal)]).sum())
        if idcg > 0:
            vals.append(dcg / idcg)
    if not vals:
        return {"error": "no date had enough cross-section"}
    return {"ndcg": round(float(np.mean(vals)), 4),
            "ndcg_std": round(float(np.std(vals)), 4),
            "n_dates": len(vals), "k": k}


def precision_at_k(df: pd.DataFrame, k: int = 10,
                   q: float = 0.8) -> dict[str, Any]:
    """Fraction of top-k scores that land in the top-q% of realized ret."""
    d = _prep(df)
    hits, totals = [], 0
    for day, g in d.groupby("date"):
        n = len(g)
        if n < max(k, 10):
            continue
        kk = min(k, n)
        top_scores = g.nlargest(kk, "score")
        thresh = g["ret"].quantile(q)
        hits.append(float((top_scores["ret"] >= thresh).mean()))
        totals += 1
    if not totals:
        return {"error": "no date had enough cross-section"}
    return {"precision_at_k": round(float(np.mean(hits)), 4),
            "n_dates": totals, "k": k, "quantile": q}


def top_decile_spread(df: pd.DataFrame, q: float = 0.9) -> dict[str, Any]:
    """Mean realized ret of top-score decile minus bottom decile."""
    d = _prep(df)
    spreads = []
    for day, g in d.groupby("date"):
        n = len(g)
        if n < 20:
            continue
        k = max(1, n // 10)
        top = g.nlargest(k, "score")["ret"].mean()
        bot = g.nsmallest(k, "score")["ret"].mean()
        spreads.append(float(top - bot))
    if not spreads:
        return {"error": "no date had >=20 names"}
    return {"top_decile_spread": round(float(np.mean(spreads)), 5),
            "spread_std": round(float(np.std(spreads)), 5),
            "n_dates": len(spreads),
            "t_stat": round(float(np.mean(spreads)
                                  / (np.std(spreads) / np.sqrt(len(spreads)))
                                  ), 3) if np.std(spreads) > 0 else None}


def rank_report(df: pd.DataFrame, *, k: int = 10,
                q: float = 0.8) -> dict[str, Any]:
    """One-call §8.7/§10 ranking report."""
    try:
        d = _prep(df)
    except ValueError as exc:
        return {"error": str(exc)}
    ics = daily_rank_ic(d)
    return {
        "n_rows": int(len(d)),
        "n_dates": int(d["date"].nunique()),
        "n_symbols": int(d["symbol"].nunique()),
        "rank_ic_mean": round(float(ics.mean()), 4) if len(ics) else None,
        "rank_ic_std": round(float(ics.std()), 4) if len(ics) else None,
        "rank_ic_ir": (round(float(ics.mean() / ics.std()), 3)
                       if len(ics) > 1 and ics.std() > 0 else None),
        "ic_positive_share": (round(float((ics > 0).mean()), 4)
                              if len(ics) else None),
        "ndcg": ndcg_at_k(d, k=k),
        "precision_at_k": precision_at_k(d, k=k, q=q),
        "top_decile_spread": top_decile_spread(d),
        "note": ("metrics are per-date cross-sectional; IC IR uses "
                 "daily IC series — the honest ranking yardstick"),
    }


def eval_ensemble_predictions(
    market: str,
    *,
    task: str = "A_rank",
    horizon: str = "20d",
    member: str = "__ensemble__",
    lookback_days: int = 400,
) -> dict[str, Any]:
    """Rank-evaluate PERSISTED ensemble predictions vs realized returns.

    Pulls ``ensemble_predictions`` rows for one (market, task, horizon,
    member), computes each symbol's forward return over the horizon
    from the price store, and runs ``rank_report``. Only dates whose
    forward window has fully elapsed are scored — no lookahead.
    """
    from sqlalchemy import select

    from apex.analysis import prices as price_store
    from apex.db import SessionLocal, init_db
    from apex.models import EnsemblePrediction

    init_db()
    country = "IN" if market.lower() in {"india", "in"} else "US"
    horizon_days = {"5d": 7, "10d": 14, "20d": 28, "60d": 84,
                    "90d": 126, "126d": 176, "252d": 352}.get(
        horizon, 28)
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=horizon_days)

    with SessionLocal() as s:
        rows = s.execute(select(EnsemblePrediction).where(
            EnsemblePrediction.market == country,
            EnsemblePrediction.task == task,
            EnsemblePrediction.horizon == horizon,
            EnsemblePrediction.model_name == member,
            EnsemblePrediction.as_of_date <= cutoff.date(),
        ).order_by(EnsemblePrediction.as_of_date.desc())
            .limit(20000)).scalars().all()
    if not rows:
        return {"error": "no ensemble_predictions for "
                         f"{country}/{task}/{horizon}/{member}"}

    preds = [{"date": r.as_of_date, "symbol": r.symbol,
              "score": r.score if r.score is not None else r.proba}
             for r in rows]
    pdf = pd.DataFrame(preds).dropna(subset=["score"])
    if pdf.empty:
        return {"error": "no usable scores"}

    # forward returns per (date, symbol) — memoize price loads
    cache: dict[str, pd.DataFrame] = {}
    rets = []
    for (day, sym), g in pdf.groupby(["date", "symbol"]):
        d0 = pd.Timestamp(day)
        if sym not in cache:
            df = price_store.load(country, sym)
            if df.empty:
                cache[sym] = pd.DataFrame()
            else:
                df = df.copy()
                df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
                cache[sym] = df.sort_values("date")
        df = cache[sym]
        if df.empty:
            continue
        past = df[df["date"] <= d0]
        fut = df[df["date"] > d0]
        if past.empty or len(fut) < horizon_days:
            continue
        entry = float(past.iloc[-1]["close"])
        exit_px = float(fut.iloc[horizon_days - 1]["close"])
        if entry > 0:
            rets.append({"date": day, "symbol": sym,
                         "score": float(g["score"].iloc[-1]),
                         "ret": exit_px / entry - 1.0})
    if not rets:
        return {"error": "no resolvable forward windows yet"}

    rep = rank_report(pd.DataFrame(rets), k=10)
    rep.update({"market": country, "task": task, "horizon": horizon,
                "member": member, "horizon_days": horizon_days,
                "n_scored": len(rets)})
    return rep


__all__ = ["daily_rank_ic", "ndcg_at_k", "precision_at_k",
           "top_decile_spread", "rank_report",
           "eval_ensemble_predictions"]
