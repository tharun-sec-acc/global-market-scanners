"""Prediction ledger — record point-in-time predictions, evaluate at horizon.

Rules enforced here:
- A prediction stores everything knowable at creation time (features, signal,
  regime, assumptions, invalidation). Outcomes are written once, later.
- Evaluation uses only prices AFTER resolve_by (causal).
- Horizons map to trading days; resolution uses the price store's calendar.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select

from apex.analysis import prices as price_store
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import (
    Prediction,
    PredictionOutcome,
    PredictionStatus,
    Security,
)

log = get_logger("apex.predictions.ledger")

HORIZON_DAYS = {
    "1d": 1,
    "5d": 5,
    "10-20d": 15,
    "30-60d": 45,
    "90-120d": 105,
    "long": 252,
}

BENCHMARK = {"IN": "^NSEI", "US": "SPY"}


def create_prediction(
    security_id: str,
    model_name: str,
    horizon: str,
    *,
    features: dict[str, Any] | None = None,
    signal: dict[str, Any] | None = None,
    regime: str | None = None,
    expected_return: float | None = None,
    probability: float | None = None,
    uncertainty: float | None = None,
    entry_assumptions: dict[str, Any] | None = None,
    invalidation: dict[str, Any] | None = None,
    model_version: str = "v1",
    as_of: date | None = None,
) -> Prediction:
    as_of = as_of or date.today()
    days = HORIZON_DAYS.get(horizon, 45)
    with SessionLocal() as s:
        p = Prediction(
            security_id=security_id,
            model_name=model_name,
            model_version=model_version,
            horizon=horizon,
            created_at=pd.Timestamp.now().to_pydatetime(),
            resolve_by=as_of + timedelta(days=days * 7 // 5 + 7),  # ~trading days
            features=features or {},
            signal=signal or {},
            regime=regime,
            expected_return=expected_return,
            probability=probability,
            uncertainty=uncertainty,
            entry_assumptions=entry_assumptions or {},
            invalidation=invalidation or {},
            status=PredictionStatus.PENDING,
        )
        s.add(p)
        s.commit()
        return p


def _forward_return(country: str, yf_symbol: str, entry_date, exit_date) -> float | None:
    df = price_store.load(country, yf_symbol)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    entry = df[df["date"] >= pd.Timestamp(entry_date)]
    if entry.empty:
        return None
    e_price = float(entry["close"].iloc[0])
    window = df[df["date"] <= pd.Timestamp(exit_date)]
    if window.empty or e_price == 0:
        return None
    x_price = float(window["close"].iloc[-1])
    return x_price / e_price - 1


def _benchmark_return(country: str, entry_date, exit_date) -> float | None:
    bench = BENCHMARK.get(country, "SPY")
    df = price_store.load(country, bench)
    if df.empty:
        df = price_store.fetch_yf(bench, period="2y")
        if df.empty:
            return None
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    entry = df[df["date"] >= pd.Timestamp(entry_date)]
    if entry.empty:
        return None
    e_price = float(entry["close"].iloc[0])
    window = df[df["date"] <= pd.Timestamp(exit_date)]
    if window.empty or e_price == 0:
        return None
    return float(window["close"].iloc[-1]) / e_price - 1


def resolve_due(as_of: date | None = None) -> dict[str, int]:
    """Evaluate all pending predictions whose resolve_by <= as_of."""
    as_of = as_of or date.today()
    stats = {"evaluated": 0, "void": 0, "pending": 0}
    with SessionLocal() as s:
        preds = s.execute(
            select(Prediction, Security)
            .join(Security, Prediction.security_id == Security.security_id)
            .where(Prediction.status == PredictionStatus.PENDING)
            .where(Prediction.resolve_by <= as_of)
        ).all()
        for pred, sec in preds:
            entry_date = pred.created_at.date()
            actual = _forward_return(
                sec.country, sec.yf_symbol, entry_date, pred.resolve_by
            )
            if actual is None:
                pred.status = PredictionStatus.VOID
                stats["void"] += 1
                continue
            bench = _benchmark_return(sec.country, entry_date, pred.resolve_by)
            excess = (actual - bench) if bench is not None else None
            # "hit" = direction matched expectation sign
            hit = None
            if pred.expected_return is not None:
                hit = (actual > 0) == (pred.expected_return > 0)
            elif pred.probability is not None:
                hit = bool(pred.probability >= 0.5) == (actual > 0)
            s.add(
                PredictionOutcome(
                    prediction_id=pred.prediction_id,
                    actual_return=actual,
                    benchmark_return=bench,
                    excess_return=excess,
                    hit=hit,
                )
            )
            pred.status = PredictionStatus.EVALUATED
            stats["evaluated"] += 1
        s.commit()
    return stats


def ledger_metrics(market: str | None = None) -> dict[str, Any]:
    """Aggregate metrics over evaluated predictions."""
    with SessionLocal() as s:
        q = (
            select(Prediction, PredictionOutcome, Security)
            .join(PredictionOutcome, Prediction.prediction_id == PredictionOutcome.prediction_id)
            .join(Security, Prediction.security_id == Security.security_id)
            .where(Prediction.status == PredictionStatus.EVALUATED)
        )
        if market:
            q = q.where(Security.country == market)
        rows = s.execute(q).all()
    if not rows:
        return {"n": 0}
    rets = np.array([o.actual_return for _, o, _ in rows if o.actual_return is not None])
    xs = np.array([o.excess_return for _, o, _ in rows if o.excess_return is not None])
    hits = [o.hit for _, o, _ in rows if o.hit is not None]
    probs = np.array([p.probability for p, _, _ in rows if p.probability is not None])
    outcomes = np.array([1.0 if o.actual_return > 0 else 0.0
                         for _, o, _ in rows if o.actual_return is not None])

    metrics: dict[str, Any] = {
        "n": len(rows),
        "mean_return": float(rets.mean()) if rets.size else None,
        "median_return": float(np.median(rets)) if rets.size else None,
        "win_rate": float(np.mean(outcomes)) if outcomes.size else None,
        "mean_excess": float(xs.mean()) if xs.size else None,
        "hit_rate": float(np.mean(hits)) if hits else None,
    }
    if probs.size and outcomes.size == probs.size:
        metrics["brier_score"] = float(np.mean((probs - outcomes) ** 2))
        metrics["log_loss"] = float(
            -np.mean(outcomes * np.log(np.clip(probs, 1e-6, 1))
                     + (1 - outcomes) * np.log(np.clip(1 - probs, 1e-6, 1)))
        )
        # rank correlation between probability and outcome
        if probs.std() > 0 and outcomes.std() > 0:
            metrics["rank_corr"] = float(np.corrcoef(probs, outcomes)[0, 1])
    return metrics
