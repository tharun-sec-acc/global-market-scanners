"""Stress testing & Monte Carlo — spec Part 3C / Part 8.

- ``historical_stress``: apply real historical drawdown windows (e.g. the
  worst rolling N-day returns observed) to a current portfolio.
- ``monte_carlo``: bootstrap resampling of returns → distribution of
  terminal wealth, VaR/CVaR at horizon, drawdown distribution.
- ``scenario_shock``: apply an instantaneous shock vector to weights and
  reprice (correlation-aware only through the return series used).

Everything reports assumptions and uses the SAME return data — no
fabricated scenarios beyond resampling observed history.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def historical_stress(
    returns_df: pd.DataFrame,
    weights: dict[str, float],
    *,
    window: int = 20,
    n_scenarios: int = 5,
) -> dict[str, Any]:
    """Worst observed rolling ``window``-day portfolio returns.

    Finds the n_scenarios worst rolling windows in the sample and reports
    the portfolio return over each — 'what if today repeats the worst
    historical stretch?'. Honest: only windows that actually occurred.
    """
    common = [s for s in weights if s in returns_df.columns]
    if not common:
        return {"error": "no weight symbols in returns frame"}
    w = np.array([weights[s] for s in common], dtype=float)
    w = w / w.sum()
    sub = returns_df[common]
    port = (sub * w).sum(axis=1, min_count=len(common))
    roll = (1 + port).rolling(window).apply(np.prod, raw=True) - 1
    roll = roll.dropna()
    if roll.empty:
        return {"error": f"need >{window} obs"}
    worst = roll.nsmallest(n_scenarios)
    return {
        "window_days": window,
        "n_scenarios": int(len(worst)),
        "scenarios": [
            {"end_date": str(idx.date()) if hasattr(idx, "date") else str(idx),
             "portfolio_return": round(float(v), 4)}
            for idx, v in worst.items()
        ],
        "worst_case": round(float(worst.min()), 4),
        "caveat": "historical windows only — past worst ≠ future worst; "
                  "correlations can jump in crises",
    }


def monte_carlo(
    returns: np.ndarray | pd.Series | list[float],
    *,
    horizon_days: int = 252,
    n_sims: int = 5000,
    block_len: int = 5,
    seed: int = 42,
    start_value: float = 1.0,
) -> dict[str, Any]:
    """Stationary-block bootstrap Monte Carlo → terminal-wealth
    distribution, VaR/CVaR, max-drawdown distribution.

    Block bootstrap preserves short-range dependence. Each sim resamples
    ``horizon_days`` returns in blocks of ``block_len``.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 60:
        return {"error": f"need >=60 obs, have {n}"}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(horizon_days / block_len))
    terms = np.empty(n_sims)
    maxdds = np.empty(n_sims)
    for i in range(n_sims):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        path = np.concatenate([r[s:s + block_len] for s in starts])[:horizon_days]
        eq = start_value * np.cumprod(1 + path)
        terms[i] = eq[-1]
        peak = np.maximum.accumulate(eq)
        maxdds[i] = float((eq / np.where(peak == 0, 1, peak) - 1).min())
    loss = start_value - terms  # positive = loss vs start
    return {
        "horizon_days": horizon_days, "n_sims": n_sims,
        "block_len": block_len, "seed": seed,
        "terminal_median": round(float(np.median(terms)), 4),
        "terminal_p5": round(float(np.quantile(terms, 0.05)), 4),
        "terminal_p95": round(float(np.quantile(terms, 0.95)), 4),
        "prob_loss": round(float((terms < start_value).mean()), 3),
        "var_95": round(float(np.quantile(loss, 0.95)), 4),
        "cvar_95": round(float(loss[loss >= np.quantile(loss, 0.95)].mean()), 4),
        "maxdd_median": round(float(np.median(maxdds)), 4),
        "maxdd_p95": round(float(np.quantile(maxdds, 0.05)), 4),
        "caveat": "bootstrap resamples history — regime breaks and "
                  "fat-tail events outside the sample are invisible",
    }


def scenario_shock(
    weights: dict[str, float],
    shocks: dict[str, float],
    returns_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Apply an instantaneous return shock per symbol and report the
    portfolio impact — the 'what-if' layer on top of historical stress.

    ``shocks``: {symbol: return} e.g. {"AAPL": -0.20, "MSFT": -0.15}.
    Missing symbols get shock 0. Reports weighted impact and per-name
    contribution.
    """
    w = {s: v for s, v in weights.items() if v}
    tot = sum(w.values())
    if tot <= 0:
        return {"error": "empty weights"}
    w = {s: v / tot for s, v in w.items()}
    impact = 0.0
    contrib = {}
    for s, wt in w.items():
        sh = float(shocks.get(s, 0.0))
        c = wt * sh
        contrib[s] = round(c, 5)
        impact += c
    return {
        "portfolio_impact": round(impact, 5),
        "per_symbol_contribution": contrib,
        "n_shocked": sum(1 for s in w if s in shocks),
        "note": "instantaneous shock only — no path, no vol update, "
                "no correlation shift",
    }
