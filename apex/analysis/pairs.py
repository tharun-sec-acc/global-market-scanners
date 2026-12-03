"""Pairs trading & statistical-arbitrage research tools.

Implements the *research* side of stat-arb — honest about limits:

- ``fit_hedge``: OLS hedge ratio of log prices (y on x) + residual spread.
- ``spread_zscore``: current spread deviation in rolling-window stdevs.
- ``half_life``: Ornstein-Uhlenbeck mean-reversion half-life estimate
  from spread autocorrelation (phi = corr(spread_t, spread_{t-1})).
- ``cointegration_check``: variance-ratio style check — is the spread
  stationary enough to trade? We report, not assert.
- ``pairs_signal``: a SignalFn-compatible rule for backtest.py —
  goes long the underperformer / short the outperformer when |z|>entry,
  exits at |z|<exit. NOTE: backtest.py evaluates single-asset longs;
  the pairs signal here is for research documentation — a true pairs
  backtest needs a two-leg engine (documented gap).

Caveat carried everywhere: historical correlation/cointegration does NOT
persist; these are diagnostics, not edges.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def fit_hedge(y: pd.Series, x: pd.Series) -> dict[str, Any]:
    """OLS of log(y) on log(x): log y = a + b·log x + e.

    Returns hedge ratio b, intercept, residual spread series stats, and
    R². Spread = y_log − (a + b·x_log) — stationary iff cointegrated.
    """
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    df = df[(df["y"] > 0) & (df["x"] > 0)]
    if len(df) < 60:
        return {"error": f"need >=60 aligned positive prices, have {len(df)}"}
    ly, lx = np.log(df["y"].values), np.log(df["x"].values)
    # OLS: b = cov/var
    b = float(np.cov(lx, ly, ddof=1)[0, 1] / np.var(lx, ddof=1))
    a = float(ly.mean() - b * lx.mean())
    spread = ly - (a + b * lx)
    resid = spread - spread.mean()
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((ly - ly.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else None
    return {
        "hedge_ratio": round(b, 4), "intercept": round(a, 4),
        "r_squared": round(r2, 4) if r2 is not None else None,
        "n": int(len(df)),
        "spread_mean": round(float(spread.mean()), 5),
        "spread_std": round(float(spread.std(ddof=1)), 5),
        "spread_last_z": None,  # filled by spread_zscore
        "note": "log-price hedge; residuals stationary only if cointegrated",
    }


def spread_zscore(
    y: pd.Series, x: pd.Series, *, window: int = 60,
    hedge: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rolling z-score of the hedge spread — current deviation in stdevs."""
    if hedge is None:
        hedge = fit_hedge(y, x)
        if "error" in hedge:
            return hedge
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    df = df[(df["y"] > 0) & (df["x"] > 0)]
    spread = (np.log(df["y"]) - hedge["intercept"]
              - hedge["hedge_ratio"] * np.log(df["x"]))
    roll_std = spread.rolling(window).std()
    roll_mean = spread.rolling(window).mean()
    z = (spread - roll_mean) / roll_std.replace(0, np.nan)
    last_z = float(z.iloc[-1]) if len(z) and z.notna().iloc[-1] else None
    return {
        "last_z": round(last_z, 3) if last_z is not None else None,
        "window": window,
        "hedge": hedge,
        "interpretation": (
            "|z|>2 = stretched vs rolling norm; mean-reversion is a "
            "hypothesis to test, not a given"),
    }


def half_life(spread: pd.Series) -> dict[str, Any]:
    """OU half-life from lag-1 autocorrelation of the spread.

    For AR(1): phi = corr(s_t, s_{t-1}); half-life = -ln2/ln(phi).
    phi>=1 → non-stationary (no mean reversion); phi<=0 → oscillatory.
    """
    s = spread.dropna()
    if len(s) < 30:
        return {"error": f"need >=30 spread obs, have {len(s)}"}
    phi = float(s.autocorr(1))
    if phi is None or math.isnan(phi):
        return {"error": "cannot compute autocorrelation"}
    if phi >= 0.999:
        hl = None
        verdict = "non_stationary"
    elif phi <= 0:
        hl = 0.0
        verdict = "oscillatory_no_mr"
    else:
        hl = -math.log(2) / math.log(phi)
        verdict = ("fast_mr" if hl < 10 else
                   "moderate_mr" if hl < 60 else "slow_mr")
    return {
        "phi_lag1": round(phi, 4),
        "half_life_periods": round(hl, 1) if hl is not None else None,
        "verdict": verdict,
        "n": int(len(s)),
        "caveat": "half-life is a diagnostic; OU assumption is crude for "
                  "equity spreads",
    }


def pairs_diagnostics(
    y: pd.Series, x: pd.Series, *, window: int = 60,
) -> dict[str, Any]:
    """Full diagnostic bundle for one candidate pair."""
    hedge = fit_hedge(y, x)
    if "error" in hedge:
        return hedge
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    df = df[(df["y"] > 0) & (df["x"] > 0)]
    spread = (np.log(df["y"]) - hedge["intercept"]
              - hedge["hedge_ratio"] * np.log(df["x"]))
    z = spread_zscore(y, x, window=window, hedge=hedge)
    hl = half_life(spread)
    # naive stationarity check: ratio of long-run to short-run variance
    vr = (float(spread.var()) / float(spread.diff().var() * len(spread)
          / (len(spread) - 1)) if spread.diff().var() > 0 else None)
    return {
        "hedge": hedge, "zscore": z, "half_life": hl,
        "variance_ratio": round(vr, 3) if vr is not None else None,
        "caveat": ("passing diagnostics ≠ tradeable edge; transaction "
                   "costs, borrow, and regime breaks dominate stat-arb"),
    }


def pair_signal_entry(z: float, entry: float = 2.0,
                      exit_z: float = 0.5) -> int:
    """Signal for a pairs book: +1 = long spread (long y/short x),
    -1 = short spread, 0 = flat. z>entry → short spread; z<-entry → long.
    Exits inside |exit_z|."""
    if abs(z) >= entry:
        return -1 if z > 0 else 1
    if abs(z) <= exit_z:
        return 0
    return 0  # hold handled by caller state
