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
  exits at |z|<exit.
- ``pairs_backtest``: two-leg engine — rolling PIT hedge refit, z-score
  entries/exits, per-leg-side costs, stop/max-hold exits. Still not a
  borrow/locate model; see its caveat.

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


# ---------------------------------------------------------------------------
# Two-leg pairs backtest
# ---------------------------------------------------------------------------

def _hedge_at(y_log: np.ndarray, x_log: np.ndarray,
              end: int, fit_window: int) -> tuple[float, float] | None:
    """OLS hedge (a, b) on log-prices over the trailing fit_window ending
    at ``end`` (inclusive). Returns None if insufficient data."""
    start = max(0, end - fit_window + 1)
    ly, lx = y_log[start:end + 1], x_log[start:end + 1]
    if len(ly) < 30 or np.var(lx) == 0:
        return None
    b = float(np.cov(lx, ly, ddof=1)[0, 1] / np.var(lx, ddof=1))
    a = float(ly.mean() - b * lx.mean())
    return a, b


def pairs_backtest(
    y: pd.Series,
    x: pd.Series,
    *,
    fit_window: int = 252,
    refit_every: int = 21,
    z_window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    stop_z: float | None = None,
    max_hold: int = 126,
    cost_bps_per_leg_side: float = 5.0,
    initial_capital: float = 100_000.0,
) -> dict[str, Any]:
    """Two-leg mean-reversion backtest on the hedge spread.

    Position +1 = long spread (long y, short x·b), −1 = short spread.
    Spread log-return per bar ≈ dlog y − b·dlog x; P&L applies that to the
    notional. Entries trigger at close on |z|>=entry_z and earn returns
    from the NEXT bar (no lookahead); exits at |z|<=exit_z, stop_z
    (adverse extension beyond entry), or max_hold bars.

    Hedge ratio is refit every ``refit_every`` bars on the trailing
    ``fit_window`` — point-in-time, never full-sample.

    Costs: ``cost_bps_per_leg_side`` charged per leg per side; a round
    trip touches 2 legs × 2 sides = 4 charges on notional.
    """
    df = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    df = df[(df["y"] > 0) & (df["x"] > 0)]
    n = len(df)
    if n < fit_window + z_window + 10:
        return {"error": f"need >={fit_window + z_window + 10} bars, "
                         f"have {n}"}
    dates = df.index
    y_log = np.log(df["y"].values)
    x_log = np.log(df["x"].values)
    dly = np.diff(y_log, prepend=y_log[0])
    dlx = np.diff(x_log, prepend=x_log[0])

    # hedge + spread + z per bar (hedge only refit every refit_every bars)
    a = b = None
    spread = np.full(n, np.nan)
    z = np.full(n, np.nan)
    last_fit_end = -10**9
    z_hist: list[float] = []
    for t in range(n):
        if t - last_fit_end >= refit_every or a is None:
            hb = _hedge_at(y_log, x_log, t, fit_window)
            if hb is not None:
                a, b = hb
                last_fit_end = t
        if a is None or b is None:
            continue
        spread[t] = y_log[t] - a - b * x_log[t]
        z_hist.append(spread[t])
        if len(z_hist) >= z_window:
            arr = np.asarray(z_hist[-z_window:])
            sd = arr.std(ddof=1)
            if sd > 0:
                z[t] = (spread[t] - arr.mean()) / sd

    cost_rt = 4.0 * cost_bps_per_leg_side / 1e4  # round-trip fraction
    pos = 0
    entry_i = entry_z_at = None
    trades: list[dict[str, Any]] = []
    port_rets = np.zeros(n)
    for t in range(1, n):
        # mark-to-market pnl of open position over bar t
        if pos != 0 and b is not None and np.isfinite(spread[t]):
            # spread log-return ≈ dlogy - b·dlogx; scale to simple approx
            sret = dly[t] - b * dlx[t]
            port_rets[t] = pos * sret
        # exits evaluated at close of t (affect t+1 onward)
        zt = z[t]
        if pos != 0 and zt is not None and np.isfinite(zt):
            # pos==1 entered at z<=-entry (long spread): adverse = z falls
            # further negative. pos==-1 entered at z>=+entry: adverse = z
            # rises further positive.
            adverse_stop = (stop_z is not None and
                            ((pos == 1 and zt <= -entry_z_at - stop_z) or
                             (pos == -1 and zt >= entry_z_at + stop_z)))
            timed_out = (t - entry_i) >= max_hold
            if (abs(zt) <= exit_z or adverse_stop or timed_out):
                trades.append({
                    "entry_date": str(dates[entry_i].date()),
                    "exit_date": str(dates[t].date()),
                    "side": "long_spread" if pos == 1 else "short_spread",
                    "entry_z": round(entry_z_at, 2),
                    "exit_z": round(float(zt), 2),
                    "bars_held": int(t - entry_i),
                    "gross_ret": round(float(np.sum(
                        port_rets[entry_i + 1:t + 1])), 6),
                    "exit_reason": ("mean_reversion" if abs(zt) <= exit_z
                                    else "stop" if adverse_stop
                                    else "max_hold"),
                })
                port_rets[t] -= cost_rt  # exit leg costs
                pos = 0
        # entries at close of t
        if pos == 0 and zt is not None and np.isfinite(zt) \
                and abs(zt) >= entry_z and t + 1 < n:
            pos = -1 if zt > 0 else 1
            entry_i = t
            entry_z_at = abs(float(zt))
            port_rets[t] -= cost_rt  # entry leg costs

    equity = (1 + port_rets).cumprod()
    tr = [t2 for t2 in trades]
    wins = [t2 for t2 in tr if t2["gross_ret"] > 0]
    rets = port_rets[port_rets != 0]
    sharpe = (float(rets.mean() / rets.std() * np.sqrt(252))
              if len(rets) > 2 and rets.std() > 0 else None)
    peak = np.maximum.accumulate(equity)
    max_dd = float(((equity - peak) / peak).min()) if len(equity) else 0.0
    return {
        "n_bars": int(n), "n_trades": len(trades),
        "win_rate": round(len(wins) / len(trades), 3) if trades else None,
        "avg_bars_held": round(float(np.mean(
            [t2["bars_held"] for t2 in trades])), 1) if trades else None,
        "total_return": round(float(equity[-1] - 1), 4),
        "sharpe_ann": round(sharpe, 3) if sharpe is not None else None,
        "max_drawdown": round(max_dd, 4),
        "exposure_frac": round(float((port_rets != 0).mean()), 3),
        "cost_bps_per_leg_side": cost_bps_per_leg_side,
        "params": {"fit_window": fit_window, "refit_every": refit_every,
                   "z_window": z_window, "entry_z": entry_z,
                   "exit_z": exit_z, "stop_z": stop_z,
                   "max_hold": max_hold},
        "trades": trades[-50:],
        "caveat": ("in-sample hedge diagnostics; spread stationarity is "
                   "assumed not proven; short leg borrow/locate costs and "
                   "corporate actions are NOT modelled"),
    }
