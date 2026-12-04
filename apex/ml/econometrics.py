"""Econometric diagnostics — honest statistical tests as features.

These are the §3 statistical models that are cheap, real, and useful
as *features* (not standalone predictors): stationarity, memory,
mean-reversion speed. Every function takes a price/return series and
returns a dict — failures return {"error": ...}, never raise.

- ``hurst``        — rescaled-range H exponent (0.5=random walk)
- ``adf_test``     — Augmented Dickey-Fuller stationarity
- ``kpss_test``    — KPSS stationarity (null = stationary)
- ``ou_halflife``  — Ornstein-Uhlenbeck mean-reversion half-life
- ``ljung_box``    — residual autocorrelation portmanteau
- ``pp_test``      — Phillips-Perron (via arch if present, else skip)
- ``hurst_panel``  — per-symbol Hurst for a close panel → DataFrame
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _series(x) -> pd.Series:
    s = pd.Series(np.asarray(x, dtype=float)).dropna()
    return s


def hurst(x, *, min_lag: int = 8) -> dict[str, Any]:
    """Rescaled-range (R/S) Hurst exponent estimate.

    H≈0.5 random walk, >0.5 trending/persistent, <0.5 mean-reverting.
    Uses log-spaced window sizes; honest about its crudeness (biased
    on short series — we require >= 256 points).
    """
    s = _series(x)
    if len(s) < 256:
        return {"error": f"need >=256 points, have {len(s)}"}
    s = s - s.mean()
    # cumulative deviation series
    z = s.cumsum()
    n = len(z)
    # window sizes ~ powers of 2 from 16 to n/2
    sizes = [k for k in (16, 32, 64, 128, 256) if k <= n // 2]
    if len(sizes) < 3:
        return {"error": "series too short for R/S"}
    rs_vals = []
    for w in sizes:
        rs = []
        for i in range(0, n - w + 1, w):
            seg = z[i:i + w]
            r = seg.max() - seg.min()
            # rescale by segment std of the *original* series chunk
            std = s.iloc[i:i + w].std()
            if std > 0:
                rs.append(r / std)
        if rs:
            rs_vals.append((np.log(w), np.log(np.mean(rs))))
    if len(rs_vals) < 3:
        return {"error": "insufficient R/S windows"}
    xs = np.array([a for a, _ in rs_vals])
    ys = np.array([b for _, b in rs_vals])
    slope = float(np.polyfit(xs, ys, 1)[0])
    return {"hurst": round(slope, 4), "n": int(n),
            "interpretation": ("persistent/trending" if slope > 0.55
                               else "mean-reverting" if slope < 0.45
                               else "random-walk-ish")}


def adf_test(x, *, maxlag: int | None = None,
             regression: str = "c") -> dict[str, Any]:
    """Augmented Dickey-Fuller — H0: unit root (non-stationary)."""
    s = _series(x)
    if len(s) < 50:
        return {"error": f"need >=50 points, have {len(s)}"}
    try:
        from statsmodels.tsa.stattools import adfuller
        res = adfuller(s, maxlag=maxlag, regression=regression,
                       autolag="AIC" if maxlag is None else None,
                       result_object=False)
        return {"adf_stat": round(float(res[0]), 4),
                "pvalue": round(float(res[1]), 4),
                "usedlag": int(res[2]),
                "n": int(len(s)),
                "stationary_5pct": bool(res[1] < 0.05),
                "note": "H0=unit root; reject → stationary"}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:200]}


def kpss_test(x, *, regression: str = "c",
              nlags: str = "auto") -> dict[str, Any]:
    """KPSS — H0: stationary (opposite null of ADF; run both)."""
    s = _series(x)
    if len(s) < 50:
        return {"error": f"need >=50 points, have {len(s)}"}
    try:
        from statsmodels.tsa.stattools import kpss
        with np.errstate(all="ignore"):
            try:
                res = kpss(s, regression=regression, nlags=nlags,
                           result_object=True)
                stat, pval = res.statistic, res.pvalue
                crit = res.critical_values
            except TypeError:  # older statsmodels
                stat, pval, _lags, crit = kpss(
                    s, regression=regression, nlags=nlags)
        return {"kpss_stat": round(float(stat), 4),
                "pvalue": round(float(pval), 4),
                "critical_5pct": round(float(crit.get("5%", np.nan)), 4)
                if isinstance(crit, dict) else None,
                "n": int(len(s)),
                "stationary_5pct": bool(stat < float(
                    crit.get("5%", np.inf)) if isinstance(crit, dict)
                    else pval > 0.05),
                "note": "H0=stationary; reject → non-stationary"}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:200]}


def ou_halflife(x) -> dict[str, Any]:
    """Ornstein-Uhlenbeck mean-reversion half-life (in bars).

    Fits dx = a + b*x*dt + eps; half-life = -ln(2)/b when b<0.
    Large half-life → weak mean reversion (trend-like); small → fast.
    """
    s = _series(x)
    if len(s) < 100:
        return {"error": f"need >=100 points, have {len(s)}"}
    try:
        y = s.diff().dropna()
        xlag = s.shift(1).dropna()
        common = y.index.intersection(xlag.index)
        y, xlag = y.loc[common], xlag.loc[common]
        X = np.column_stack([np.ones(len(xlag)), xlag.values])
        beta, *_ = np.linalg.lstsq(X, y.values, rcond=None)
        b = float(beta[1])
        if b >= 0:
            return {"b": round(b, 6), "halflife_bars": None,
                    "interpretation": "no mean reversion (b>=0)"}
        hl = float(-np.log(2) / b)
        return {"b": round(b, 6), "a": round(float(beta[0]), 6),
                "halflife_bars": round(hl, 2),
                "halflife_days": round(hl, 2),
                "interpretation": ("fast mean-reversion" if hl < 10
                                   else "slow mean-reversion"
                                   if hl < 60 else "weak/trend")}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:200]}


def ljung_box(x, lags: int = 10) -> dict[str, Any]:
    """Ljung-Box portmanteau — H0: no autocorrelation in residuals."""
    s = _series(x).diff().dropna()
    if len(s) < lags + 10:
        return {"error": "too few points"}
    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox
        res = acorr_ljungbox(s, lags=[lags], return_df=True)
        row = res.iloc[0]
        return {"lb_stat": round(float(row["lb_stat"]), 4),
                "pvalue": round(float(row["lb_pvalue"]), 4),
                "lags": int(lags),
                "autocorrelated_5pct": bool(row["lb_pvalue"] < 0.05)}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:200]}


def hurst_panel(close_panel: pd.DataFrame, *,
                min_bars: int = 256) -> pd.DataFrame:
    """Per-symbol trailing Hurst — last value per column.

    For a wide close panel (dates × symbols), computes Hurst on each
    symbol's full history. Returns one row: symbol → H.
    """
    out = {}
    for sym in close_panel.columns:
        r = hurst(close_panel[sym].dropna().values)
        if "hurst" in r:
            out[sym] = r["hurst"]
    return pd.DataFrame([out]).T.rename(columns={0: "hurst"})


def diagnose_series(x) -> dict[str, Any]:
    """One-call battery — stationarity, memory, mean-reversion."""
    return {
        "hurst": hurst(x),
        "adf": adf_test(x),
        "kpss": kpss_test(x),
        "ou_halflife": ou_halflife(x),
        "ljung_box": ljung_box(x),
    }


__all__ = ["hurst", "adf_test", "kpss_test", "ou_halflife",
           "ljung_box", "hurst_panel", "diagnose_series"]
