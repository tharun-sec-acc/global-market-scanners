"""Risk & performance models — pure numpy/pandas, no scipy dependency.

- ``beta_alpha``: OLS of asset returns on benchmark returns → beta, alpha
  (per-period and annualized), R², tracking error, information ratio.
- ``var_cvar``: historical simulation + parametric (normal) VaR/CVaR at a
  given confidence. Parametric uses ``statistics.NormalDist`` — explicitly
  assumes normality, which fat tails violate; both are reported.
- ``performance``: annualized Sharpe/Sortino/Calmar, max drawdown,
  skewness/kurtosis — with the estimation window stated in the output.
- ``correlation``/``covariance`` helpers for portfolio work.

Rules: all functions state their window and assumptions; insufficient data
returns ``{"error": ...}`` rather than a fabricated number.
"""
from __future__ import annotations

import math
import statistics
from typing import Any

import numpy as np
import pandas as pd

PPY = 252.0  # trading days per year (stated, not hidden)


def _clean(r: pd.Series | np.ndarray | list[float]) -> np.ndarray:
    a = np.asarray(r, dtype=float)
    return a[np.isfinite(a)]


def daily_returns(prices: pd.Series | np.ndarray | list[float]) -> np.ndarray:
    """Simple returns from a price series (first NaN dropped)."""
    p = _clean(prices)
    if p.size < 2:
        return np.array([])
    return p[1:] / p[:-1] - 1.0


def beta_alpha(
    asset_returns: pd.Series | np.ndarray | list[float],
    bench_returns: pd.Series | np.ndarray | list[float],
    *,
    periods_per_year: float = PPY,
    rf_per_period: float = 0.0,
) -> dict[str, Any]:
    """CAPM-style regression: r_a = alpha + beta * r_b + eps (per-period).

    ``rf_per_period`` is the per-period risk-free rate; alpha is reported
    both raw and annualized. Tracking error = std of (r_a - beta*r_b).
    """
    a = _clean(asset_returns)
    b = _clean(bench_returns)
    n = min(a.size, b.size)
    if n < 10:
        return {"error": f"need >=10 aligned observations, have {n}"}
    a, b = a[-n:], b[-n:]
    # align by truncation to common tail — caller supplies aligned series
    bm, am = float(b.mean()), float(a.mean())
    var_b = float(((b - bm) ** 2).mean())
    if var_b == 0:
        return {"error": "benchmark variance is zero"}
    cov = float(((a - am) * (b - bm)).mean())
    beta = cov / var_b
    alpha_pp = am - beta * bm - rf_per_period
    resid = a - (alpha_pp + rf_per_period + beta * b)
    te = float(resid.std(ddof=1)) if n > 2 else None
    ir = (float(a.mean() - beta * b.mean() - rf_per_period) / te
          * math.sqrt(periods_per_year)) if te and te > 0 else None
    corr = cov / math.sqrt(var_b * float(((a - am) ** 2).mean()))
    return {
        "beta": round(beta, 4),
        "alpha_per_period": round(alpha_pp, 6),
        "alpha_annualized": round(alpha_pp * periods_per_year, 4),
        "r_squared": round(corr ** 2, 4) if corr == corr else None,
        "tracking_error_ann": round(te * math.sqrt(periods_per_year), 4)
        if te is not None else None,
        "information_ratio": round(ir, 3) if ir is not None else None,
        "n_obs": n,
        "window": f"last {n} aligned periods",
        "caveat": "single-index CAPM; beta is unstable across regimes",
    }


def var_cvar(
    returns: pd.Series | np.ndarray | list[float],
    confidence: float = 0.95,
    *,
    method: str = "both",
    periods_per_year: float = PPY,
) -> dict[str, Any]:
    """Value-at-Risk and Conditional VaR (expected shortfall).

    ``historical``: empirical quantile — distribution-free but window-bound.
    ``parametric``: normal assumption via NormalDist — closed-form but
    understates fat tails; reported for comparison only.
    """
    r = _clean(returns)
    if r.size < 30:
        return {"error": f"need >=30 observations, have {r.size}"}
    out: dict[str, Any] = {"n_obs": int(r.size), "confidence": confidence}
    if method in {"historical", "both"}:
        var_h = -float(np.quantile(r, 1 - confidence))
        tail = r[r <= np.quantile(r, 1 - confidence)]
        cvar_h = -float(tail.mean()) if tail.size else var_h
        out["historical"] = {
            "var_per_period": round(var_h, 5),
            "cvar_per_period": round(cvar_h, 5),
            "var_annualized_scale": round(
                var_h * math.sqrt(periods_per_year), 4),
        }
    if method in {"parametric", "both"}:
        mu, sd = float(r.mean()), float(r.std(ddof=1))
        nd = statistics.NormalDist(0.0, 1.0)  # standard normal for z
        z = nd.inv_cdf(1 - confidence)       # negative z-score
        var_p = -(mu + sd * z)
        # ES = E[-X | X <= q]; for normal: sd*phi(z)/(1-conf) - mu
        phi = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        cvar_p = sd * phi / (1 - confidence) - mu
        out["parametric_normal"] = {
            "var_per_period": round(var_p, 5),
            "cvar_per_period": round(cvar_p, 5),
            "caveat": "normal assumption; fat tails make this optimistic",
        }
    out["window"] = f"last {r.size} periods"
    return out


def performance(
    returns: pd.Series | np.ndarray | list[float],
    *,
    periods_per_year: float = PPY,
    rf_annual: float = 0.0,
    benchmark_returns: pd.Series | np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    """Annualized performance metrics over a return series."""
    r = _clean(returns)
    n = r.size
    if n < 20:
        return {"error": f"need >=20 observations, have {n}"}
    mu_pp, sd_pp = float(r.mean()), float(r.std(ddof=1))
    sd_pp = sd_pp if sd_pp > 1e-12 else 0.0
    rf_pp = rf_annual / periods_per_year
    sharpe = ((mu_pp - rf_pp) / sd_pp * math.sqrt(periods_per_year)
              if sd_pp > 0 else None)
    downside = r[r < rf_pp]
    dsd = float(downside.std(ddof=1)) if downside.size > 1 else 0.0
    sortino = ((mu_pp - rf_pp) / dsd * math.sqrt(periods_per_year)
               if dsd > 0 else None)
    eq = np.cumprod(1 + r)
    total = float(eq[-1] - 1)
    years = n / periods_per_year
    cagr = float((eq[-1]) ** (1 / years) - 1) if years > 0 and eq[-1] > 0 else None
    peak = np.maximum.accumulate(eq)
    maxdd = float((eq / np.where(peak == 0, 1, peak) - 1).min())
    calmar = (cagr / abs(maxdd)) if (cagr is not None and maxdd < 0) else None
    out: dict[str, Any] = {
        "n_obs": n,
        "periods_per_year": periods_per_year,
        "total_return": round(total, 4),
        "cagr": round(cagr, 4) if cagr is not None else None,
        "ann_volatility": round(sd_pp * math.sqrt(periods_per_year), 4),
        "sharpe": round(sharpe, 3) if sharpe is not None else None,
        "sortino": round(sortino, 3) if sortino is not None else None,
        "calmar": round(calmar, 3) if calmar is not None else None,
        "max_drawdown": round(maxdd, 4),
        "skewness": round(float(((r - mu_pp) ** 3).mean()
                              / sd_pp ** 3), 3) if sd_pp > 0 else None,
        "excess_kurtosis": round(float(((r - mu_pp) ** 4).mean()
                                     / sd_pp ** 4) - 3, 3)
        if sd_pp > 0 else None,
        "window": f"last {n} periods",
    }
    if benchmark_returns is not None:
        b = _clean(benchmark_returns)[-n:]
        if b.size == n:
            xs = r - b
            out["mean_excess_per_period"] = round(float(xs.mean()), 6)
            out["tracking_error"] = round(
                float(xs.std(ddof=1)) * math.sqrt(periods_per_year), 4)
    return out


def correlation_matrix(
    returns_df: pd.DataFrame, min_obs: int = 30,
) -> pd.DataFrame:
    """Pairwise Pearson correlation on aligned return columns.

    Columns with fewer than ``min_obs`` non-NaN pairs are masked to NaN —
    short-history pairs must not silently correlate on 5 points.
    """
    return returns_df.corr(min_periods=min_obs)


def covariance_matrix(
    returns_df: pd.DataFrame, min_obs: int = 30,
    shrinkage: float = 0.0,
) -> pd.DataFrame:
    """Sample covariance with optional shrinkage toward diagonal.

    ``shrinkage`` in [0,1] blends toward the diagonal (variance-only) —
    a crude Ledoit-Wolf-style stabiliser for small samples.
    """
    cov = returns_df.cov(min_periods=min_obs)
    if shrinkage and shrinkage > 0:
        diag = np.diag(np.diag(cov.values))
        cov = (1 - shrinkage) * cov + shrinkage * pd.DataFrame(
            diag, index=cov.index, columns=cov.columns)
    return cov
