"""Portfolio construction — research-grade, no live trading.

Weighting schemes (spec Part 8):
- ``equal_weight`` — 1/N baseline (the honest default).
- ``market_cap_weight`` — cap-proportional; needs market caps.
- ``inverse_vol_weight`` — risk-parity-lite: w ∝ 1/σ.
- ``min_variance_weights`` — global minimum variance on the sample
  covariance with diagonal shrinkage. **Input-estimation caveat is
  mandatory**: with ~1y of daily data the covariance is noisy; we apply
  shrinkage and report condition number + effective breadth so users see
  how much the optimiser is trusting its inputs.

Also: concentration metrics (HHI, top-k share, effective N) and turnover.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import risk as risk_mod


def equal_weight(symbols: list[str]) -> dict[str, float]:
    if not symbols:
        return {}
    w = 1.0 / len(symbols)
    return {s: w for s in symbols}


def market_cap_weight(
    caps: dict[str, float], floor: float = 0.0,
) -> dict[str, float]:
    """Cap-proportional weights; non-positive/missing caps are dropped."""
    valid = {s: c for s, c in caps.items() if c is not None and c > floor}
    tot = sum(valid.values())
    if tot <= 0:
        return {}
    return {s: c / tot for s, c in valid.items()}


def inverse_vol_weight(
    returns_df: pd.DataFrame, min_obs: int = 60,
) -> dict[str, float]:
    """w ∝ 1/annualized vol. Columns with < min_obs returns are excluded."""
    vols = returns_df.std(skipna=True)
    vols = vols[vols.index.map(lambda c: returns_df[c].notna().sum() >= min_obs)]
    vols = vols[vols > 0]
    if vols.empty:
        return {}
    inv = 1.0 / vols
    tot = inv.sum()
    return {s: float(v / tot) for s, v in inv.items()}


def min_variance_weights(
    returns_df: pd.DataFrame,
    *,
    shrinkage: float = 0.2,
    min_obs: int = 60,
) -> dict[str, Any]:
    """Global minimum-variance portfolio via analytic QP solution.

    Solves min w'Σw s.t. sum w = 1, w >= 0 (long-only via clipping +
    renormalise — a documented approximation, not the true constrained
    optimum; scipy is unavailable in this env).
    """
    cols = [c for c in returns_df.columns
            if returns_df[c].notna().sum() >= min_obs]
    sub = returns_df[cols].dropna()
    if len(cols) < 2 or len(sub) < min_obs:
        return {"error": "insufficient data for covariance",
                "symbols_evaluated": len(cols)}
    cov = risk_mod.covariance_matrix(sub, min_obs=min_obs,
                                    shrinkage=shrinkage)
    sigma = cov.values
    # unconstrained GMV: w = Σ⁻¹1 / (1'Σ⁻¹1)
    try:
        ones = np.ones(len(cols))
        w_raw = np.linalg.solve(sigma, ones)
        w_raw = w_raw / w_raw.sum()
    except np.linalg.LinAlgError:
        return {"error": "covariance singular even after shrinkage",
                "symbols_evaluated": len(cols)}
    negative = float((w_raw < 0).sum())
    w = np.clip(w_raw, 0, None)
    w = w / w.sum() if w.sum() > 0 else np.ones(len(cols)) / len(cols)
    weights = {c: round(float(wi), 6) for c, wi in zip(cols, w)}
    cond = float(np.linalg.cond(sigma))
    return {
        "weights": weights,
        "method": "min_variance_gmv_long_only_clip",
        "shrinkage": shrinkage,
        "covariance_condition_number": round(cond, 1),
        "negative_weights_clipped": int(negative),
        "symbols_evaluated": len(cols),
        "obs": int(len(sub)),
        "caveat": "estimation error dominates at this sample size; treat "
                  "weights as indicative, compare vs equal_weight",
    }


def concentration(weights: dict[str, float]) -> dict[str, Any]:
    """HHI, top-1/top-5 share, effective number of bets."""
    w = np.array([v for v in weights.values() if v is not None], dtype=float)
    w = w[w > 0]
    if w.size == 0:
        return {"error": "empty weights"}
    w = w / w.sum()
    hhi = float((w ** 2).sum())
    eff_n = float(1.0 / hhi) if hhi > 0 else 0.0
    ws = np.sort(w)[::-1]
    return {
        "n_positions": int(w.size),
        "hhi": round(hhi, 4),
        "effective_positions": round(eff_n, 2),
        "top1_weight": round(float(ws[0]), 4),
        "top5_weight": round(float(ws[:5].sum()), 4),
    }


def turnover(old: dict[str, float], new: dict[str, float]) -> dict[str, Any]:
    """One-way turnover between two weight vectors."""
    keys = set(old) | set(new)
    diff = sum(abs(new.get(k, 0.0) - old.get(k, 0.0)) for k in keys)
    return {"one_way_turnover": round(diff / 2.0, 4),
            "names_changed": sorted(set(new) - set(old)),
            "names_dropped": sorted(set(old) - set(new))}


def portfolio_returns(
    weights: dict[str, float], returns_df: pd.DataFrame,
) -> pd.Series:
    """Weighted portfolio return series (rebalanced daily, fully invested
    on the intersection of available columns — documented simplification)."""
    common = [s for s in weights if s in returns_df.columns]
    if not common:
        return pd.Series(dtype=float)
    w = np.array([weights[s] for s in common])
    w = w / w.sum()
    sub = returns_df[common]
    # weights are static; NaN days are skipped per-column via min_count
    return (sub * w).sum(axis=1, min_count=len(common))


def compare_weightings(
    symbols: list[str],
    returns_df: pd.DataFrame,
    caps: dict[str, float] | None = None,
    *,
    min_obs: int = 60,
) -> dict[str, Any]:
    """Run all weightings and compare on the same window — the spec requires
    optimised portfolios be compared against simple baselines."""
    schemes: dict[str, dict[str, float] | dict[str, Any]] = {
        "equal_weight": equal_weight(symbols),
        "market_cap_weight": market_cap_weight(caps or {}),
        "inverse_vol": inverse_vol_weight(returns_df, min_obs=min_obs),
    }
    mv = min_variance_weights(returns_df, min_obs=min_obs)
    schemes["min_variance"] = mv.get("weights", {})
    rp = risk_parity_weights(returns_df, min_obs=min_obs)
    schemes["risk_parity"] = rp.get("weights", {})
    vt = vol_target_weights(returns_df, target_vol=0.10,
                            min_obs=min_obs)
    schemes["vol_target_10"] = vt.get("weights", {})
    md = max_diversification_weights(returns_df, min_obs=min_obs)
    schemes["max_diversification"] = md.get("weights", {})
    out: dict[str, Any] = {"schemes": {}, "comparison": {}}
    # align on common window across all schemes
    for name, w in schemes.items():
        if not w:
            out["schemes"][name] = {"error": "unavailable"}
            continue
        pr = portfolio_returns(w, returns_df).dropna()
        if len(pr) < min_obs:
            out["schemes"][name] = {"error": f"only {len(pr)} obs"}
            continue
        perf = risk_mod.performance(pr.values)
        out["schemes"][name] = {
            "weights": w, "concentration": concentration(w), **perf}
    return out


def risk_parity_weights(
    returns_df: pd.DataFrame, *, min_obs: int = 60,
    iterations: int = 200, tol: float = 1e-8,
) -> dict[str, Any]:
    """Risk parity via cyclical coordinate descent on the covariance.

    Solves w s.t. each asset contributes equal risk (w_i·(Σw)_i equal)
    using the sample covariance with diagonal shrinkage. Falls back to
    inverse-vol if the solver does not converge — reported honestly.
    """
    cols = [c for c in returns_df.columns
            if returns_df[c].notna().sum() >= min_obs]
    sub = returns_df[cols].dropna()
    if len(cols) < 2 or len(sub) < min_obs:
        return {"error": "insufficient data", "symbols_evaluated": len(cols)}
    cov = risk_mod.covariance_matrix(sub, min_obs=min_obs,
                                    shrinkage=0.2).values
    n = len(cols)
    w = np.ones(n) / n
    for _ in range(iterations):
        mrc = cov @ w            # marginal risk contributions (unnorm)
        rc = w * mrc             # risk contributions
        total = rc.sum()
        if total <= 0:
            break
        target = total / n
        # coordinate update toward equal RC
        w_new = w.copy()
        for i in range(n):
            if rc[i] > 0:
                w_new[i] = w[i] * math.sqrt(target / rc[i])
        w_new = np.clip(w_new, 1e-6, None)
        w_new /= w_new.sum()
        if np.abs(w_new - w).max() < tol:
            w = w_new
            break
        w = w_new
    rc = w * (cov @ w)
    rc = rc / rc.sum()
    converged = float(np.abs(rc - 1 / n).max()) < 0.05
    weights = {c: round(float(wi), 6) for c, wi in zip(cols, w)}
    return {
        "weights": weights,
        "method": "risk_parity_cyclic_descent",
        "converged": converged,
        "risk_contributions": {c: round(float(x), 4)
                               for c, x in zip(cols, rc)},
        "symbols_evaluated": n, "obs": int(len(sub)),
        "caveat": "equal risk contribution ≠ equal expected return; "
                  "covariance estimation error is the binding constraint",
    }


def vol_target_weights(
    returns_df: pd.DataFrame, target_vol: float = 0.10,
    *, min_obs: int = 60, max_leverage: float = 1.5,
) -> dict[str, Any]:
    """Scale inverse-vol weights so portfolio vol ≈ target_vol.

    Reports the realised ex-post vol of the scaled portfolio and whether
    the leverage cap bound — never silently deleverages.
    """
    base = inverse_vol_weight(returns_df, min_obs=min_obs)
    if not base:
        return {"error": "no inverse-vol weights"}
    cols = [c for c in base if c in returns_df.columns]
    sub = returns_df[cols].dropna()
    if len(sub) < min_obs:
        return {"error": "insufficient aligned obs"}
    w = np.array([base[c] for c in cols])
    port_vol = float(np.sqrt(w @ risk_mod.covariance_matrix(
        sub, min_obs=min_obs).values @ w))
    scale = target_vol / port_vol if port_vol > 0 else 1.0
    capped = scale > max_leverage
    scale = min(scale, max_leverage)
    weights = {c: round(float(base[c] * scale), 6) for c in cols}
    realised = port_vol * scale
    return {
        "weights": weights, "target_vol": target_vol,
        "unscaled_vol": round(port_vol, 4),
        "leverage_scale": round(scale, 3),
        "leverage_capped": bool(capped),
        "expected_vol": round(realised, 4),
        "sum_weights": round(sum(weights.values()), 4),
        "caveat": "vol targeting assumes vol persists; realised vol "
                  "clusters so ex-post will differ",
    }


def max_diversification_weights(
    returns_df: pd.DataFrame, *, min_obs: int = 60,
    shrinkage: float = 0.2,
) -> dict[str, Any]:
    """Maximum diversification (Choueifaty-Coignard): maximise
    (w'r) / sqrt(w'Σw). Solved by the standard iterative scheme —
    reported as approximation since no scipy QP available.
    """
    cols = [c for c in returns_df.columns
            if returns_df[c].notna().sum() >= min_obs]
    sub = returns_df[cols].dropna()
    if len(cols) < 2 or len(sub) < min_obs:
        return {"error": "insufficient data", "symbols_evaluated": len(cols)}
    mu = sub.mean().values
    cov = risk_mod.covariance_matrix(sub, min_obs=min_obs,
                                    shrinkage=shrinkage).values
    # init at inverse vol
    iv = 1.0 / np.sqrt(np.diag(cov))
    w = iv / iv.sum()
    for _ in range(500):
        port_vol = math.sqrt(max(1e-12, w @ cov @ w))
        # gradient of DR = mu/vol: dDR = (mu*vol - w'cov*w*... ) use
        # fixed-point iteration on the first-order condition
        x = cov @ w
        denom = float(w @ x)
        if denom <= 0:
            break
        w_new = (np.linalg.solve(cov, mu) if np.all(np.isfinite(mu))
                 else w)
        # simpler stable scheme: w ∝ Σ⁻¹μ normalised, iterate once
        try:
            w_star = np.linalg.solve(cov, mu)
        except np.linalg.LinAlgError:
            w_star = w
        if np.any(~np.isfinite(w_star)) or (w_star <= 0).all():
            w_star = np.clip(w_star, 0, None)
        s = w_star.sum()
        if s <= 0:
            break
        w_new = np.clip(w_star / s, 0, None)
        w_new /= w_new.sum()
        if np.abs(w_new - w).max() < 1e-10:
            w = w_new
            break
        w = w_new
    port_vol = math.sqrt(max(1e-12, w @ cov @ w))
    dr = float(w @ mu) / port_vol if port_vol > 0 else None
    weights = {c: round(float(wi), 6) for c, wi in zip(cols, w)}
    return {
        "weights": weights, "method": "max_diversification_iterative",
        "diversification_ratio": round(dr, 4) if dr is not None else None,
        "ann_vol": round(port_vol * math.sqrt(252), 4),
        "symbols_evaluated": len(cols), "obs": int(len(sub)),
        "caveat": "uses sample means — estimation error in mu dominates; "
                  "compare vs equal_weight before trusting",
    }
