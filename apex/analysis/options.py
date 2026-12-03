"""Options analytics — Part 34/35.

Dependency-free Black-Scholes + chain analytics over yfinance option
chains (US tickers; India index options via NSE are a documented gap —
yfinance does not serve NSE F&O chains reliably).

Everything here is *theoretical* unless labelled `market`: greeks and IV
are model outputs; OI/volume/PCR are market observations.

- ``bs_price`` / ``bs_greeks``: Black-Scholes-Merton on continuous rates.
- ``implied_vol``: bisection on BS price (bounded, ~60 iterations).
- ``chain_summary``: aggregates a yfinance chain frame → PCR, IV rank /
  percentile (needs an IV history series), max pain (descriptive),
  OI concentration, expiry ladder.
- ``iv_history_rank``: where current ATM IV sits vs its own history.

Caveats carried in every output: IV is model-dependent; max pain is a
descriptive statistic not a forecast; early-exercise premium ignored for
dividend payers (US index/equity caveat documented).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _npdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def bs_price(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "call",
) -> float:
    """Black-Scholes-Merton price. T in years, sigma annualised."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return max(0.0, (S - K) if option_type == "call" else (K - S))
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "call":
        return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)


def bs_greeks(
    S: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "call",
) -> dict[str, float | None]:
    """Delta, gamma, theta (per year), vega (per 1.00 vol), rho."""
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return {"delta": None, "gamma": None, "theta": None,
                "vega": None, "rho": None,
                "note": "degenerate inputs (T<=0 or sigma<=0)"}
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    pdf = _npdf(d1)
    disc = math.exp(-r * T)
    gamma = pdf / (S * sigma * math.sqrt(T))
    vega = S * pdf * math.sqrt(T) / 100.0          # per vol point
    if option_type == "call":
        delta = _ncdf(d1)
        theta = (-(S * pdf * sigma) / (2 * math.sqrt(T))
                 - r * K * disc * _ncdf(d2)) / 365.0
        rho = K * T * disc * _ncdf(d2) / 100.0
    else:
        delta = _ncdf(d1) - 1
        theta = (-(S * pdf * sigma) / (2 * math.sqrt(T))
                 + r * K * disc * _ncdf(-d2)) / 365.0
        rho = -K * T * disc * _ncdf(-d2) / 100.0
    return {
        "delta": round(delta, 4), "gamma": round(gamma, 6),
        "theta": round(theta, 4), "vega": round(vega, 4),
        "rho": round(rho, 4),
        "note": "theoretical BSM — European exercise, continuous rates",
    }


def implied_vol(
    price: float, S: float, K: float, T: float, r: float,
    option_type: str = "call", *, tol: float = 1e-4,
    max_iter: int = 80,
) -> float | None:
    """Bisection IV solver. Returns None if price is outside no-arb
    bounds or no solution converges."""
    if price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return None
    intrinsic = max(0.0, (S - K) if option_type == "call" else (K - S))
    upper = (S if option_type == "call" else K)
    if price < intrinsic - 1e-6 or price > upper + 1e-6:
        return None
    lo, hi = 1e-4, 5.0
    flo = bs_price(S, K, T, r, lo, option_type) - price
    fhi = bs_price(S, K, T, r, hi, option_type) - price
    if flo * fhi > 0:
        return None
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = bs_price(S, K, T, r, mid, option_type) - price
        if abs(fm) < tol or (hi - lo) < 1e-5:
            return round(mid, 4)
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return round(0.5 * (lo + hi), 4)


def _norm_cdf_arr(x: np.ndarray) -> np.ndarray:
    # erf via np: use math.erf vectorised through np.vectorize fallback
    return np.array([_ncdf(float(v)) for v in np.ravel(x)]).reshape(x.shape)


def _num_expiry_days(expiry) -> float | None:
    """Days to expiry from a yfinance expiry string/date. None if past."""
    try:
        exp = pd.Timestamp(expiry)
    except Exception:
        return None
    today = pd.Timestamp.now().normalize()
    days = (exp - today).days
    return float(days) if days > 0 else None


def chain_greeks_and_iv(
    chain: pd.DataFrame,
    spot: float,
    expiry,
    *,
    r: float = 0.045,
    strikes: int = 10,
) -> dict[str, Any]:
    """Compute IV + greeks for the ``strikes`` nearest-ATM options on
    each side of a yfinance chain frame (columns: contractSymbol,
    lastPrice, bid, ask, change, percentChange, volume, openInterest,
    impliedVolatility, inTheMoney, contractSize, currency).

    yfinance already provides impliedVolatility — we use it as the
    primary IV (market/model-consistent) and only fall back to our own
    bisection when it's missing.
    """
    if chain is None or chain.empty or spot <= 0:
        return {"error": "empty chain or invalid spot"}
    df = chain.copy()
    # yfinance chain has 'strike' and 'lastPrice'/'impliedVolatility'
    t_years = (_num_expiry_days(expiry) or 0) / 365.0
    if t_years <= 0:
        return {"error": "expiry missing or in the past"}
    df["strike"] = pd.to_numeric(df.get("strike"), errors="coerce")
    df = df.dropna(subset=["strike"])
    if df.empty:
        return {"error": "no strikes in chain"}
    df["dist"] = (df["strike"] - spot).abs()
    # nearest ATM calls and puts
    calls = df[df.get("contractSymbol", pd.Series(dtype=str))
               .astype(str).str.endswith("C", na=False)
               | df.get("type", pd.Series(dtype=str))
               .astype(str).str.lower().eq("call", na=False)]
    puts = df[~df.index.isin(calls.index)]
    picks = []
    for side, sub in (("call", calls), ("put", puts)):
        if sub.empty:
            continue
        near = sub.nsmallest(strikes, "dist")
        for _, row in near.iterrows():
            K = float(row["strike"])
            price = row.get("lastPrice")
            price = float(price) if price is not None and price == price else None
            yf_iv = row.get("impliedVolatility")
            yf_iv = float(yf_iv) if yf_iv is not None and yf_iv == yf_iv else None
            iv = yf_iv
            iv_source = "yfinance" if iv is not None else None
            if iv is None and price:
                iv = implied_vol(price, spot, K, t_years, r, side)
                iv_source = "bsm_bisection" if iv is not None else None
            greeks = bs_greeks(spot, K, t_years, r,
                               iv if iv else 0.3, side) if iv else None
            picks.append({
                "side": side, "strike": K,
                "last": price,
                "implied_vol": round(iv, 4) if iv else None,
                "iv_source": iv_source,
                "open_interest": row.get("openInterest"),
                "volume": row.get("volume"),
                "greeks": greeks,
            })
    return {
        "spot": spot, "expiry": str(expiry),
        "t_years": round(t_years, 4), "risk_free": r,
        "n_contracts": len(picks), "contracts": picks,
        "caveat": "IV may come from yfinance's model; greeks are BSM "
                  "theoretical — American exercise ignored",
    }


def chain_summary(
    calls: pd.DataFrame, puts: pd.DataFrame, spot: float,
) -> dict[str, Any]:
    """Market-observed chain aggregates: PCR (volume & OI), total OI,
    max pain (descriptive), OI concentration, ATM-strike estimate.

    ``calls``/``puts`` are raw yfinance frames with 'strike',
    'openInterest', 'volume'.
    """
    def _oi_vol(df):
        if df is None or df.empty:
            return 0.0, 0.0
        oi = pd.to_numeric(df.get("openInterest"), errors="coerce").fillna(0)
        vol = pd.to_numeric(df.get("volume"), errors="coerce").fillna(0)
        return float(oi.sum()), float(vol.sum())
    co, cv = _oi_vol(calls)
    po, pv = _oi_vol(puts)
    out: dict[str, Any] = {
        "spot": spot,
        "call_oi": co, "put_oi": po,
        "call_volume": cv, "put_volume": pv,
        "oi_pcr": round(po / co, 3) if co > 0 else None,
        "volume_pcr": round(pv / cv, 3) if cv > 0 else None,
        "total_oi": co + po,
        "caveat": "PCR is positioning context, not a signal; OI is "
                  "end-of-day — intraday changes not visible",
    }
    # max pain: strike minimising aggregate intrinsic paid to holders
    strikes = set()
    for df in (calls, puts):
        if df is not None and not df.empty and "strike" in df:
            strikes.update(pd.to_numeric(df["strike"], errors="coerce")
                           .dropna().tolist())
    if strikes and spot > 0:
        best_k, best_cost = None, None
        for k in sorted(strikes):
            cost = 0.0
            for df, is_call in ((calls, True), (puts, False)):
                if df is None or df.empty or "strike" not in df:
                    continue
                sub = df.copy()
                sub["strike"] = pd.to_numeric(sub["strike"],
                                              errors="coerce")
                sub = sub.dropna(subset=["strike"])
                if sub.empty:
                    continue
                oi = pd.to_numeric(sub.get("openInterest"),
                                   errors="coerce").fillna(0)
                if is_call:
                    payoff = np.maximum(spot - sub["strike"].values, 0)
                else:
                    payoff = np.maximum(sub["strike"].values - spot, 0)
                # writers pay intrinsic at expiry; buyers receive it.
                # max pain = strike where total paid by option holders
                # is minimised — use OI * intrinsic-of-counterparty
                cost += float((oi.values * payoff).sum())
            if best_cost is None or cost < best_cost:
                best_cost, best_k = cost, k
        out["max_pain_strike"] = best_k
        out["max_pain_note"] = ("descriptive statistic — where OI-weighted "
                                "intrinsic payout is minimised; NOT a "
                                "forecast or magnet guarantee")
    return out


def iv_rank(
    current_iv: float | None,
    iv_history: list[float] | np.ndarray | pd.Series,
) -> dict[str, Any]:
    """IV rank & percentile vs own history.

    IV rank = (current − min) / (max − min) * 100 (classic definition).
    IV percentile = fraction of history <= current.
    """
    hist = np.asarray(list(iv_history), dtype=float)
    hist = hist[np.isfinite(hist)]
    if current_iv is None or hist.size < 20:
        return {"error": "need current_iv and >=20 history points"}
    lo, hi = float(hist.min()), float(hist.max())
    rank = (current_iv - lo) / (hi - lo) * 100 if hi > lo else 50.0
    pct = float((hist <= current_iv).mean()) * 100
    return {
        "iv_rank": round(rank, 1), "iv_percentile": round(pct, 1),
        "current_iv": round(current_iv, 4),
        "history_min": round(lo, 4), "history_max": round(hi, 4),
        "n_history": int(hist.size),
        "interpretation": ("low rank/percentile = IV cheap vs own history; "
                           "high = expensive — context for premium selling "
                           "vs buying, not a direction signal"),
    }
