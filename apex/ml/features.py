"""Feature store — reusable per-(symbol, date) feature vectors.

Every feature is causal: computed from bars up to and including the
signal bar only. Features are grouped by family so ablation studies can
drop whole blocks (price/momentum, volatility, volume, fundamentals).

Families (directive §5/§7):
- ``price``    — multi-horizon returns, MA distances, breakout distance,
                 gap behaviour, drawdown-from-high, momentum acceleration,
                 efficiency ratio, reversal, vol-adjusted momentum
- ``vol``      — realized vol (multi-window), ATR%, vol-of-vol,
                 vol contraction, Parkinson/Garman-Klass range estimators,
                 downside deviation, skew/kurtosis, expected shortfall,
                 rolling max drawdown
- ``volume``   — relative volume, dollar-volume, volume trend, Amihud,
                 Chaikin A/D slope, price-volume correlation
- ``tech``     — RSI, MACD histogram, ADX, Bollinger %B, stochastic %K,
                 Donchian position (delegates to analysis/technical.py)
- ``fund``     — fundamentals merged in by the caller (optional block;
                 PIT-correctness is the caller's duty — see pit_panel)

Output contract: ``features_for_symbol(df)`` returns a DataFrame indexed
by bar date with one column per feature (NaN where undefined — never
forward-filled across the warmup boundary silently; consumers dropna).
``build_panel`` stacks symbols into a long frame for ML datasets.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import technical as tech

PRICE_FEATURES = [
    "ret_1d", "ret_5d", "ret_21d", "ret_63d", "ret_126d", "ret_252d",
    "mom_12_1", "dist_sma20", "dist_sma50", "dist_sma200",
    "breakout_52w", "drawdown_52w", "gap_pct", "ma_cross_50_200",
    # §7.1 additions — acceleration, efficiency, reversal, risk-adj momentum
    "mom_accel_21", "price_efficiency_20", "reversal_5d",
    "vol_adj_mom_63",
]
VOL_FEATURES = [
    "rv_5d", "rv_21d", "rv_63d", "atr_pct", "vol_of_vol", "vol_contraction",
    # §7.2 additions — range-based estimators, tails, drawdown
    "parkinson_21", "gk_21", "downside_dev_21", "skew_63", "kurt_63",
    "es_5pct_63", "max_dd_63",
]
VOLUME_FEATURES = [
    "rvol_20d", "dollar_vol_20d", "vol_trend_20d", "amihud_20d",
    # §7.3 additions — accumulation/distribution, price-volume divergence
    "ad_slope_20", "vol_price_corr_20",
]
TECH_FEATURES = [
    # §7.4 — reuses analysis/technical.py implementations
    "rsi_14", "macd_hist_pct", "adx_14", "bb_pct_20",
    "stoch_k_14", "donchian_pos_20",
]
FUND_FEATURES = [
    "pe_ratio", "pb_ratio", "ev_ebitda", "roe", "profit_margin",
    "revenue_growth", "earnings_growth", "debt_equity", "fcf",
    "dividend_yield", "beta",
]
ALL_FEATURES = (PRICE_FEATURES + VOL_FEATURES + VOLUME_FEATURES
                + TECH_FEATURES + FUND_FEATURES)


def _ret(s: pd.Series, n: int) -> pd.Series:
    return s / s.shift(n) - 1.0


def features_for_symbol(
    df: pd.DataFrame,
    *,
    fund: dict[str, Any] | None = None,
    date_col: str = "date",
) -> pd.DataFrame:
    """Feature matrix for one symbol's OHLCV frame (columns incl. date).

    ``fund``: optional fundamentals dict (metric names from
    ``extract_metrics``) — merged as constant columns. Pass a PIT-correct
    snapshot for the bar's date when doing multi-date research.
    """
    out = df.copy()
    if date_col in out.columns:
        out = out.set_index(date_col)
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    close = out["close"].astype(float)
    high, low, vol = out["high"], out["low"], out.get("volume")

    f: dict[str, pd.Series] = {}
    # --- price / momentum ---
    for n, name in [(1, "ret_1d"), (5, "ret_5d"), (21, "ret_21d"),
                    (63, "ret_63d"), (126, "ret_126d"), (252, "ret_252d")]:
        f[name] = _ret(close, n)
    # 12-1 momentum: return from t-252 to t-21 (skip last month)
    f["mom_12_1"] = close.shift(21) / close.shift(252) - 1.0
    for n, name in [(20, "dist_sma20"), (50, "dist_sma50"),
                    (200, "dist_sma200")]:
        sma = tech.sma(close, n)
        f[name] = close / sma - 1.0
    hi252 = close.rolling(252, min_periods=60).max()
    below_high = close / hi252 - 1.0          # <=0: distance under 52w high
    f["breakout_52w"] = below_high
    # worst drawdown experienced over the last 20 bars vs the rolling high
    f["drawdown_52w"] = below_high.rolling(20, min_periods=5).min()
    if "open" in out.columns:
        f["gap_pct"] = out["open"] / close.shift(1) - 1.0
    else:
        f["gap_pct"] = pd.Series(np.nan, index=out.index)
    f["ma_cross_50_200"] = (
        (tech.sma(close, 50) > tech.sma(close, 200)).astype(float)
        .where(tech.sma(close, 200).notna()))
    # momentum acceleration: recent 21d momentum minus prior 21d momentum
    f["mom_accel_21"] = f["ret_21d"] - f["ret_21d"].shift(21)
    # Kaufman efficiency ratio: net move / path length over 20 bars
    path = close.diff().abs().rolling(20, min_periods=10).sum()
    f["price_efficiency_20"] = (
        (close - close.shift(20)).abs() / path.replace(0, np.nan))
    f["reversal_5d"] = -f["ret_5d"]

    # --- volatility ---
    r1 = close.pct_change()
    for n, name in [(5, "rv_5d"), (21, "rv_21d"), (63, "rv_63d")]:
        f[name] = r1.rolling(n, min_periods=max(3, n // 2)).std() \
            * np.sqrt(252)
    atr_s = tech.atr(out, 14)
    f["atr_pct"] = atr_s / close
    f["vol_of_vol"] = f["rv_21d"].rolling(63, min_periods=21).std()
    fast = r1.rolling(10, min_periods=5).std()
    slow = r1.rolling(60, min_periods=20).std()
    f["vol_contraction"] = fast / slow.replace(0, np.nan)
    # Parkinson range vol: sqrt(mean(ln(H/L)^2) / (4 ln 2)), annualized
    hl2 = np.log(high / low.replace(0, np.nan)) ** 2
    f["parkinson_21"] = np.sqrt(
        hl2.rolling(21, min_periods=10).mean() / (4 * np.log(2))
    ) * np.sqrt(252)
    # Garman-Klass: uses OHLC; falls back to close-open proxy when open
    # is absent (honest degradation, still causal)
    if "open" in out.columns:
        co = np.log(close / out["open"].replace(0, np.nan)) ** 2
    else:
        co = r1 ** 2
    gk = (0.5 * hl2 - (2 * np.log(2) - 1) * co)
    f["gk_21"] = np.sqrt(
        gk.rolling(21, min_periods=10).mean().clip(lower=0)
    ) * np.sqrt(252)
    # downside deviation: vol of negative returns only
    f["downside_dev_21"] = (
        r1.clip(upper=0).rolling(21, min_periods=10).std()
        * np.sqrt(252))
    f["skew_63"] = r1.rolling(63, min_periods=30).skew()
    f["kurt_63"] = r1.rolling(63, min_periods=30).kurt()
    # expected shortfall: mean of worst 5% daily returns over 63 bars
    def _es5(x):
        x = x[np.isfinite(x)]
        if x.size < 10:
            return np.nan
        tail = x[x <= np.quantile(x, 0.05)]
        return tail.mean() if tail.size else np.nan
    f["es_5pct_63"] = r1.rolling(63, min_periods=40).apply(
        _es5, raw=True) * np.sqrt(252)
    # max drawdown experienced within trailing 63 bars
    roll_max = close.rolling(63, min_periods=20).max()
    f["max_dd_63"] = (close / roll_max - 1.0).rolling(
        63, min_periods=20).min()
    # vol-adjusted momentum needs rv_63d — lives here, not in price block
    f["vol_adj_mom_63"] = f["ret_63d"] / f["rv_63d"].replace(0, np.nan)

    # --- volume ---
    if vol is not None and not vol.isna().all():
        v = vol.astype(float).replace(0, np.nan)
        vma = v.rolling(20, min_periods=10).mean()
        f["rvol_20d"] = v / vma
        f["dollar_vol_20d"] = (close * v).rolling(20, min_periods=10).mean()
        f["vol_trend_20d"] = vma / vma.shift(20) - 1.0
        # Amihud illiquidity: |ret| / dollar volume, 20d mean
        illiq = r1.abs() / (close * v).replace(0, np.nan)
        f["amihud_20d"] = illiq.rolling(20, min_periods=10).mean()
        # Chaikin A/D line slope over 20 bars, normalized by dollar vol
        hl_range = (high - low).replace(0, np.nan)
        mfv = ((close - low) - (high - close)) / hl_range * v
        ad = mfv.fillna(0).cumsum()
        dv_sum = (close * v).rolling(20, min_periods=10).sum()
        f["ad_slope_20"] = ad.diff(20) / dv_sum.replace(0, np.nan)
        # price-volume divergence: corr(daily ret, volume change, 20d)
        f["vol_price_corr_20"] = r1.rolling(20, min_periods=10).corr(
            v.pct_change())
    else:
        for name in VOLUME_FEATURES:
            f[name] = pd.Series(np.nan, index=out.index)

    # --- technical (reuses analysis/technical.py — single implementation)
    f["rsi_14"] = tech.rsi(close, 14) / 100.0
    _ml, _ms, _mh = tech.macd(close)
    f["macd_hist_pct"] = _mh / close.replace(0, np.nan)
    f["adx_14"] = tech.adx(out.assign(close=close), 14) / 100.0
    _mid, _up_b, _lo_b = tech.bollinger(close, 20)
    bb_rng = (_up_b - _lo_b).replace(0, np.nan)
    f["bb_pct_20"] = (close - _lo_b) / bb_rng
    f["stoch_k_14"] = tech.stochastic(out, 14) / 100.0
    _dc_hi, _dc_lo = tech.donchian(out, 20)
    dc_rng = (_dc_hi - _dc_lo).replace(0, np.nan)
    f["donchian_pos_20"] = (close - _dc_lo) / dc_rng

    feat = pd.DataFrame(f, index=out.index)
    fund = fund or {}
    for k in FUND_FEATURES:
        feat[k] = fund.get(k)
    return feat[ALL_FEATURES]


def build_panel(
    frames: dict[str, pd.DataFrame],
    *,
    fund_by_symbol: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Stack per-symbol feature frames into one long DataFrame.

    Columns: ``date, symbol`` + ALL_FEATURES. Rows with all-NaN feature
    blocks are kept — consumers choose the feature subset and dropna.
    """
    parts = []
    for sym, df in frames.items():
        feat = features_for_symbol(df, fund=(fund_by_symbol or {}).get(sym))
        feat["symbol"] = sym
        feat["date"] = feat.index
        parts.append(feat.reset_index(drop=True))
    if not parts:
        return pd.DataFrame(columns=["date", "symbol"] + ALL_FEATURES)
    panel = pd.concat(parts, ignore_index=True)
    return panel[["date", "symbol"] + ALL_FEATURES]


def feature_coverage(panel: pd.DataFrame) -> dict[str, Any]:
    """Per-feature non-null rate — honest view of what the store yields."""
    return {
        "n_rows": int(len(panel)),
        "n_symbols": int(panel["symbol"].nunique()) if "symbol" in panel
        else 0,
        "coverage": {c: round(float(panel[c].notna().mean()), 3)
                     for c in ALL_FEATURES if c in panel.columns},
    }


__all__ = [
    "ALL_FEATURES", "PRICE_FEATURES", "VOL_FEATURES", "VOLUME_FEATURES",
    "TECH_FEATURES", "FUND_FEATURES", "features_for_symbol", "build_panel",
    "feature_coverage",
]
