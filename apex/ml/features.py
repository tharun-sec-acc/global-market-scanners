"""Feature store — reusable per-(symbol, date) feature vectors.

Every feature is causal: computed from bars up to and including the
signal bar only. Features are grouped by family so ablation studies can
drop whole blocks (price/momentum, volatility, volume, fundamentals).

Families (directive §5):
- ``price``    — multi-horizon returns, MA distances, breakout distance,
                 gap behaviour, drawdown-from-high
- ``vol``      — realized vol (multi-window), ATR%, vol-of-vol,
                 vol contraction ratio
- ``volume``   — relative volume, dollar-volume, volume trend, Amihud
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
]
VOL_FEATURES = [
    "rv_5d", "rv_21d", "rv_63d", "atr_pct", "vol_of_vol", "vol_contraction",
]
VOLUME_FEATURES = [
    "rvol_20d", "dollar_vol_20d", "vol_trend_20d", "amihud_20d",
]
FUND_FEATURES = [
    "pe_ratio", "pb_ratio", "ev_ebitda", "roe", "profit_margin",
    "revenue_growth", "earnings_growth", "debt_equity", "fcf",
    "dividend_yield", "beta",
]
ALL_FEATURES = PRICE_FEATURES + VOL_FEATURES + VOLUME_FEATURES + FUND_FEATURES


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
    else:
        for name in VOLUME_FEATURES:
            f[name] = pd.Series(np.nan, index=out.index)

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
    "FUND_FEATURES", "features_for_symbol", "build_panel",
    "feature_coverage",
]
