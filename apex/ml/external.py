"""External feature families — macro, positioning, news-attention.

These are the §4 feature families that don't come from OHLCV:

- ``macro_*``   — market-level series (FRED yields/VIX/FX, CFTC spec
  positioning) asof-joined onto each bar date. Same value for every
  symbol on a date — they condition the cross-section, they don't
  rank it.
- ``news_*``    — per-(symbol,date) counts of NewsItem mentions in the
  trailing window. Symbol matching is substring-on-title (honest:
  short tickers like 'A' will over-match — callers should gate on
  symbol length >= 3 for US, >= 4 for IN or accept the noise).

Point-in-time contract: every series is asof-joined (ffill up to the
bar date) — a 2024 bar never sees a 2025 macro print. Annual series
(World Bank) use fiscal-year-asof join. Missing → NaN → median-imputed
downstream like every other feature.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.logging import get_logger

log = get_logger("apex.ml.external")

EXTERNAL_FEATURES = [
    # macro block (market-level)
    "fred_vix", "fred_dgs10", "fred_usdinr", "fred_unrate",
    "fred_cpi_yoy", "cftc_spec_net_norm",
    # news-attention block (per symbol)
    "news_mentions_7d", "news_mentions_30d",
]

# FRED series → feature column. Only series already wired in
# connectors.macro.SERIES are used (no new network deps at import).
_FRED_MAP = {
    "US": {"us_vix": "fred_vix", "us_10y_yield": "fred_dgs10",
           "usd_broad_index": "fred_usdinr",
           "us_unemployment": "fred_unrate", "us_cpi": "fred_cpi"},
    "IN": {"usd_inr": "fred_usdinr", "india_cpi": "fred_cpi_in",
           "india_repo": "fred_repo_in"},
}

_CFTC_CODES = {"US": ["NASDAQ MINI", "S&P 500 STOCK", "U.S. DOLLAR",
                      "EURO FX", "JAPANESE YEN"],
               "IN": ["JAPANESE YEN", "EURO FX", "U.S. DOLLAR"]}


def _market_key(market: str) -> str:
    return "IN" if market.lower() in {"india", "in", "IN"} else "US"


def _fred_panel(country: str) -> pd.DataFrame:
    """FRED series → date-indexed frame (cached per process)."""
    from apex.connectors import macro as macro_conn

    frames = []
    for label, feat in _FRED_MAP[country].items():
        res = macro_conn.fred_series(
            next(sid for sid, lab in macro_conn.SERIES[country].items()
                 if lab == label), market=country)
        if not res.ok or not res.data:
            continue
        df = pd.DataFrame(res.data)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")["value"].astype(float)
        df.name = feat
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1).sort_index()
    # CPI level → YoY change (more stationary, more predictive)
    for c in list(out.columns):
        if "cpi" in c:
            out[c + "_yoy"] = out[c].pct_change(12) * 100
    return out


def _cftc_panel(country: str) -> pd.DataFrame:
    """CFTC spec-net positioning → date-indexed frame (weekly)."""
    from apex.connectors import altdata

    frames = []
    for code in _CFTC_CODES.get(country, []):
        res = altdata.cftc_cot_market(code, n_weeks=104)
        if not res.ok or not res.data:
            continue
        df = pd.DataFrame(res.data)
        df["date"] = pd.to_datetime(df["report_date"])
        df = df.set_index("date").sort_index()
        spec = df["spec_net"].astype(float)
        # normalize by open interest → bounded positioning ratio
        oi = df["open_interest"].astype(float).replace(0, np.nan)
        frames.append((spec / oi).rename(f"cftc_{code[:12]}"))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1)


def _news_panel(symbols: list[str], index: pd.DatetimeIndex,
                country: str) -> pd.DataFrame:
    """Per-(date,symbol) trailing mention counts from NewsItem.

    Counts published_at within trailing 7/30 calendar days of each bar
    date, matched by symbol substring in title. Long-format output
    indexed like the feature panel.
    """
    try:
        from sqlalchemy import func, select

        from apex.db import SessionLocal
        from apex.models import NewsItem
    except Exception:  # noqa: BLE001
        return pd.DataFrame()

    syms = [s for s in symbols if len(s) >= 3]
    if not syms:
        return pd.DataFrame()
    try:
        with SessionLocal() as s:
            rows = s.execute(select(
                NewsItem.published_at, NewsItem.title).where(
                NewsItem.published_at.isnot(None))).all()
    except Exception as exc:  # noqa: BLE001
        log.warning("news_panel_db_failed", error=str(exc)[:120])
        return pd.DataFrame()
    if not rows:
        return pd.DataFrame()

    pub = pd.DataFrame(rows, columns=["published_at", "title"])
    pub["published_at"] = pd.to_datetime(pub["published_at"]) \
        .dt.tz_localize(None)
    pub = pub.dropna(subset=["published_at"])

    idx = pd.DatetimeIndex(index)
    out_rows = []
    # precompute per-symbol mention timestamps once
    sym_dates: dict[str, pd.DatetimeIndex] = {}
    titles = pub["title"].fillna("").str.upper()
    for sym in syms:
        mask = titles.str.contains(sym.upper(), regex=False)
        if mask.any():
            sym_dates[sym] = pd.DatetimeIndex(
                pub.loc[mask, "published_at"])
    if not sym_dates:
        return pd.DataFrame()

    # for each bar date count mentions in trailing windows — vectorized
    # per symbol via searchsorted on sorted mention dates
    for sym, dates in sym_dates.items():
        dates = dates.sort_values()
        pos7 = np.searchsorted(dates.values,
                               idx.values - np.timedelta64(7, "D"),
                               side="left")
        pos30 = np.searchsorted(dates.values,
                                idx.values - np.timedelta64(30, "D"),
                                side="left")
        pos_now = np.searchsorted(dates.values, idx.values,
                                  side="right")
        out_rows.append(pd.DataFrame({
            "date": idx, "symbol": sym,
            "news_mentions_7d": pos_now - pos7,
            "news_mentions_30d": pos_now - pos30,
        }))
    if not out_rows:
        return pd.DataFrame()
    return pd.concat(out_rows, ignore_index=True)


def attach_external(
    X: pd.DataFrame,
    market: str,
    *,
    include_news: bool = True,
    include_macro: bool = True,
    include_cftc: bool = True,
) -> pd.DataFrame:
    """Attach EXTERNAL_FEATURES columns to a dataset X frame.

    ``X`` must contain ``date`` and ``symbol`` columns (the reset_index
    form build_dataset returns). All joins are asof/point-in-time.
    Missing data leaves NaN — the caller's median-impute handles it.
    """
    country = _market_key(market)
    X = X.copy()
    X["date"] = pd.to_datetime(X["date"]).dt.tz_localize(None) \
        .dt.normalize()

    # ---- market-level macro (same for all symbols per date) ----------
    if include_macro or include_cftc:
        parts = []
        if include_macro:
            fred = _fred_panel(country)
            if not fred.empty:
                parts.append(fred)
        if include_cftc:
            cftc = _cftc_panel(country)
            if not cftc.empty:
                # collapse multi-market positioning to one net ratio
                cftc["cftc_spec_net_norm"] = cftc.mean(axis=1)
                parts.append(cftc[["cftc_spec_net_norm"]])
        if parts:
            macro = pd.concat(parts, axis=1).sort_index()
            macro = macro[~macro.index.duplicated(keep="last")]
            macro = macro.sort_index().ffill()
            # asof join: each bar date gets latest macro obs <= date
            X = X.sort_values("date")
            merged = pd.merge_asof(
                X, macro.reset_index().rename(columns={"index": "date"}),
                on="date", direction="backward")
            X = merged

    # ---- per-symbol news attention -----------------------------------
    if include_news:
        symbols = sorted(X["symbol"].unique())
        idx = pd.DatetimeIndex(sorted(X["date"].unique()))
        news = _news_panel(symbols, idx, country)
        if not news.empty:
            X = X.merge(news, on=["date", "symbol"], how="left")

    for c in EXTERNAL_FEATURES:
        if c not in X.columns:
            X[c] = np.nan
    return X


__all__ = ["EXTERNAL_FEATURES", "attach_external"]
