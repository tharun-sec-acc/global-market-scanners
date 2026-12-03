"""Price store — per-symbol daily OHLCV parquet under data/prices/<mkt>/.

Layout: ``<price_dir>/<COUNTRY>/<SYMBOL>.parquet`` with columns
``date, open, high, low, close, volume`` (tz-naive dates, split-adjusted via
yfinance auto_adjust). Workers read/write through these helpers only.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from apex.config import SETTINGS
from apex.logging import get_logger

log = get_logger("apex.analysis.prices")

COLS = ["date", "open", "high", "low", "close", "volume"]


def _safe(symbol: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in symbol)


def path_for(country: str, symbol: str) -> Path:
    return SETTINGS.price_dir / country.upper() / f"{_safe(symbol)}.parquet"


def load(country: str, symbol: str) -> pd.DataFrame:
    p = path_for(country, symbol)
    if not p.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)


def save(country: str, symbol: str, df: pd.DataFrame) -> Path:
    p = path_for(country, symbol)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    for c in COLS:
        if c not in out.columns:
            out[c] = float("nan") if c != "volume" else 0
    out = out[COLS].dropna(subset=["close"])
    tmp = p.with_suffix(".tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(p)
    return p


def append(country: str, symbol: str, new_bars: pd.DataFrame) -> int:
    """Merge new bars into the store, dedupe on date, keep last. Returns rows added."""
    old = load(country, symbol)
    new = new_bars.copy()
    new["date"] = pd.to_datetime(new["date"]).dt.tz_localize(None).dt.normalize()
    combined = pd.concat([old, new], ignore_index=True)
    combined = combined.drop_duplicates("date", keep="last").sort_values("date")
    added = len(combined) - len(old)
    if not combined.empty:
        save(country, symbol, combined)
    return max(added, 0)


def p_exists(country: str, symbol: str) -> bool:
    return path_for(country, symbol).exists()


def freshness(country: str, symbol: str) -> dict[str, Any]:
    df = load(country, symbol)
    if df.empty:
        return {"bars": 0, "last_date": None, "stale_days": None}
    last = df["date"].max().date()
    return {
        "bars": len(df),
        "last_date": str(last),
        "stale_days": (date.today() - last).days,
    }


def fetch_yf(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Download daily bars via yfinance -> normalized frame."""
    import yfinance as yf

    df = yf.download(
        symbol, period=period, interval="1d", auto_adjust=True, progress=False
    )
    if df is None or df.empty:
        return pd.DataFrame(columns=COLS)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns={"Date": "date", "index": "date"})
    df["date"] = pd.to_datetime(df["date"])
    for src, dst in [("Open", "open"), ("High", "high"), ("Low", "low"),
                     ("Close", "close"), ("Volume", "volume")]:
        if src in df.columns and dst not in df.columns:
            df = df.rename(columns={src: dst})
    return df[COLS] if all(c in df.columns for c in COLS) else pd.DataFrame(columns=COLS)


def update_symbol(country: str, yf_symbol: str, lookback_days: int = 400) -> int:
    """Incremental refresh: fetch ~lookback days and merge."""
    import yfinance as yf

    end = date.today()
    start = end - timedelta(days=lookback_days)
    df = yf.download(
        yf_symbol, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
        interval="1d", auto_adjust=True, progress=False,
    )
    if df is None or df.empty:
        return 0
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index().rename(columns={"Date": "date", "index": "date"})
    rename = {"Open": "open", "High": "high", "Low": "low",
              "Close": "close", "Volume": "volume"}
    df = df.rename(columns=rename)
    keep = [c for c in COLS if c in df.columns]
    return append(country, yf_symbol, df[keep])
