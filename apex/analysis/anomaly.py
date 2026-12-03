"""Unusual-activity detection — volume/delivery/price anomalies.

Scans the parquet price store for:
- relative-volume spikes (RVOL > threshold)
- abnormal single-day moves (|ret| > k * ATR%)
- 52-week-high breakouts
- volume z-score extremes
- OBV/price divergence (price up, OBV down over N bars)

All detections are *observations*, not intent claims — spec §9 rule:
never infer institutional intent from volume/OI alone. Each flag carries
its computation so the dashboard can explain it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import prices as price_store
from apex.analysis.technical import add_indicators
from apex.config import SETTINGS
from apex.logging import get_logger

log = get_logger("apex.analysis.anomaly")

RVOL_SPIKE = 3.0
PRICE_SHOCK_ATR = 3.0
ZVOL_SPIKE = 3.0


def detect(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return anomaly flags for the latest bar(s) of one price frame."""
    flags: list[dict[str, Any]] = []
    if df is None or len(df) < 30:
        return flags
    ind = add_indicators(df)
    last = ind.iloc[-1]
    prev = ind.iloc[-2] if len(ind) >= 2 else last

    close = float(last["close"])
    if not np.isfinite(close) or close <= 0:
        return flags

    # 1) RVOL spike
    rvol = last.get("rvol20")
    if rvol is not None and np.isfinite(rvol) and rvol >= RVOL_SPIKE:
        flags.append({
            "kind": "volume_spike", "value": round(float(rvol), 2),
            "detail": f"volume {rvol:.1f}x 20d avg",
        })

    # 2) Price shock vs ATR
    atr_pct = last.get("atr_pct")
    ret1 = float(last["close"] / prev["close"] - 1) if prev["close"] else 0.0
    if atr_pct and np.isfinite(atr_pct) and atr_pct > 0:
        shock = abs(ret1) / (atr_pct / 100.0)
        if shock >= PRICE_SHOCK_ATR:
            flags.append({
                "kind": "price_shock", "value": round(shock, 2),
                "detail": f"1d move {ret1:+.1%} = {shock:.1f}x ATR",
            })

    # 3) 52-week high breakout
    if last.get("donchian_breakout") or (
        last.get("dist_52w_high") is not None
        and float(last["dist_52w_high"]) > -0.005
    ):
        flags.append({
            "kind": "52w_high", "value": None,
            "detail": "at/near 52-week high",
        })

    # 4) Volume z-score (last vol vs 60d mean/std)
    vols = df["volume"].tail(60)
    if len(vols) >= 20 and vols.std() > 0:
        z = (float(last["volume"]) - float(vols.mean())) / float(vols.std())
        if abs(z) >= ZVOL_SPIKE:
            flags.append({
                "kind": "volume_zscore", "value": round(z, 2),
                "detail": f"volume z={z:+.1f} vs 60d",
            })

    # 5) OBV/price divergence over ~20 bars
    if len(ind) >= 20:
        obv_slope = float(ind["obv"].iloc[-1] - ind["obv"].iloc[-20])
        price_slope = float(ind["close"].iloc[-1] / ind["close"].iloc[-20] - 1)
        if price_slope > 0.02 and obv_slope < 0:
            flags.append({
                "kind": "obv_divergence", "value": round(price_slope, 4),
                "detail": f"price +{price_slope:.1%} but OBV falling",
            })
    return flags


def scan_country(country: str, limit: int = 2000) -> list[dict[str, Any]]:
    """Scan all stored price files for one country; return flagged rows."""
    root = SETTINGS.price_dir / country.upper()
    if not root.exists():
        return []
    out: list[dict[str, Any]] = []
    files = sorted(root.glob("*.parquet"))[:limit]
    for p in files:
        try:
            df = price_store.load(country, p.stem)
            flags = detect(df)
            if flags:
                out.append({
                    "symbol": p.stem,
                    "country": country.upper(),
                    "last_date": str(df["date"].max().date()),
                    "close": float(df["close"].iloc[-1]),
                    "flags": flags,
                })
        except Exception as exc:  # noqa: BLE001
            log.debug("anomaly_scan_skip", file=p.name, error=str(exc))
    return out
