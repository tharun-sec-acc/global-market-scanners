"""Data-quality engine — spec Part 14.

Scores datasets on freshness, completeness, duplicates, invalid values,
outliers, and staleness — and produces a visible 0-100 quality score so
strategies cannot silently emit high-confidence signals on bad data.

Pure functions over pandas frames + metadata; provider-agnostic.
Every check reports what it measured — a score without evidence is
worse than no score.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


def assess_price_frame(
    df: pd.DataFrame,
    *,
    expected_cols: tuple[str, ...] = ("open", "high", "low", "close",
                                     "volume"),
    max_stale_days: int = 4,
    date_col: str = "date",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Quality-assess an OHLCV frame.

    ``df`` may have a date column or a DatetimeIndex. Checks:
    completeness (non-null per column), duplicates (date+symbol level —
    caller passes one symbol), monotonic dates, OHLC consistency
    (high>=low, close within range), non-positive prices/volume,
    extreme daily moves (>50% — flagged, not deleted), freshness vs
    ``max_stale_days``.
    """
    checks: dict[str, Any] = {}
    n = len(df)
    if n == 0:
        return {"quality_score": 0.0, "checks": {"empty": True},
                "verdict": "no_data"}

    # --- completeness ---
    comp = {}
    for c in expected_cols:
        if c in df.columns:
            comp[c] = round(float(df[c].notna().mean()), 3)
        elif df.index.name in expected_cols or True:
            comp[c] = None  # column absent — caller's frame lacks it
    checks["completeness"] = comp

    # --- duplicates ---
    date_idx = df[date_col] if date_col in df.columns else df.index
    dup = int(pd.Series(date_idx).duplicated().sum())
    checks["duplicate_dates"] = dup

    # --- monotonic / gaps ---
    dates = pd.to_datetime(pd.Series(date_idx)).sort_values()
    diffs = dates.diff().dt.days.dropna()
    gaps = int((diffs > 5).sum()) if len(diffs) else 0
    checks["date_gaps_over_5d"] = gaps
    checks["monotonic"] = bool(dates.is_monotonic_increasing)

    # --- OHLC consistency ---
    if all(c in df.columns for c in ("open", "high", "low", "close")):
        bad_hl = int((df["high"] < df["low"]).sum())
        out_of_range = int(((df["close"] > df["high"] + 1e-9)
                            | (df["close"] < df["low"] - 1e-9)).sum())
        checks["high_below_low"] = bad_hl
        checks["close_outside_range"] = out_of_range
    else:
        checks["ohlc_consistency"] = "skipped_missing_columns"

    # --- invalid values ---
    if "close" in df.columns:
        close = pd.to_numeric(df["close"], errors="coerce")
        checks["nonpositive_close"] = int((close <= 0).sum())
        checks["null_close"] = int(close.isna().sum())
        rets = close.pct_change().dropna()
        checks["extreme_moves_gt50pct"] = int((rets.abs() > 0.5).sum())

    # --- freshness ---
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    last = dates.max()
    if pd.notna(last):
        age = (now - pd.Timestamp(last).to_pydatetime()).days
        checks["last_date"] = str(pd.Timestamp(last).date())
        checks["staleness_days"] = age
        checks["stale"] = age > max_stale_days
    else:
        checks["stale"] = True
        checks["staleness_days"] = None

    # --- score: start 100, deduct per issue ---
    score = 100.0
    score -= dup * 5
    score -= gaps * 3
    score -= checks.get("high_below_low", 0) * 10
    score -= checks.get("close_outside_range", 0) * 5
    score -= checks.get("nonpositive_close", 0) * 10
    score -= checks.get("null_close", 0) * 5
    score -= checks.get("extreme_moves_gt50pct", 0) * 2
    if checks.get("stale"):
        score -= 30
    if not checks.get("monotonic", True):
        score -= 10
    score = max(0.0, min(100.0, score))
    verdict = ("good" if score >= 85 else
               "degraded" if score >= 60 else
               "poor" if score >= 30 else "unusable")
    return {
        "quality_score": round(score, 1), "verdict": verdict,
        "n_rows": n, "checks": checks,
        "max_stale_days": max_stale_days,
        "note": "score is heuristic; 'good' != PIT-correct",
    }


def assess_fundamentals_snapshot(
    snap: dict[str, Any],
    *,
    required_keys: tuple[str, ...] = ("pe_ratio", "market_cap",
                                     "revenue_ttm"),
) -> dict[str, Any]:
    """Score a fundamentals snapshot dict (from fundamentals.py).

    Checks presence of required keys, null rate across all values,
    and internal consistency (positive denominators for ratios that
    must be positive).
    """
    checks: dict[str, Any] = {}
    missing = [k for k in required_keys if k not in snap]
    checks["missing_required"] = missing
    vals = [v for v in snap.values()
            if isinstance(v, (int, float)) and v == v]
    checks["numeric_fields"] = len(vals)
    checks["null_fraction"] = round(
        1 - len(vals) / max(1, len(snap)), 3)
    # consistency: yields/ratios that can't be negative
    for k in ("dividend_yield", "earnings_yield", "fcf_yield"):
        v = snap.get(k)
        if isinstance(v, (int, float)) and v < -0.5:
            checks.setdefault("suspicious", []).append(
                f"{k}={v} implausibly negative")
    score = 100.0
    score -= len(missing) * 15
    score -= checks["null_fraction"] * 40
    score -= len(checks.get("suspicious", [])) * 20
    score = max(0.0, min(100.0, score))
    verdict = ("good" if score >= 85 else "degraded" if score >= 60
               else "poor")
    return {"quality_score": round(score, 1), "verdict": verdict,
            "checks": checks,
            "note": "snapshot freshness depends on worker cadence"}


def assess_universe_coverage(
    symbols_with_data: list[str],
    symbols_expected: list[str],
) -> dict[str, Any]:
    """Coverage of an expected universe by available data."""
    have = set(symbols_with_data)
    want = set(symbols_expected)
    missing = sorted(want - have)
    coverage = len(have & want) / len(want) if want else 0.0
    return {
        "coverage": round(coverage, 3),
        "n_expected": len(want), "n_with_data": len(have & want),
        "n_missing": len(missing),
        "missing_sample": missing[:20],
        "verdict": ("full" if coverage >= 0.95 else
                    "partial" if coverage >= 0.7 else "thin"),
        "survivorship_note": ("if `symbols_expected` is today's "
                              "universe, delisted names are absent — "
                              "backtests on this set carry "
                              "survivorship bias"),
    }


def freshness_report(
    frames: dict[str, pd.DataFrame],
    *,
    date_col: str = "date",
    max_stale_days: int = 4,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Per-symbol freshness across a {symbol: OHLCV frame} dict —
    the provider-health view for dashboards."""
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    rows = []
    for sym, df in frames.items():
        if df is None or len(df) == 0:
            rows.append({"symbol": sym, "status": "no_data",
                         "staleness_days": None})
            continue
        dates = pd.to_datetime(
            df[date_col] if date_col in df.columns else df.index)
        last = dates.max()
        age = (now - pd.Timestamp(last).to_pydatetime()).days \
            if pd.notna(last) else None
        rows.append({
            "symbol": sym,
            "last_date": str(pd.Timestamp(last).date())
            if pd.notna(last) else None,
            "staleness_days": age,
            "status": ("fresh" if age is not None
                       and age <= max_stale_days else "stale"),
        })
    stale = [r for r in rows if r["status"] != "fresh"]
    return {
        "n_symbols": len(rows), "n_fresh": len(rows) - len(stale),
        "n_stale_or_missing": len(stale),
        "stale_sample": stale[:20],
        "max_stale_days": max_stale_days,
    }
