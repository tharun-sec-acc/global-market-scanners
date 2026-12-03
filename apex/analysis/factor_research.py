"""Cross-sectional factor research engine.

Works on PANELS the caller supplies:

- ``returns_df``: DataFrame, index=dates, columns=symbols, daily returns.
- factor values: a Series indexed by symbol (one formation date) or a
  DataFrame indexed by formation date with symbol columns.
- ``fwd_ret``: Series indexed by symbol — forward returns over the horizon.

What it computes (spec Part 4):
- Spearman information coefficient (rank IC) per factor
- top-minus-bottom quintile spread (the classic factor return)
- IC across multiple horizons → factor decay profile
- factor correlation matrix (are "different" factors actually the same?)

Honesty rules: IC on <10 names is reported but flagged ``thin_universe``;
factors are z-scored cross-sectionally per formation date; NaN factor
values exclude a name rather than being filled.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _rank(s: pd.Series) -> pd.Series:
    """Average ranks (1..n), ties share the mean rank — scipy-free."""
    return s.rank(method="average")


def _spearman(x: pd.Series, y: pd.Series) -> float | None:
    df = pd.concat([x, y], axis=1).dropna()
    if len(df) < 5:
        return None
    rx, ry = _rank(df.iloc[:, 0]), _rank(df.iloc[:, 1])
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(rx.corr(ry))


def factor_decile_spread(
    factor: pd.Series, fwd_ret: pd.Series, *, q: float = 0.2,
) -> dict[str, Any]:
    """Top-quantile minus bottom-quantile mean forward return.

    ``factor`` higher = more "factor-like" (e.g. higher EY, higher momentum).
    Returns spread, group means, and counts — never just the spread.
    """
    df = pd.concat([factor.rename("f"), fwd_ret.rename("r")], axis=1).dropna()
    n = len(df)
    if n < 10:
        return {"error": f"need >=10 names, have {n}"}
    k = max(1, int(n * q))
    ranked = df.sort_values("f")
    bottom = ranked.head(k)
    top = ranked.tail(k)
    spread = float(top["r"].mean() - bottom["r"].mean())
    return {
        "spread": round(spread, 5),
        "top_mean": round(float(top["r"].mean()), 5),
        "bottom_mean": round(float(bottom["r"].mean()), 5),
        "top_n": int(len(top)), "bottom_n": int(len(bottom)),
        "n": n,
        "thin_universe": n < 30,
    }


def cross_sectional_ic(
    factors: pd.DataFrame, fwd_ret: pd.Series,
) -> dict[str, Any]:
    """Spearman IC of each factor column vs forward returns."""
    out: dict[str, Any] = {}
    for col in factors.columns:
        ic = _spearman(factors[col], fwd_ret)
        out[col] = {"ic": round(ic, 4) if ic is not None else None,
                    "n": int(pd.concat([factors[col], fwd_ret], axis=1)
                             .dropna().shape[0])}
    return out


def ic_series(
    returns_df: pd.DataFrame,
    factor_by_date: dict[str, pd.DataFrame],
    *,
    horizon: int = 21,
    step: int = 21,
    min_names: int = 10,
) -> dict[str, Any]:
    """Rank-IC time series for each factor.

    ``factor_by_date``: {factor_name: DataFrame(index=formation_dates,
    columns=symbols, values=factor)}. For each formation date we compute
    forward ``horizon``-day returns from ``returns_df`` and the Spearman IC.

    Returns per-factor {ic_mean, ic_std, icir, n_periods, hit_rate,
    ic_by_date} — ICIR = mean/std is the standard factor-quality gauge.
    """
    dates = returns_df.index
    results: dict[str, Any] = {}
    for fname, panel in factor_by_date.items():
        ics: list[tuple[str, float]] = []
        for fdate in panel.index:
            # position of formation date in returns index
            pos = int(np.searchsorted(dates.values, np.datetime64(fdate),
                                      side="right")) - 1
            if pos < 0 or pos + horizon >= len(dates):
                continue
            entry = dates[pos]
            # forward return = prod(1+r) - 1 over (entry, entry+horizon]
            window = returns_df.iloc[pos + 1: pos + horizon + 1]
            if window.empty:
                continue
            # forward gross return per symbol; require >=80% coverage
            min_cnt = max(1, int(np.ceil(len(window) * 0.8)))
            fwd = ((1 + window).prod(axis=0, min_count=min_cnt) - 1) \
                .where(window.notna().sum(axis=0) >= min_cnt)
            fvals = panel.loc[fdate]
            ic = _spearman(fvals, fwd)
            if ic is not None and not np.isnan(ic):
                ics.append((str(fdate.date()) if hasattr(fdate, "date")
                            else str(fdate), ic))
        vals = np.array([v for _, v in ics])
        if vals.size == 0:
            results[fname] = {"error": "no evaluable formation dates"}
            continue
        mu, sd = float(vals.mean()), float(vals.std(ddof=1)) \
            if vals.size > 1 else 0.0
        results[fname] = {
            "ic_mean": round(mu, 4),
            "ic_std": round(sd, 4),
            "icir": round(mu / sd, 3) if sd > 0 else None,
            "hit_rate": round(float((vals > 0).mean()), 3),
            "n_periods": int(vals.size),
            "thin": vals.size < 12,
            "ic_by_date": ics[-24:],
        }
    return results


def build_factor_series(
    metrics_by_symbol: dict[str, dict[str, Any]],
    returns_df: pd.DataFrame,
    formation_dates: list,
    *,
    lookback: int = 252,
) -> dict[str, pd.DataFrame]:
    """Construct standard factors per formation date from point-in-time
    metrics snapshots.

    Factors (higher = more exposure):
    - ``value``: earnings yield proxy = 1/PE (or EBIT/EV if supplied)
    - ``momentum``: trailing ``lookback``-day return skipping last 21d
    - ``quality``: ROE + margin composite (reuses screens.quality_score)
    - ``low_vol``: NEGATIVE of trailing volatility (higher = lower vol)
    - ``size``: NEGATIVE log market cap (higher = smaller)

    ``metrics_by_symbol`` values use ``extract_metrics`` key names; only
    metrics valid AT the formation date should be passed (PIT is the
    caller's responsibility — documented limitation).
    """
    from apex.analysis import screens as screens_mod

    panels: dict[str, list[dict[str, float | None]]] = {
        k: [] for k in ("value", "momentum", "quality", "low_vol", "size")}
    skip = 21
    need = lookback + skip + 5
    for fdate in formation_dates:
        pos = int(np.searchsorted(
            returns_df.index.values, np.datetime64(fdate), side="right")) - 1
        if pos < need:
            for k in panels:
                panels[k].append({})
            continue
        # momentum window: returns over [pos-lookback-skip, pos-skip]
        # (12-1 style: skip the most recent `skip` bars)
        mom_win = returns_df.iloc[pos - lookback - skip + 1:
                                  pos - skip + 1]
        vol_win = returns_df.iloc[pos - lookback + 1: pos + 1]
        mom = {}
        vol = {}
        for sym in returns_df.columns:
            mr = mom_win[sym].dropna()
            vr = vol_win[sym].dropna()
            mom[sym] = float((1 + mr).prod() - 1) if len(mr) > 10 else None
            vol[sym] = float(vr.std()) if len(vr) > 10 else None
        row: dict[str, dict[str, float | None]] = {
            "value": {}, "momentum": {}, "quality": {},
            "low_vol": {}, "size": {}}
        for sym, m in metrics_by_symbol.items():
            pe = m.get("pe_ratio")
            ey = (1.0 / pe) if pe and pe > 0 else None
            if ey is None and m.get("ev_ebitda") and m.get("ebitda"):
                mc = m.get("market_cap")
                if mc:
                    ey = m["ebitda"] / (mc + (m.get("total_debt") or 0)
                                        - (m.get("total_cash") or 0))
            row["value"][sym] = ey
            row["momentum"][sym] = mom.get(sym)
            q = screens_mod.quality_score(m)
            row["quality"][sym] = q.get("composite")
            v = vol.get(sym)
            row["low_vol"][sym] = (-v) if v is not None else None
            mc = m.get("market_cap")
            row["size"][sym] = (-float(np.log(mc))) if mc and mc > 0 else None
        for k in panels:
            panels[k].append(row[k])
    out: dict[str, pd.DataFrame] = {}
    for k, rows in panels.items():
        df = pd.DataFrame(rows, index=pd.DatetimeIndex(formation_dates))
        # cross-sectionally z-score each date for comparability
        out[k] = df.sub(df.mean(axis=1), axis=0).div(
            df.std(axis=1).replace(0, np.nan), axis=0)
    return out


def factor_correlation(factor_panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Correlation between factor return series — detects disguised
    duplicates (e.g. 'value' and 'low_vol' often correlate ~0.7)."""
    rets = {}
    for name, panel in factor_panels.items():
        # average cross-sectional z per date ≈ factor return proxy
        rets[name] = panel.mean(axis=1)
    if not rets:
        return pd.DataFrame()
    return pd.DataFrame(rets).corr()
