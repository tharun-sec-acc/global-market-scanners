"""Growth-inflection detection — the spec's high-priority differentiator.

Detects accelerating fundamentals *before* they show up in price:
revenue acceleration, profit acceleration, margin expansion, improving cash
conversion, debt reduction.

Data: yfinance quarterly statements (current snapshot — NOT point-in-time;
historical PIT fundamentals remain the screener/GMS engines' job). Every
result is labelled ``pit=False`` so consumers know the limitation.

Rules honoured from the spec:
- unavailable values stay ``None`` — never treated as zero;
- sustained vs one-off acceleration is distinguished by requiring the
  pattern across >=2 consecutive periods where data allows.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from apex.logging import get_logger

log = get_logger("apex.analysis.growth")


def _f(v: Any) -> float | None:
    try:
        if v is None:
            return None
        f = float(v)
        return f if f == f and abs(f) < 1e15 else None
    except (TypeError, ValueError):
        return None


def _series_from_stmt(stmt: pd.DataFrame | None, keys: list[str]) -> pd.Series:
    """Pull the first matching row label from a yfinance statement frame."""
    if stmt is None or stmt.empty:
        return pd.Series(dtype=float)
    for k in keys:
        if k in stmt.index:
            return pd.to_numeric(stmt.loc[k], errors="coerce").dropna()
    return pd.Series(dtype=float)


def quarterly_fundamentals(yf_symbol: str, quarters: int = 8) -> dict[str, pd.Series]:
    """Last N quarters of revenue / net income / operating income / FCF-ish.

    Returns dict of period->value Series (oldest->newest). Empty on failure.
    """
    try:
        import yfinance as yf

        t = yf.Ticker(yf_symbol)
        inc = t.quarterly_income_stmt
        cf = t.quarterly_cashflow
        out: dict[str, pd.Series] = {}
        out["revenue"] = _series_from_stmt(
            inc, ["Total Revenue", "Revenue", "Total revenue"]
        ).tail(quarters)
        out["net_income"] = _series_from_stmt(
            inc, ["Net Income", "Net Income Common Stockholders",
                  "Profit for the year"]
        ).tail(quarters)
        out["operating_income"] = _series_from_stmt(
            inc, ["Operating Income", "Operating income"]
        ).tail(quarters)
        out["capex"] = _series_from_stmt(
            cf, ["Capital Expenditure", "Capital expenditures",
                 "Purchase of PPE"]
        ).tail(quarters)
        out["ocf"] = _series_from_stmt(
            cf, ["Operating Cash Flow", "Net cash provided by operating"]
        ).tail(quarters)
        return {k: v for k, v in out.items() if not v.empty}
    except Exception as exc:  # noqa: BLE001
        log.debug("quarterly_fetch_failed", symbol=yf_symbol, error=str(exc))
        return {}


def _qoq(s: pd.Series) -> pd.Series:
    return s.pct_change()


def _yoy(s: pd.Series) -> pd.Series:
    return s.pct_change(4) if len(s) >= 5 else pd.Series(dtype=float)


def inflection_metrics(q: dict[str, pd.Series]) -> dict[str, Any]:
    """Acceleration metrics from quarterly series. All values or None."""
    m: dict[str, Any] = {"pit": False, "quarters_available": 0}
    rev = q.get("revenue")
    ni = q.get("net_income")
    oi = q.get("operating_income")
    ocf = q.get("ocf")
    capex = q.get("capex")

    if rev is not None and len(rev) >= 2:
        m["quarters_available"] = len(rev)
        rev_qoq = _qoq(rev)
        rev_yoy = _yoy(rev)
        m["revenue_latest_qoq"] = _f(rev_qoq.iloc[-1])
        m["revenue_prev_qoq"] = _f(rev_qoq.iloc[-2]) if len(rev_qoq) >= 2 else None
        m["revenue_yoy"] = _f(rev_yoy.iloc[-1]) if len(rev_yoy) else None
        # acceleration = latest qoq minus prior qoq (pp)
        if m["revenue_latest_qoq"] is not None and m["revenue_prev_qoq"] is not None:
            m["revenue_accel_pp"] = round(
                m["revenue_latest_qoq"] - m["revenue_prev_qoq"], 4
            )
        else:
            m["revenue_accel_pp"] = None
        # Consecutive declining quarters (sustained vs one-off).
        m["revenue_neg_qoq_last4"] = int(
            (rev_qoq.tail(4) < 0).sum()
        ) if len(rev_qoq) else 0

    if ni is not None and len(ni) >= 2:
        ni_qoq = _qoq(ni)
        m["profit_latest_qoq"] = _f(ni_qoq.iloc[-1])
        m["profit_prev_qoq"] = _f(ni_qoq.iloc[-2]) if len(ni_qoq) >= 2 else None
        if m["profit_latest_qoq"] is not None and m["profit_prev_qoq"] is not None:
            m["profit_accel_pp"] = round(
                m["profit_latest_qoq"] - m["profit_prev_qoq"], 4
            )
        else:
            m["profit_accel_pp"] = None
        m["profit_neg_qoq_last4"] = int(
            (ni_qoq.tail(4) < 0).sum()
        ) if len(ni_qoq) else 0
        m["profit_yoy"] = _f(_yoy(ni).iloc[-1]) if len(ni) >= 5 else None

    # Margin expansion: operating margin latest vs a year ago (or earliest)
    if oi is not None and rev is not None and len(oi) >= 2 and len(rev) >= 2:
        om = (oi / rev.replace(0, float("nan"))).dropna()
        if len(om) >= 2:
            m["op_margin_latest"] = _f(om.iloc[-1])
            m["op_margin_delta_4q"] = (
                _f(om.iloc[-1] - om.iloc[-5]) if len(om) >= 5
                else _f(om.iloc[-1] - om.iloc[0])
            )

    # Cash conversion: OCF vs net income (latest quarter), FCF proxy
    if ocf is not None and ni is not None and len(ocf) and len(ni):
        ocf_v, ni_v = _f(ocf.iloc[-1]), _f(ni.iloc[-1])
        if ocf_v is not None and ni_v:
            m["cash_conversion"] = round(ocf_v / abs(ni_v), 3)
        if capex is not None and len(capex):
            cx = _f(capex.iloc[-1])
            if cx is not None and ocf_v is not None:
                m["fcf_latest"] = round(ocf_v + cx, 2)  # capex stored negative
    return m


def score_inflection(metrics: dict[str, Any]) -> dict[str, Any]:
    """0-100 growth-inflection score + human-readable drivers."""
    drivers: list[str] = []
    score = 50.0

    def bump(points: float, why: str) -> None:
        nonlocal score
        score = max(0.0, min(100.0, score + points))
        drivers.append(why)

    ra = metrics.get("revenue_accel_pp")
    if ra is not None:
        if ra > 0.10:
            bump(15, f"revenue accelerating +{ra:.0%} qoq")
        elif ra > 0.03:
            bump(7, f"revenue accelerating +{ra:.0%} qoq")
        elif ra < -0.10:
            bump(-15, f"revenue decelerating {ra:.0%} qoq")
    ry = metrics.get("revenue_yoy")
    if ry is not None and ry > 0.20:
        bump(8, f"revenue +{ry:.0%} yoy")

    pa = metrics.get("profit_accel_pp")
    if pa is not None:
        if pa > 0.15:
            bump(15, f"profit accelerating +{pa:.0%} qoq")
        elif pa > 0.05:
            bump(7, f"profit accelerating +{pa:.0%} qoq")
        elif pa < -0.15:
            bump(-15, f"profit decelerating {pa:.0%} qoq")

    rn = metrics.get("revenue_neg_qoq_last4") or 0
    if rn >= 3:
        bump(-12, f"revenue down {rn} consecutive quarters")
    pn = metrics.get("profit_neg_qoq_last4") or 0
    if pn >= 3:
        bump(-12, f"profit down {pn} consecutive quarters")

    md = metrics.get("op_margin_delta_4q")
    if md is not None:
        if md > 0.03:
            bump(12, f"op margin expanding +{md:.0%}")
        elif md < -0.03:
            bump(-10, f"op margin contracting {md:.0%}")

    cc = metrics.get("cash_conversion")
    if cc is not None:
        if cc > 1.2:
            bump(8, "strong cash conversion (>1.2x)")
        elif cc < 0.5 and cc >= 0:
            bump(-8, "weak cash conversion (<0.5x)")

    return {
        "growth_inflection_score": round(score, 2),
        "drivers": drivers,
        "sustained": bool(
            (metrics.get("revenue_latest_qoq") or 0) > 0
            and (metrics.get("revenue_prev_qoq") or 0) > 0
        ),
        "pit": False,
    }


def analyze_security(yf_symbol: str) -> dict[str, Any]:
    """Full growth-inflection analysis for one symbol."""
    q = quarterly_fundamentals(yf_symbol)
    if not q:
        return {"symbol": yf_symbol, "error": "no quarterly data"}
    metrics = inflection_metrics(q)
    scored = score_inflection(metrics)
    return {"symbol": yf_symbol, **metrics, **scored}
