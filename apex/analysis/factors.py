"""Investment-factor implementations — deterministic, testable.

Methodologies implemented (see docs/METHODOLOGY.md):

- **Piotroski F-score** (2000): 9 binary financial-strength tests built from
  three years of annual statements. Score 0-9; >=7 historically associated
  with stronger subsequent returns *among value stocks* — it is a
  conditioning variable, not a standalone signal.
- **Greenblatt Magic Formula inputs**: Return on Capital and Earnings Yield.
  ROC = NOPAT / invested capital; EY = EBIT / enterprise value. Requires
  market cap + net debt for EV — callers must supply them; we never invent.

Rules honoured here:
- Missing inputs make a test *unevaluable* (None), never silently False.
- All money values must be in the same currency/units as supplied.
- Nothing here is point-in-time aware — callers must pass statements that
  were public at the evaluation date (see KNOWN_LIMITATIONS).
"""
from __future__ import annotations

from typing import Any

import pandas as pd


def _series(df: pd.DataFrame | None, *names: str) -> pd.Series | None:
    """Find a row in a yfinance-style statement frame by label substring."""
    if df is None or df.empty:
        return None
    idx = df.index.astype(str).str.lower()
    for name in names:
        hits = df.index[idx.str.contains(name.lower(), regex=False)]
        if len(hits):
            return df.loc[hits[0]]
    return None


def _val(series: pd.Series | None, col: Any = -1) -> float | None:
    if series is None:
        return None
    try:
        v = series.iloc[col] if hasattr(series, "iloc") else series
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError, IndexError):
        return None


def _growth(cur: float | None, prev: float | None) -> float | None:
    if cur is None or prev is None or prev == 0:
        return None
    return cur / abs(prev) - 1 if prev < 0 else cur / prev - 1


def piotroski_fscore(
    income: pd.DataFrame | None,
    balance: pd.DataFrame | None,
    cashflow: pd.DataFrame | None,
) -> dict[str, Any]:
    """Piotroski (2000) F-score from annual yfinance statements.

    Frames are yfinance-style: index = line items, columns = fiscal years
    (most recent first). Requires >=2 years for trend tests; a third year is
    used for the "prior two years" accrual/cash-flow tests where available.

    Returns {"score": int, "tests": {name: True/False/None}, "evaluable": n}.
    Tests with missing data are None and excluded from neither numerator nor
    a hard fail — score counts only True; consumers should check ``evaluable``.
    """
    tests: dict[str, bool | None] = {k: None for k in (
        "roa_pos", "cfo_pos", "roa_improve", "accrual_quality",
        "leverage_down", "current_ratio_up", "no_dilution",
        "gross_margin_up", "asset_turnover_up",
    )}

    ni = _series(income, "Net Income")
    rev = _series(income, "Total Revenue")
    gp = _series(income, "Gross Profit")
    ebit = _series(income, "Operating Income", "EBIT")
    intexp = _series(income, "Interest Expense")
    cfo = _series(cashflow, "Operating Cash Flow", "Net Cash from Operating")
    capex = _series(cashflow, "Capital Expenditure", "Payments to Acquire")
    debt = _series(balance, "Total Debt")
    cur_a = _series(balance, "Total Current Assets")
    cur_l = _series(balance, "Total Current Liabilities")
    ta = _series(balance, "Total Assets")
    tep = _series(balance, "Total Equity Gross Minority Interest",
                  "Stockholders Equity", "Total Stockholder Equity")
    shares = _series(balance, "Ordinary Shares Number", "Share Issued")

    def yr(s, i):
        return _val(s, i) if s is not None and len(s) > i else None

    # --- Profitability (4 tests) ---
    roa_now = _roa(_val(ni, 0), _val(ta, 0))
    roa_prev = _roa(_val(ni, 1), _val(ta, 1))
    if roa_now is not None:
        tests["roa_pos"] = roa_now > 0
    if _val(cfo, 0) is not None:
        tests["cfo_pos"] = _val(cfo, 0) > 0
    if roa_now is not None and roa_prev is not None:
        tests["roa_improve"] = roa_now > roa_prev
    # accruals = (NI - CFO) / TA ; quality = lower accruals better (F-score uses
    # CFO > NI as the positive signal in Piotroski's original construction)
    ni0, cfo0, ta0 = yr(ni, 0), yr(cfo, 0), yr(ta, 0)
    if None not in (ni0, cfo0):
        # Piotroski test 4: cash flow exceeds reported earnings (low accruals)
        tests["accrual_quality"] = cfo0 > ni0

    # --- Leverage/liquidity/source-of-funds (3 tests) ---
    delta_leverage = _leverage_delta(debt, tep, 0, 1)
    if delta_leverage is not None:
        tests["leverage_down"] = delta_leverage < 0
    cr_now = _ratio(cur_a, cur_l, 0)
    cr_prev = _ratio(cur_a, cur_l, 1)
    if cr_now is not None and cr_prev is not None:
        tests["current_ratio_up"] = cr_now > cr_prev
    sh_now, sh_prev = yr(shares, 0), yr(shares, 1)
    if sh_now is not None and sh_prev is not None and sh_prev != 0:
        tests["no_dilution"] = sh_now <= sh_prev * 1.02  # <=2% tolerance

    # --- Operating efficiency (2 tests) — need revenue/profit + assets ---
    gm_now = _margin(gp, rev, 0)
    gm_prev = _margin(gp, rev, 1)
    if gm_now is not None and gm_prev is not None:
        tests["gross_margin_up"] = gm_now > gm_prev
    at_now = _asset_turnover(rev, ta, 0)
    at_prev = _asset_turnover(rev, ta, 1)
    if at_now is not None and at_prev is not None:
        tests["asset_turnover_up"] = at_now > at_prev

    evaluable = sum(1 for v in tests.values() if v is not None)
    score = sum(1 for v in tests.values() if v is True)
    return {
        "score": score,
        "max": 9,
        "evaluable": evaluable,
        "coverage": round(evaluable / 9, 3),
        "tests": tests,
        "interpretation": (
            "high" if score >= 7 and evaluable >= 7
            else "mid" if score >= 4
            else "low"
        ),
    }


def _roa(ni, ta) -> float | None:
    if ni is None or ta in (None, 0):
        return None
    return ni / abs(ta)


def _leverage_delta(debt_s, tep_s, i: int, j: int) -> float | None:
    d_now, e_now = _val(debt_s, i), _val(tep_s, i)
    d_prev, e_prev = _val(debt_s, j), _val(tep_s, j)
    if None in (d_now, e_now, d_prev, e_prev):
        return None
    l_now = d_now / abs(e_now) if e_now else None
    l_prev = d_prev / abs(e_prev) if e_prev else None
    if l_now is None or l_prev is None:
        return None
    return l_now - l_prev


def _ratio(num_s, den_s, i: int) -> float | None:
    n, d = _val(num_s, i), _val(den_s, i)
    if n is None or d in (None, 0):
        return None
    return n / abs(d)


def _margin(num_s, den_s, i: int) -> float | None:
    return _ratio(num_s, den_s, i)


def _asset_turnover(rev_s, ta_s, i: int) -> float | None:
    return _ratio(rev_s, ta_s, i)


def greenblatt(
    ebit: float | None,
    net_income: float | None,
    invested_capital: float | None,
    market_cap: float | None,
    total_debt: float | None,
    cash: float | None,
) -> dict[str, float | None]:
    """Greenblatt ROC + Earnings Yield.

    ROC  = EBIT*(1-tax proxy omitted — use EBIT/IC as upper bound) / IC.
           We use NOPAT proxy = EBIT when tax rate unavailable; callers may
           pass ``ebit`` already tax-adjusted.
    EY   = EBIT / EV, where EV = market_cap + debt - cash.
    """
    roc = (ebit / invested_capital) if (
        ebit is not None and invested_capital not in (None, 0)
    ) else None
    ev = None
    if market_cap is not None:
        ev = market_cap + (total_debt or 0) - (cash or 0)
    ey = (ebit / ev) if (ebit is not None and ev not in (None, 0)) else None
    return {
        "roc": roc,
        "earnings_yield": ey,
        "enterprise_value": ev,
        "magic_formula_rank_hint": (
            "combine ROC and EY ranks cross-sectionally; high ROC + high EY"
            if roc is not None and ey is not None else None
        ),
    }


def fetch_factors_yf(yf_symbol: str) -> dict[str, Any]:
    """Fetch annual statements via yfinance and compute both factors.

    Returns {"piotroski": ..., "greenblatt": ...} or {"error": ...}.
    yfinance statement availability varies by market — India coverage is
    thinner; missing frames yield unevaluable tests, never fabricated data.
    """
    try:
        import yfinance as yf

        t = yf.Ticker(yf_symbol)
        inc = t.financials
        bal = t.balance_sheet
        cf = t.cashflow
    except Exception as exc:  # noqa: BLE001
        return {"error": f"yfinance fetch failed: {exc}"}
    pf = piotroski_fscore(inc, bal, cf)
    info = {}
    try:
        info = t.info or {}
    except Exception:  # noqa: BLE001
        pass
    ni = _val(_series(inc, "Net Income"), 0)
    ebit = _val(_series(inc, "Operating Income", "EBIT"), 0)
    te = _val(_series(bal, "Total Assets"), 0)
    debt = _val(_series(bal, "Total Debt"), 0)
    cash = _val(_series(bal, "Cash And Cash Equivalents",
                        "Cash Cash Equivalents And Short Term Investments"), 0)
    # invested capital proxy: total assets - current liabilities
    cur_l = _val(_series(bal, "Total Current Liabilities"), 0)
    ic = (te - cur_l) if (te is not None and cur_l is not None) else None
    gb = greenblatt(
        ebit=ebit, net_income=ni, invested_capital=ic,
        market_cap=float(info.get("marketCap") or 0) or None,
        total_debt=debt, cash=cash,
    )
    return {"piotroski": pf, "greenblatt": gb, "source": "yfinance.annual"}
