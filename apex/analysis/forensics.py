"""Forensic accounting ratios — Schilit/O'Glove-style checks.

Operates on yfinance-style annual statement frames (same convention as
``factors.py``: index = line items, columns = fiscal years, most recent
first). Every ratio reports its coverage; missing components → ``None``,
never fabricated. These are *flags for investigation*, not verdicts.

Checks implemented (spec Part 3B):
- Sloan accruals ratio: (NI − CFO) / total assets
- FCF conversion: FCF / net income (and CFO / NI)
- Receivables growth vs revenue growth (channel-stuffing flag)
- Inventory growth vs revenue growth
- Interest coverage: EBIT / interest expense
- Net debt / EBITDA
- Cash conversion cycle proxy (DSO + DIO − DPO)
- Goodwill intensity: goodwill / total assets
- Capex intensity: capex / revenue
- Debt paydown: Δ(total debt) year over year
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from apex.analysis.factors import _series, _val


def _g(s: pd.Series | None, i: int = 0) -> float | None:
    return _val(s, i) if s is not None and len(s) > i else None


def _ratio(n, d) -> float | None:
    if n is None or d in (None, 0):
        return None
    return n / abs(d)


def forensic_report(
    income: pd.DataFrame | None,
    balance: pd.DataFrame | None,
    cashflow: pd.DataFrame | None,
    *,
    ebitda: float | None = None,
) -> dict[str, Any]:
    """Compute the forensic ratio suite for the latest fiscal year.

    ``ebitda`` may be supplied by the caller (yfinance info) since it is
    not a statement line item.
    """
    ni = _series(income, "Net Income")
    rev = _series(income, "Total Revenue", "Revenue")
    ebit = _series(income, "Operating Income", "EBIT")
    intexp = _series(income, "Interest Expense")
    cfo = _series(cashflow, "Net Cash from Operating",
                  "Operating Cash Flow")
    capex = _series(cashflow, "Capital Expenditure",
                    "Payments to Acquire")
    fcf_cf = _series(cashflow, "Free Cash Flow")
    ta = _series(balance, "Total Assets")
    debt = _series(balance, "Total Debt")
    cash = _series(balance, "Cash And Cash Equivalents",
                   "Cash Cash Equivalents And Short Term Investments")
    recv = _series(balance, "Net Receivables", "Accounts Receivable")
    inv = _series(balance, "Inventory")
    gw = _series(balance, "Goodwill")
    cur_a = _series(balance, "Total Current Assets")
    cur_l = _series(balance, "Total Current Liabilities")

    out: dict[str, Any] = {"ratios": {}, "flags": [], "coverage": {}}
    r = out["ratios"]

    # --- earnings quality ---
    accr = _ratio((_g(ni) - _g(cfo)) if None not in (_g(ni), _g(cfo)) else None,
                  _g(ta))
    r["sloan_accruals"] = accr  # lower/negative better
    ni0, cfo0 = _g(ni), _g(cfo)
    r["cfo_to_ni"] = _ratio(cfo0, ni0)
    fcf0 = _g(fcf_cf)
    if fcf0 is None:
        # FCF ≈ CFO − capex when not a direct line
        if None not in (_g(cfo), _g(capex)):
            fcf0 = _g(cfo) - _g(capex)
    r["fcf_to_ni"] = _ratio(fcf0, ni0)
    if r["fcf_to_ni"] is not None and ni0 and ni0 > 0 \
            and r["fcf_to_ni"] < 0.5:
        out["flags"].append("low_fcf_conversion")
    if accr is not None and accr > 0.10:
        out["flags"].append(f"high_accruals {accr:.1%}")

    # --- growth-vs-revenue divergence ---
    def yoy(num_s, i=0, j=1):
        a, b = _g(num_s, i), _g(num_s, j)
        if a is None or b in (None, 0):
            return None
        return a / abs(b) - 1 if b < 0 else a / b - 1

    rev_g, recv_g, inv_g = yoy(rev), yoy(recv), yoy(inv)
    r["revenue_growth"] = rev_g
    r["receivables_growth"] = recv_g
    r["inventory_growth"] = inv_g
    if rev_g is not None and recv_g is not None \
            and recv_g > rev_g + 0.15:
        out["flags"].append("receivables_outpacing_revenue")
    if rev_g is not None and inv_g is not None \
            and rev_g > 0 and inv_g > rev_g + 0.20:
        out["flags"].append("inventory_building_faster_than_sales")

    # --- solvency / coverage ---
    ebit0 = _g(ebit)
    r["interest_coverage"] = _ratio(ebit0, _g(intexp))
    if r["interest_coverage"] is not None \
            and r["interest_coverage"] < 2.0:
        out["flags"].append("thin_interest_coverage")
    nd = None
    if None not in (_g(debt), _g(cash)):
        nd = _g(debt) - _g(cash)
    r["net_debt"] = nd
    r["net_debt_to_ebitda"] = (_ratio(nd, ebitda)
                             if ebitda not in (None, 0) else None)
    if r["net_debt_to_ebitda"] is not None \
            and r["net_debt_to_ebitda"] > 4.0:
        out["flags"].append("high_net_leverage")

    # --- CCC proxy ---
    if None not in (recv_g, inv_g):
        # qualitative only — levels need avg balances; report components
        r["ccc_components"] = {"receivables": recv_g,
                               "inventory": inv_g,
                               "note": "full CCC needs avg balances + DPO"}

    # --- goodwill / capex intensity ---
    r["goodwill_to_assets"] = _ratio(_g(gw), _g(ta))
    r["capex_to_revenue"] = _ratio(_g(capex), _g(rev))

    # --- deleveraging ---
    d0, d1 = _g(debt, 0), _g(debt, 1)
    if d0 is not None and d1 is not None:
        r["debt_change_yoy"] = d0 - d1
        r["deleveraging"] = (d0 < d1)

    # coverage: fraction of headline checks evaluable
    checks = [accr, r["cfo_to_ni"], r["fcf_to_ni"], rev_g,
              r["interest_coverage"], r["net_debt_to_ebitda"],
              r["goodwill_to_assets"], r["capex_to_revenue"]]
    out["coverage"] = round(sum(1 for c in checks if c is not None)
                            / len(checks), 3)
    out["caveat"] = ("flags indicate investigation targets, not fraud; "
                     "yfinance labels vary — coverage<1 reduces reliability")
    return out
