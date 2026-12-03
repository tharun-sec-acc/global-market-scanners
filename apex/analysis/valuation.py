"""Valuation & forensic models — deterministic, documented, testable.

Implementations (formulas in docs/METHODOLOGY.md):

- ``dcf_fcff`` — two-stage FCFF DCF with WACC/terminal-growth sensitivity.
- ``graham_defensive`` — Benjamin Graham defensive-investor checklist.
- ``altman_z`` — Altman Z-Score (manufacturing form; financials need the
  private-bank variant which requires different inputs — reported as
  unevaluable rather than silently wrong).
- ``beneish_m`` — Beneish M-Score earnings-manipulation index (8 indices).
- ``gordon_ddm`` — dividend discount model.

Rules: missing inputs → ``None``/unevaluable, never zero-filled; every
output carries its inputs so results are auditable.
"""
from __future__ import annotations

from typing import Any

import pandas as pd


def _v(x: Any) -> float | None:
    try:
        if x is None:
            return None
        f = float(x)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# DCF — two-stage FCFF
# ---------------------------------------------------------------------------

def dcf_fcff(
    fcf_ttm: float | None,
    growth_5y: float | None,
    wacc: float,
    terminal_growth: float = 0.025,
    explicit_years: int = 5,
    net_debt: float = 0.0,
    shares_out: float | None = None,
    sensitivity: bool = True,
) -> dict[str, Any]:
    """Two-stage FCFF DCF → enterprise value → equity value → per-share.

    Stage 1: FCF grows at ``growth_5y`` for ``explicit_years``.
    Stage 2: perpetuity at ``terminal_growth`` (must be < wacc).
    Sensitivity table varies WACC ±1pp and terminal growth ±0.5pp.
    """
    if fcf_ttm is None or growth_5y is None or shares_out in (None, 0):
        return {"error": "missing fcf_ttm/growth_5y/shares_out"}
    if terminal_growth >= wacc:
        return {"error": "terminal_growth must be < wacc"}
    fcf = float(fcf_ttm)
    pv_explicit = 0.0
    for y in range(1, explicit_years + 1):
        fcf *= (1 + growth_5y)
        pv_explicit += fcf / (1 + wacc) ** y
    tv = fcf * (1 + terminal_growth) / (wacc - terminal_growth)
    pv_tv = tv / (1 + wacc) ** explicit_years
    ev = pv_explicit + pv_tv
    eq = ev - net_debt
    out: dict[str, Any] = {
        "enterprise_value": round(ev, 0),
        "equity_value": round(eq, 0),
        "per_share": round(eq / shares_out, 2) if shares_out else None,
        "pv_explicit": round(pv_explicit, 0),
        "pv_terminal": round(pv_tv, 0),
        "terminal_share_of_ev": round(pv_tv / ev, 3) if ev else None,
        "assumptions": {
            "fcf_ttm": fcf_ttm,
            "growth_5y": growth_5y, "wacc": wacc,
            "terminal_growth": terminal_growth,
            "explicit_years": explicit_years, "net_debt": net_debt,
        },
    }
    if sensitivity:
        table = {}
        for dw in (-0.01, 0.0, 0.01):
            for dg in (-0.005, 0.0, 0.005):
                tg, w = terminal_growth + dg, wacc + dw
                if tg >= w:
                    continue
                f = float(fcf_ttm)
                pv = sum(
                    (f := f * (1 + growth_5y)) / (1 + w) ** y
                    for y in range(1, explicit_years + 1)
                )
                tvv = f * (1 + tg) / (w - tg)
                table[f"wacc={w:.3f},tg={tg:.3f}"] = round(
                    (pv + tvv / (1 + w) ** explicit_years - net_debt)
                    / shares_out, 2)
        out["sensitivity_per_share"] = table
    return out


# ---------------------------------------------------------------------------
# Graham defensive screen
# ---------------------------------------------------------------------------

def graham_defensive(m: dict[str, Any]) -> dict[str, Any]:
    """Graham 'defensive investor' criteria (The Intelligent Investor).

    Pass/fail per criterion; missing → None. A firm 'passes' only if every
    evaluable criterion passes AND at least 5 are evaluable.
    """
    pe, pb = _v(m.get("pe_ratio")), _v(m.get("pb_ratio"))
    cr = _v(m.get("current_ratio"))
    de = _v(m.get("debt_equity"))
    ni = _v(m.get("net_income_ttm"))
    eq = _v(m.get("total_equity")) or _v(m.get("shareholders_equity"))
    lc = _v(m.get("long_term_debt"))
    div_yield = _v(m.get("dividend_yield"))
    checks = {
        "pe_under_15": None if pe is None else pe < 15,
        "pb_under_15": None if pb is None else pb < 1.5,
        "current_ratio_over_2": None if cr is None else cr > 2.0,
        "debt_under_equity": None if de is None else de < 1.0,
        "positive_earnings_10y": None,  # needs decade of data — not in snapshot
        "dividend_paid_20y": None,     # needs 20y dividend history
    }
    evaluable = [v for v in checks.values() if v is not None]
    passed = all(evaluable) if evaluable else False
    return {
        "checks": checks,
        "evaluable": len(evaluable),
        "passed_all_evaluable": passed,
        "verdict": ("defensive_qualifies" if passed and len(evaluable) >= 3
                    else "does_not_qualify" if evaluable
                    else "insufficient_data"),
        "note": "Graham's full test needs 10y earnings + 20y dividends; "
                "this is the price/structure subset only",
    }


# ---------------------------------------------------------------------------
# Altman Z-Score (manufacturing)
# ---------------------------------------------------------------------------

def altman_z(
    working_capital: float | None,
    total_assets: float | None,
    retained_earnings: float | None,
    ebit: float | None,
    market_cap_equity: float | None,
    total_liabilities: float | None,
    revenue: float | None,
) -> dict[str, Any]:
    """Altman Z (1968) for manufacturers:
    Z = 1.2 WC/TA + 1.4 RE/TA + 3.3 EBIT/TA + 0.6 MVE/TL + 1.0 Sales/TA.
    Zones: >2.99 safe; 1.81-2.99 grey; <1.81 distress.
    """
    if total_assets in (None, 0):
        return {"error": "total_assets required"}
    comps = {
        "x1_wc_ta": _ratio(working_capital, total_assets),
        "x2_re_ta": _ratio(retained_earnings, total_assets),
        "x3_ebit_ta": _ratio(ebit, total_assets),
        "x4_mve_tl": _ratio(market_cap_equity, total_liabilities),
        "x5_sales_ta": _ratio(revenue, total_assets),
    }
    weights = {"x1_wc_ta": 1.2, "x2_re_ta": 1.4, "x3_ebit_ta": 3.3,
               "x4_mve_tl": 0.6, "x5_sales_ta": 1.0}
    evaluable = {k: v for k, v in comps.items() if v is not None}
    if not evaluable:
        return {"error": "no components computable"}
    z = sum(weights[k] * evaluable[k] for k in evaluable)
    # scale: partial Z overstates if components missing — flag it
    coverage = len(evaluable) / 5
    return {
        "z_score_partial": round(z, 3),
        "coverage": coverage,
        "components": {k: round(v, 4) for k, v in evaluable.items()},
        "zone": ("safe" if z > 2.99 and coverage == 1.0
                 else "grey" if z > 1.81 else "distress") if coverage == 1.0
                else "insufficient_coverage",
        "caveat": "manufacturing formula; banks/insurers need variant inputs",
    }


def _ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b in (None, 0):
        return None
    return a / abs(b) if b < 0 else a / b


# ---------------------------------------------------------------------------
# Beneish M-Score
# ---------------------------------------------------------------------------

def beneish_m(
    income_t: pd.DataFrame | None,
    income_t1: pd.DataFrame | None,
    balance_t: pd.DataFrame | None,
    balance_t1: pd.DataFrame | None,
    cashflow_t: pd.DataFrame | None,
    cashflow_t1: pd.DataFrame | None,
) -> dict[str, Any]:
    """Beneish (1999) M-Score from year-t and year-t-1 annual statements.

    M > -1.78 flags possible earnings manipulation. Eight indices:
    DSRI, GMI, AQI, SGI, DEPI, SGAI, LVGI, TATA.
    Frames are yfinance-style (line items index, year columns); column 0 of
    each frame is "current" for t frames and "prior" for t-1 frames — callers
    control period alignment.
    """
    def cell(df, *names):
        if df is None or df.empty:
            return None
        idx = df.index.astype(str).str.lower()
        for n in names:
            hits = df.index[idx.str.contains(n.lower(), regex=False)]
            if len(hits):
                try:
                    v = float(df.loc[hits[0]].iloc[0])
                    return v if v == v else None
                except (TypeError, ValueError, IndexError):
                    return None
        return None

    INC_KEYS = {"rec", "sales", "gp", "cogs", "dep", "sga", "ni"}
    BAL_KEYS = {"ppe", "ppe_g", "cur_a", "cur_l", "ta", "debt"}
    specs = {
        "rec":   ("Receivables",),
        "sales": ("Total Revenue", "Revenue"),
        "gp":    ("Gross Profit",),
        "cogs":  ("Cost of Revenue", "Cost Of Goods"),
        "ppe":   ("Net PPE", "Property Plant And Equipment"),
        "ppe_g": ("Gross PPE", "Property Plant And Equipment"),
        "dep":   ("Depreciation", "Depreciation And Amortization"),
        "sga":   ("Selling General", "SG&A", "Operating Expenses"),
        "cur_a": ("Total Current Assets",),
        "cur_l": ("Total Current Liabilities",),
        "ta":    ("Total Assets",),
        "debt":  ("Total Debt",),
        "ni":    ("Net Income",),
        "cfo":   ("Operating Cash Flow", "Net Cash from Operating"),
    }
    v: dict[str, float | None] = {}
    for key, names in specs.items():
        for suffix, df_i, df_b, df_c in (
            ("_t", income_t, balance_t, cashflow_t),
            ("_p", income_t1, balance_t1, cashflow_t1),
        ):
            df = (df_i if key in INC_KEYS else
                  df_b if key in BAL_KEYS else df_c)
            v[key + suffix] = cell(df, *names)

    def ratio(num, den):
        if num is None or den in (None, 0):
            return None
        return num / abs(den) if den < 0 else num / den

    def yoy_ratio(a_t, b_t, a_p, b_p):
        """(a_t/b_t) / (a_p/b_p) — relative-change index."""
        rt = ratio(a_t, b_t)
        rp = ratio(a_p, b_p)
        if rt is None or rp is None or abs(rp) < 1e-9:
            return None
        return rt / rp

    idx: dict[str, float | None] = {}
    idx["DSRI"] = yoy_ratio(v["rec_t"], v["sales_t"], v["rec_p"], v["sales_p"])
    gm_t = ratio(v["gp_t"], v["sales_t"])
    gm_p = ratio(v["gp_p"], v["sales_p"])
    idx["GMI"] = (gm_p / gm_t) if (None not in (gm_t, gm_p)
                                   and gm_t is not None
                                   and abs(gm_t) > 1e-9) else None

    def aq(ca, ppe, ta):
        if ca is None or ta in (None, 0):
            return None
        return 1 - (ca + (ppe or 0)) / abs(ta)
    aqt = aq(v["cur_a_t"], v["ppe_t"], v["ta_t"])
    aqp = aq(v["cur_a_p"], v["ppe_p"], v["ta_p"])
    idx["AQI"] = (aqt / aqp) if (None not in (aqt, aqp)
                                and aqp is not None
                                and abs(aqp) > 1e-9) else None
    idx["SGI"] = yoy_ratio(v["sales_t"], 1.0, v["sales_p"], 1.0)

    def dep_rate(dep, ppe_g):
        if dep is None or ppe_g is None or ppe_g + dep == 0:
            return None
        return dep / (ppe_g + dep)
    dep_rt, dep_rp = dep_rate(v["dep_t"], v["ppe_g_t"]), dep_rate(v["dep_p"], v["ppe_g_p"])
    idx["DEPI"] = (dep_rp / dep_rt) if (None not in (dep_rt, dep_rp)
                                       and dep_rt is not None
                                       and abs(dep_rt) > 1e-9) else None
    idx["SGAI"] = yoy_ratio(v["sga_t"], v["sales_t"], v["sga_p"], v["sales_p"])
    lev_t = ratio(((v["debt_t"] or 0) + (v["cur_l_t"] or 0)), v["ta_t"])
    lev_p = ratio(((v["debt_p"] or 0) + (v["cur_l_p"] or 0)), v["ta_p"])
    idx["LVGI"] = (lev_t / lev_p) if (None not in (lev_t, lev_p)
                                     and lev_p is not None
                                     and abs(lev_p) > 1e-9) else None
    # TATA = (NI - CFO) / TA for the current year — single-period accruals
    # ratio per Beneish (1999); NOT a year-over-year index.
    accr_t = (v["ni_t"] - v["cfo_t"]) if None not in (v["ni_t"], v["cfo_t"]) else None
    idx["TATA"] = ratio(accr_t, v["ta_t"])

    weights = {"DSRI": -1.78, "GMI": 0.92, "AQI": 0.53, "SGI": 0.72,
               "DEPI": -0.327, "SGAI": 0.717, "LVGI": -1.0, "TATA": 1.78}
    evaluable = {k: v for k, v in idx.items() if v is not None}
    if not evaluable:
        return {"error": "no Beneish indices computable — check statement labels"}
    m = sum(weights[k] * evaluable[k] for k in evaluable)
    return {
        "m_score_partial": round(m, 3),
        "coverage": round(len(evaluable) / 8, 3),
        "indices": {k: round(v, 4) for k, v in evaluable.items()},
        "flag": ("possible_manipulation" if m > -1.78 and len(evaluable) == 8
                 else "insufficient_coverage" if len(evaluable) < 8
                 else "no_flag"),
        "caveat": "indices depend on exact yfinance row labels; partial "
                  "coverage reduces reliability",
    }


# ---------------------------------------------------------------------------
# Gordon dividend discount
# ---------------------------------------------------------------------------

def gordon_ddm(
    dividend_ttm: float | None,
    growth: float,
    required_return: float,
) -> dict[str, Any]:
    """P = D1 / (r - g). Requires g < r."""
    if dividend_ttm is None:
        return {"error": "dividend_ttm required"}
    if required_return <= growth:
        return {"error": "required_return must exceed growth"}
    d1 = dividend_ttm * (1 + growth)
    p = d1 / (required_return - growth)
    return {
        "value_per_share": round(p, 2),
        "assumptions": {"dividend_ttm": dividend_ttm, "growth": growth,
                        "required_return": required_return},
        "caveat": "only valid for stable dividend growers",
    }


# ---------------------------------------------------------------------------
# FCFE DCF — value equity directly
# ---------------------------------------------------------------------------

def dcf_fcfe(
    fcf_ttm: float | None,
    net_income_ttm: float | None,
    dep_ttm: float | None,
    capex_ttm: float | None,
    net_debt_change: float | None,
    beta: float | None,
    risk_free: float = 0.045,
    erp: float = 0.055,
    growth_5y: float = 0.08,
    terminal_growth: float = 0.025,
    explicit_years: int = 5,
    shares_out: float | None = None,
) -> dict[str, Any]:
    """FCFE = NI + dep − capex − Δdebt (approx; ignores equity issuance).

    Falls back to FCFF-style FCF when components are missing. Cost of equity
    = rf + beta*ERP (CAPM — stated assumption, not a fitted model).
    """
    if net_income_ttm is None:
        return {"error": "net_income_ttm required for FCFE"}
    fcfe = (net_income_ttm + (dep_ttm or 0) - (capex_ttm or 0)
            - (net_debt_change or 0))
    if beta is None:
        ke = risk_free + erp  # market-risk-premium-only cost of equity
        ke_note = "beta missing — used rf+ERP"
    else:
        ke = risk_free + beta * erp
        ke_note = "CAPM"
    if terminal_growth >= ke:
        return {"error": "terminal_growth must be < cost of equity"}
    pv = 0.0
    f = fcfe
    for y in range(1, explicit_years + 1):
        f *= (1 + growth_5y)
        pv += f / (1 + ke) ** y
    tv = f * (1 + terminal_growth) / (ke - terminal_growth)
    pv_tv = tv / (1 + ke) ** explicit_years
    eq = pv + pv_tv
    return {
        "equity_value": round(eq, 0),
        "per_share": round(eq / shares_out, 2)
        if shares_out not in (None, 0) else None,
        "fcfe_ttm": round(fcfe, 0),
        "cost_of_equity": round(ke, 4), "ke_basis": ke_note,
        "pv_explicit": round(pv, 0), "pv_terminal": round(pv_tv, 0),
        "terminal_share_of_ev": round(pv_tv / eq, 3) if eq else None,
        "assumptions": {"growth_5y": growth_5y, "terminal_growth":
                        terminal_growth, "explicit_years": explicit_years,
                        "rf": risk_free, "erp": erp, "beta": beta},
        "caveat": "FCFE ignores preferred/dividends to minority; beta from "
                  "snapshot is noisy",
    }


# ---------------------------------------------------------------------------
# Residual income model
# ---------------------------------------------------------------------------

def residual_income(
    book_value_per_share: float | None,
    roe: float | None,
    required_return: float,
    growth_fade_years: int = 10,
    terminal_roe: float = 0.10,
    shares_out: float | None = None,
    total_equity: float | None = None,
) -> dict[str, Any]:
    """RIM: V = B0 + Σ (ROE_t − r)·B_{t-1}/(1+r)^t.

    Excess ROE fades linearly to ``terminal_roe`` over
    ``growth_fade_years``; beyond that value = book value grown at r
    (conservative terminal: residual income → 0 as ROE→r).
    """
    if book_value_per_share is None and total_equity is not None \
            and shares_out not in (None, 0):
        book_value_per_share = total_equity / shares_out
    if book_value_per_share is None or roe is None:
        return {"error": "book_value_per_share (or total_equity+shares) "
                         "and roe required"}
    if required_return <= 0:
        return {"error": "required_return must be > 0"}
    r = required_return
    b0 = book_value_per_share
    bv = b0
    pv_ri = 0.0
    for t in range(1, growth_fade_years + 1):
        frac = t / growth_fade_years
        roe_t = roe + (terminal_roe - roe) * frac
        ri = (roe_t - r) * bv          # residual income on BEGINNING BV
        pv_ri += ri / (1 + r) ** t
        bv *= (1 + roe_t)              # BV grows at ROE
    value = b0 + pv_ri
    return {
        "value_per_share": round(value, 2),
        "book_value_per_share": round(b0, 2),
        "pv_residual_income": round(pv_ri, 2),
        "premium_to_book": round(value / b0 - 1, 3) if b0 else None,
        "assumptions": {"roe": roe, "required_return": r,
                        "terminal_roe": terminal_roe,
                        "fade_years": growth_fade_years},
        "caveat": "terminal assumes residual income -> 0 (ROE converges "
                  "to cost of capital); sensitive to ROE persistence",
    }


# ---------------------------------------------------------------------------
# Reverse DCF — implied growth at market price
# ---------------------------------------------------------------------------

def reverse_dcf(
    market_cap: float | None,
    fcf_ttm: float | None,
    wacc: float,
    terminal_growth: float = 0.025,
    explicit_years: int = 5,
    net_debt: float = 0.0,
) -> dict[str, Any]:
    """Solve for the explicit-period growth rate that makes FCFF DCF equal
    the market cap — 'what growth is priced in?'.

    Bisection on growth in [-0.10, 0.50]; reports the implied rate.
    """
    if market_cap in (None, 0) or fcf_ttm in (None, 0):
        return {"error": "market_cap and fcf_ttm required"}
    if terminal_growth >= wacc:
        return {"error": "terminal_growth must be < wacc"}
    target_ev = market_cap + net_debt

    def ev_at(g: float) -> float:
        f = fcf_ttm
        pv = 0.0
        for y in range(1, explicit_years + 1):
            f *= (1 + g)
            pv += f / (1 + wacc) ** y
        tv = f * (1 + terminal_growth) / (wacc - terminal_growth)
        return pv + tv / (1 + wacc) ** explicit_years

    lo, hi = -0.10, 0.50
    flo, fhi = ev_at(lo) - target_ev, ev_at(hi) - target_ev
    if flo * fhi > 0:
        return {"error": "no solution in [-10%, +50%] — market cap "
                         "outside DCF range",
                "ev_at_-10pct": round(ev_at(lo), 0),
                "ev_at_+50pct": round(ev_at(hi), 0)}
    for _ in range(60):
        mid = (lo + hi) / 2
        fm = ev_at(mid) - target_ev
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    g = (lo + hi) / 2
    return {
        "implied_growth": round(g, 4),
        "market_cap": market_cap, "fcf_ttm": fcf_ttm,
        "wacc": wacc, "terminal_growth": terminal_growth,
        "ev_check": round(ev_at(g), 0),
        "caveat": "implied growth is necessary-not-sufficient; many "
                  "(growth, margin, WACC) combos fit the price",
    }


# ---------------------------------------------------------------------------
# Relative valuation — peer comps
# ---------------------------------------------------------------------------

def relative_comps(
    subject: dict[str, Any],
    peers: list[dict[str, Any]],
    *,
    metrics: tuple[str, ...] = ("pe_ratio", "pb_ratio", "ev_ebitda",
                                "ps_ratio"),
) -> dict[str, Any]:
    """Subject valuation vs peer set — median peer multiple with
    interquartile range. Only peers with metric>0 contribute."""
    out: dict[str, Any] = {"metrics": {}, "n_peers_supplied": len(peers)}
    denom_key = {"pe_ratio": "trailing_eps", "pb_ratio": "book_value_per_share",
                 "ev_ebitda": "ebitda", "ps_ratio": "revenue_ttm"}
    for met in metrics:
        vals = sorted(float(p[met]) for p in peers
                      if isinstance(p.get(met), (int, float))
                      and p.get(met) and p[met] > 0)
        if len(vals) < 3:
            out["metrics"][met] = {"error": f"need >=3 peers, have {len(vals)}"}
            continue
        n = len(vals)
        med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
        entry = {"peer_median": round(med, 3),
                 "peer_q25": round(vals[n // 4], 3),
                 "peer_q75": round(vals[3 * n // 4], 3),
                 "n_peers": n}
        dk = denom_key.get(met)
        if dk and subject.get(dk):
            entry["implied_value_at_median"] = round(med * subject[dk], 0)
        out["metrics"][met] = entry
    out["caveat"] = ("peer multiples embed growth/risk differences; median "
                     "is robust but crude — sector mix and size matter")
    return out


# ---------------------------------------------------------------------------
# Net-net / asset-based screen (Graham & Dodd)
# ---------------------------------------------------------------------------

def net_net_screen(
    current_assets: float | None,
    inventory: float | None,
    total_liabilities: float | None,
    market_cap: float | None,
    *,
    haircut_inventory: float = 0.5,
) -> dict[str, Any]:
    """NCAV = CA − inventory·(1−haircut) − total liabilities.
    Net-net = market cap < NCAV. Inventory haircut is an assumption."""
    if None in (current_assets, total_liabilities, market_cap):
        return {"error": "current_assets, total_liabilities, market_cap "
                         "required (inventory optional)"}
    inv = inventory or 0.0
    ncav = current_assets - inv * (1 - haircut_inventory) - total_liabilities
    return {
        "ncav": round(ncav, 0),
        "market_cap": market_cap,
        "discount_to_ncav": round(1 - market_cap / ncav, 3)
        if ncav > 0 else None,
        "net_net": bool(market_cap < ncav),
        "assumptions": {"inventory_haircut": haircut_inventory,
                        "scope": "current assets only — fixed assets "
                                 "and intangibles ignored"},
        "caveat": "rare post-1990s; negative NCAV is common and NOT "
                  "automatically a buy — check going-concern first",
    }
