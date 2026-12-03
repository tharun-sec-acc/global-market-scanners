"""Investment-style screens — Lynch GARP, Magic Formula, quality factor.

Pure functions over a normalized metrics dict (``fundamentals.extract_metrics``
output) plus optional factor inputs. Every screen returns the *reasons* for
its verdict — a screen that cannot explain itself is not usable for research.

Methodology notes (independently implemented, not copied):

- **Lynch classification** (One Up On Wall Street): fast/steady/slow grower,
  stalwart, cyclical, turnaround, asset play — inferred from growth rates,
  PEG, margins and leverage. Classification is heuristic: categories overlap
  and the labels are priors for further research, not conclusions.
- **GARP screen**: PEG <= threshold with positive growth and sane leverage.
  Lynch used PEG ~1; we report the actual PEG and let the caller set the bar.
- **Magic Formula** (Greenblatt): rank ROC and Earnings Yield separately
  across a candidate universe, sum ranks, buy the top decile. Implemented as
  ``magic_formula_rank`` over caller-supplied {roc, earnings_yield} — the
  universe construction and PIT fundamentals are the caller's job.
- **Quality score**: composite of profitability (ROE/ROA/margins/FCF
  conversion), financial strength (leverage/liquidity) and consistency
  (growth stability). Each component is 0-100 or None; the composite reports
  coverage so missing data is visible.
"""
from __future__ import annotations

from typing import Any


def _f(m: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        v = m.get(k)
        if v is None:
            continue
        try:
            f = float(v)
            if f == f:
                return f
        except (TypeError, ValueError):
            continue
    return None


def _de(m: dict[str, Any]) -> float | None:
    """Debt/equity normalised to a ratio.

    yfinance reports ``debtToEquity`` inconsistently — sometimes a ratio
    (1.5), sometimes a percent (150). Values >10 are treated as percent.
    Extreme-but-real leverage (>1000%) would be misread; the raw value
    stays visible in evidence/assumption output.
    """
    de = _f(m, "debt_equity")
    if de is not None and de > 10:
        return de / 100.0
    return de


def peg_ratio(metrics: dict[str, Any]) -> float | None:
    """PEG = PE / earnings-growth-% (growth in percent, e.g. 12 for 12%)."""
    pe = _f(metrics, "pe_ratio", "forward_pe")
    g = _f(metrics, "earnings_growth", "revenue_growth")
    if pe is None or g is None or g <= 0:
        return None
    return pe / (g * 100.0)


def lynch_classify(metrics: dict[str, Any]) -> dict[str, Any]:
    """Classify a company into a Lynch-style category.

    Categories (Lynch Ch.6-12): fast grower (>~25% growth), steady grower
    (10-25%), slow grower (<10%), stalwart (large, ~10% grower), cyclical,
    turnaround, asset play. We return the best-fit label plus the evidence.
    """
    rg = _f(metrics, "revenue_growth")
    eg = _f(metrics, "earnings_growth")
    peg = peg_ratio(metrics)
    pe = _f(metrics, "pe_ratio")
    pb = _f(metrics, "pb_ratio")
    de = _de(metrics)
    pm = _f(metrics, "profit_margin")
    roe = _f(metrics, "roe")
    mc = _f(metrics, "market_cap")
    ni = _f(metrics, "net_income_ttm")
    evidence: dict[str, Any] = {
        "revenue_growth": rg, "earnings_growth": eg, "peg": peg,
        "pe": pe, "pb": pb, "debt_equity": de,
        "profit_margin": pm, "roe": roe, "market_cap": mc,
    }
    if ni is not None and ni < 0:
        # loss-making → turnaround candidate or cyclical bottom; cannot be
        # a growth/stalwart play under Lynch's framework
        cat = "turnaround_candidate"
        why = "negative earnings; Lynch turnaround requires identifiable cause"
    elif rg is not None and rg >= 0.25 and eg is not None and eg >= 0.20:
        cat = "fast_grower"
        why = "revenue+earnings growth >= 25%/20%"
    elif rg is not None and 0.10 <= rg < 0.25:
        cat = "steady_grower" if (mc or 0) < 5e9 else "stalwart_candidate"
        why = "moderate growth; large caps lean stalwart"
    elif rg is not None and rg < 0.10:
        cat = "slow_grower" if (peg or 99) > 1.0 else "garp_candidate"
        why = "low growth; only interesting if very cheap (PEG<=1)"
    else:
        cat = "unclassified"
        why = "insufficient growth data"
    if pb is not None and pb < 1.0 and de is not None and de < 1.0 \
            and cat in {"turnaround_candidate", "unclassified",
                        "slow_grower", "garp_candidate"}:
        cat = "asset_play_candidate"
        why = "trades below book with low leverage — possible asset play"
    return {
        "category": cat, "rationale": why, "evidence": evidence,
        "peg": peg,
        "caveat": "heuristic classification; categories are research priors",
    }


def garp_screen(
    metrics: dict[str, Any],
    *,
    max_peg: float = 1.5,
    min_growth: float = 0.10,
    max_debt_equity: float = 1.0,
) -> dict[str, Any]:
    """Lynch-inspired GARP screen with explicit pass/fail reasons."""
    checks = {
        "positive_growth": None,
        "peg_within_limit": None,
        "leverage_ok": None,
        "profitable": None,
    }
    reasons: list[str] = []
    rg = _f(metrics, "revenue_growth")
    eg = _f(metrics, "earnings_growth")
    g = eg if eg is not None else rg
    peg = peg_ratio(metrics)
    de = _de(metrics)
    pm = _f(metrics, "profit_margin")

    checks["positive_growth"] = (g is not None and g >= min_growth)
    checks["peg_within_limit"] = (peg is not None and peg <= max_peg)
    checks["leverage_ok"] = (de is not None and de <= max_debt_equity)
    checks["profitable"] = (pm is not None and pm > 0)
    if checks["positive_growth"] is False:
        reasons.append(f"growth {g} below {min_growth}")
    if checks["peg_within_limit"] is False:
        reasons.append(f"PEG {peg:.2f} above {max_peg}" if peg is not None
                       else "PEG unevaluable (missing PE or growth)")
    if checks["leverage_ok"] is False:
        reasons.append(f"D/E {de} above {max_debt_equity}")
    if checks["profitable"] is False:
        reasons.append("not profitable")
    passed = all(v is True for v in checks.values())
    return {
        "passes": passed, "checks": checks, "reasons": reasons,
        "peg": peg, "growth_used": g,
        "params": {"max_peg": max_peg, "min_growth": min_growth,
                   "max_debt_equity": max_debt_equity},
        "caveat": "screen only — GARP needs business-quality review",
    }


def magic_formula_rank(
    candidates: list[dict[str, Any]],
    *,
    top_frac: float = 0.2,
    min_roc: float | None = None,
    min_ey: float | None = None,
) -> dict[str, Any]:
    """Greenblatt Magic Formula ranking over a candidate list.

    Each candidate must supply ``symbol`` plus either ``roc``/``earnings_yield``
    or the raw inputs (``ebit``, ``invested_capital``, ``enterprise_value``)
    from which they are derived. Ranks ROC and EY separately (1=best),
    combined score = sum of ranks; lower is better. Candidates missing either
    input are excluded and counted — never silently ranked.
    """
    rows: list[dict[str, Any]] = []
    skipped = 0
    for c in candidates:
        roc = c.get("roc")
        ey = c.get("earnings_yield")
        if roc is None and c.get("ebit") is not None \
                and c.get("invested_capital") not in (None, 0):
            roc = c["ebit"] / c["invested_capital"]
        if ey is None and c.get("ebit") is not None \
                and c.get("enterprise_value") not in (None, 0):
            ey = c["ebit"] / c["enterprise_value"]
        if roc is None or ey is None:
            skipped += 1
            continue
        rows.append({"symbol": c.get("symbol", "?"), "roc": float(roc),
                     "earnings_yield": float(ey)})
    if not rows:
        return {"ranked": [], "selected": [], "skipped": skipped,
                "error": "no candidates with both ROC and EY"}
    # rank 1 = best (highest value)
    for key in ("roc", "earnings_yield"):
        order = sorted(range(len(rows)), key=lambda i: rows[i][key],
                       reverse=True)
        for rank, i in enumerate(order, start=1):
            rows[i][f"{key}_rank"] = rank
    for r in rows:
        r["combined_rank"] = r["roc_rank"] + r["earnings_yield_rank"]
        if min_roc is not None and r["roc"] < min_roc:
            r["combined_rank"] += 10_000  # effectively excluded
        if min_ey is not None and r["earnings_yield"] < min_ey:
            r["combined_rank"] += 10_000
    rows.sort(key=lambda r: r["combined_rank"])
    n_sel = max(1, int(len(rows) * top_frac))
    for i, r in enumerate(rows):
        r["selected"] = i < n_sel
    return {
        "ranked": rows, "selected": [r["symbol"] for r in rows if r["selected"]],
        "skipped": skipped, "universe_size": len(candidates),
        "params": {"top_frac": top_frac, "min_roc": min_roc, "min_ey": min_ey},
        "caveat": "ranks are only meaningful within the supplied universe; "
                  "PIT fundamentals + delisted names are the caller's duty",
    }


def quality_score(metrics: dict[str, Any]) -> dict[str, Any]:
    """Quality-factor composite (Cunningham-style): profitability,
    financial strength, consistency — each 0-100 or None.

    Components are min-max normalised against fixed reference bands (not
    fitted), so scores are comparable across time but NOT across sectors —
    sector-relative quality is a documented TODO.
    """
    def band(v: float | None, lo: float, hi: float) -> float | None:
        if v is None:
            return None
        return max(0.0, min(100.0, (v - lo) / (hi - lo) * 100.0))

    roe = _f(metrics, "roe")
    roa = _f(metrics, "roa")
    pm = _f(metrics, "profit_margin")
    om = _f(metrics, "operating_margin")
    rg = _f(metrics, "revenue_growth")
    eg = _f(metrics, "earnings_growth")
    de = _de(metrics)
    cr = _f(metrics, "current_ratio")
    fcf = _f(metrics, "fcf")
    ni = _f(metrics, "net_income_ttm")

    profitability_parts = [
        band(roe, 0.0, 0.25), band(roa, 0.0, 0.15),
        band(pm, 0.0, 0.25), band(om, 0.0, 0.30),
    ]
    profitability = _mean(profitability_parts)
    fcf_conv = (fcf / ni) if (fcf is not None and ni not in (None, 0)
                              and ni > 0) else None
    if fcf_conv is not None:
        # FCF/NI > 1 is excellent; < 0 is a red flag
        profitability_parts.append(band(fcf_conv, 0.0, 1.5))
        profitability = _mean(profitability_parts)

    strength_parts = []
    if de is not None:
        strength_parts.append(band(-de, -1.0, 0.5))  # lower D/E better
    if cr is not None:
        strength_parts.append(band(cr, 0.5, 2.5))
    strength = _mean(strength_parts)

    consistency_parts = [band(rg, -0.1, 0.3), band(eg, -0.2, 0.4)]
    consistency = _mean(consistency_parts)

    parts = {"profitability": profitability, "financial_strength": strength,
             "consistency": consistency}
    vals = [v for v in parts.values() if v is not None]
    composite = _mean(vals)
    coverage = len(vals) / 3
    return {
        "components": parts, "composite": composite,
        "coverage": round(coverage, 3),
        "grade": ("A" if composite is not None and composite >= 80
                  else "B" if composite is not None and composite >= 60
                  else "C" if composite is not None and composite >= 40
                  else "D" if composite is not None else None),
        "caveat": "fixed reference bands; sector-relative comparison needed "
                  "before cross-industry use",
    }


def _mean(vals: list[float | None]) -> float | None:
    xs = [v for v in vals if v is not None]
    return sum(xs) / len(xs) if xs else None
