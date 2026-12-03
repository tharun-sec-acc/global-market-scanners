"""Opportunity scoring — transparent, configurable, reproducible.

Composite of named pillars, each 0-100 with a written rule. Weights live in
``apex/scoring_weights.json`` (or defaults below) — NOT claimed optimal, just
documented starting values that can be tuned per segment (SME vs largecap).

States: WATCH / WAIT / SETUP_FORMING / CONFIRMED_SETUP / INVALIDATED / AVOID.
Every score row stores its component breakdown + missing info so a human can
reproduce the number.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from apex.models import OpportunityState

DEFAULT_WEIGHTS: dict[str, float] = {
    "quality": 0.15,
    "growth": 0.12,
    "valuation": 0.10,
    "technical_setup": 0.18,
    "momentum": 0.12,
    "event_quality": 0.08,
    "market_confirmation": 0.05,
    "liquidity": 0.08,
    "governance": 0.07,
    "risk": 0.05,
}

_WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "scoring_weights.json"


def load_weights(path: Path | None = None) -> dict[str, float]:
    p = path or _WEIGHTS_PATH
    if p.exists():
        data = json.loads(p.read_text())
        w = {k: float(v) for k, v in data.items()}
        total = sum(w.values())
        return {k: v / total for k, v in w.items()}
    return dict(DEFAULT_WEIGHTS)


def _clip(x: float | None, lo: float = 0.0, hi: float = 100.0) -> float:
    if x is None:
        return 50.0  # neutral when data missing — flagged in missing_info
    return max(lo, min(hi, x))


def score_quality(fund: dict | None) -> tuple[float, list[str]]:
    """Profitability, leverage, cash-flow quality."""
    if not fund:
        return 50.0, ["no_fundamentals"]
    pts, miss = 0.0, []
    roe = fund.get("roe")
    if roe is None:
        miss.append("roe")
    else:
        pts += _clip(roe * 200, 0, 40)  # 20% ROE -> 40pts
    de = fund.get("debt_equity")
    if de is None:
        miss.append("debt_equity")
    else:
        pts += _clip(30 - de * 10, 0, 30)  # D/E 0 -> 30, 3 -> 0
    pm = fund.get("profit_margin")
    if pm is None:
        miss.append("profit_margin")
    else:
        pts += _clip(pm * 100, 0, 20)
    fcf, ni = fund.get("fcf"), fund.get("net_income_ttm")
    if fcf is None:
        miss.append("fcf")
    elif ni and ni > 0:
        pts += 10 if fcf > 0 else 0
    return _clip(pts), miss


def score_growth(fund: dict | None) -> tuple[float, list[str]]:
    if not fund:
        return 50.0, ["no_fundamentals"]
    pts, miss = 0.0, []
    rg = fund.get("revenue_growth")
    eg = fund.get("earnings_growth")
    if rg is None:
        miss.append("revenue_growth")
    else:
        pts += _clip(rg * 150, 0, 50)
    if eg is None:
        miss.append("earnings_growth")
    else:
        pts += _clip(eg * 150, 0, 50)
    return _clip(pts), miss


def score_valuation(fund: dict | None, sector_pe_median: float | None = None) -> tuple[float, list[str]]:
    """Cheaper vs own history/sector = higher. Neutral without data."""
    if not fund:
        return 50.0, ["no_fundamentals"]
    pts, miss = 0.0, []
    pe = fund.get("pe_ratio")
    if pe is None or pe <= 0:
        miss.append("pe_ratio")
    else:
        # heuristic: PE<15 -> ~100, PE>40 -> ~25
        pts += _clip(100 - (pe - 10) * 2.2, 0, 100) * 0.8
    pb = fund.get("pb_ratio")
    if pb is None:
        miss.append("pb_ratio")
    elif pb > 0:
        pts += _clip(60 - pb * 6, 0, 60) * 0.2  # small weight inside pillar
    return _clip(pts), miss


def score_technical(sig: dict | None) -> tuple[float, list[str]]:
    """Trend + structure + volatility-contraction setup quality."""
    if not sig:
        return 50.0, ["no_price_data"]
    pts, miss = 0.0, []
    pts += 15 if sig.get("above_sma200") else 0
    pts += 10 if sig.get("above_sma50") else 0
    pts += min(15, (sig.get("ema_stack") or 0) * 5)
    mom = sig.get("mom_12_1")
    if mom is None:
        miss.append("mom_12_1")
    else:
        pts += _clip(50 + mom * 200, 0, 20)
    rsi = sig.get("rsi14")
    if rsi is not None:
        # reward healthy momentum, penalize extreme overbought slightly
        pts += 10 if 45 <= rsi <= 70 else (5 if rsi < 45 else 0)
    vc = sig.get("vol_contract")
    if vc is not None and vc < 0.8:
        pts += 10  # volatility coil
    if sig.get("donchian_breakout"):
        pts += 10
    d52 = sig.get("dist_52w_high")
    if d52 is not None and -0.15 <= d52 <= 0:
        pts += 5  # near highs but not extended
    return _clip(pts), miss


def score_momentum(sig: dict | None) -> tuple[float, list[str]]:
    if not sig:
        return 50.0, ["no_price_data"]
    pts = 0.0
    for key, w in [("ret_21d", 30), ("ret_63d", 40), ("rs_63d", 30)]:
        v = sig.get(key)
        if v is None:
            continue
        pts += _clip(50 + v * 300, 0, w)
    return _clip(pts), []


def score_event(events: list[dict] | None) -> tuple[float, list[str]]:
    """Best recent event quality for this security (0 if none)."""
    if not events:
        return 50.0, []
    best = max(events, key=lambda e: (e.get("materiality", 0) * e.get("confidence", 0)))
    pts = _clip(
        best.get("materiality", 0) * 60
        + best.get("confidence", 0) * 40
        + (10 if best.get("direction") == "positive" else -10 if best.get("direction") == "negative" else 0),
        0, 100,
    )
    return pts, []


def score_market_confirmation(regime: str | None, sig: dict | None) -> tuple[float, list[str]]:
    if regime is None:
        return 50.0, ["no_regime"]
    table = {
        "strong_bull": 90, "weak_bull": 70, "sideways": 50,
        "high_vol": 40, "bear": 20, "panic": 10,
    }
    base = table.get(regime, 50)
    # For long setups, bull regimes confirm; high_vol/bear penalize.
    return float(base), []


def score_liquidity(fund: dict | None, sig: dict | None,
                    avg_turnover_cr: float | None = None) -> tuple[float, list[str]]:
    pts, miss = 0.0, []
    rvol = (sig or {}).get("rvol20")
    if rvol is not None and rvol > 0:
        pts += _clip(60 + min(rvol, 3) * 10, 0, 30)
    av = (fund or {}).get("average_volume")
    if av is None:
        miss.append("avg_volume")
    elif av > 1_000_000:
        pts += 40
    elif av > 200_000:
        pts += 25
    elif av > 50_000:
        pts += 10
    else:
        pts += 0
    if avg_turnover_cr is not None:
        pts += _clip(avg_turnover_cr * 4, 0, 30)
    return _clip(pts), miss


def score_governance(fund: dict | None, flags: dict | None = None) -> tuple[float, list[str]]:
    if not fund:
        return 50.0, ["no_fundamentals"]
    pts = 50.0
    fl = (fund.get("flags") or {}) if isinstance(fund, dict) else {}
    reds = fl.get("red_flags", []) if isinstance(fl, dict) else []
    pts -= min(30, 10 * len(reds))
    inst = fund.get("institution_ownership")
    if inst is not None:
        pts += 10 if 0.2 < inst < 0.9 else 0
    sh = fund.get("short_pct_float")
    if sh is not None and sh > 0.2:
        pts -= 10
    return _clip(pts), []


def score_risk(sig: dict | None, fund: dict | None) -> tuple[float, list[str]]:
    """Higher = safer. Volatility, beta, drawdown-ish proxies."""
    pts, miss = 100.0, []
    if sig:
        atr_pct = sig.get("atr_pct")
        if atr_pct is None:
            miss.append("atr_pct")
        else:
            pts -= min(40, atr_pct * 3)  # 5% daily ATR -> -15
        d52 = sig.get("dist_52w_high")
        if d52 is not None and d52 < -0.4:
            pts -= 15  # far below highs = downtrend risk
    if fund:
        beta = fund.get("beta")
        if beta is not None:
            pts -= max(0.0, (beta - 1.0)) * 15
        de = fund.get("debt_equity")
        if de is not None and de > 1.5:
            pts -= 10
    return _clip(pts), miss


PILLAR_FNS = {
    "quality": score_quality,
    "growth": score_growth,
    "valuation": score_valuation,
    "technical_setup": score_technical,
    "momentum": score_momentum,
    "event_quality": score_event,
    "market_confirmation": score_market_confirmation,
    "liquidity": score_liquidity,
    "governance": score_governance,
    "risk": score_risk,
}


def determine_state(composite: float, components: dict[str, float],
                    invalidation_hit: bool = False) -> OpportunityState:
    """Map composite + key pillars to an explicit state."""
    if invalidation_hit:
        return OpportunityState.INVALIDATED
    tech = components.get("technical_setup", 50)
    mom = components.get("momentum", 50)
    mkt = components.get("market_confirmation", 50)
    liq = components.get("liquidity", 50)
    if composite < 35 or (tech < 30 and mkt < 40):
        return OpportunityState.AVOID
    if composite >= 70 and tech >= 65 and mom >= 55 and mkt >= 50 and liq >= 40:
        return OpportunityState.CONFIRMED_SETUP
    if composite >= 55 and tech >= 55:
        return OpportunityState.SETUP_FORMING
    if composite >= 40:
        return OpportunityState.WATCH
    return OpportunityState.WAIT


def score_security(
    *,
    fund: dict | None = None,
    sig: dict | None = None,
    events: list[dict] | None = None,
    regime: str | None = None,
    avg_turnover_cr: float | None = None,
    weights: dict[str, float] | None = None,
    invalidation_hit: bool = False,
    horizon: str = "30-60d",
) -> dict[str, Any]:
    """Full opportunity score. Returns dict ready for SignalScore row."""
    w = weights or load_weights()
    components: dict[str, float] = {}
    missing: list[str] = []

    # Pillar inputs differ; call each with its slice.
    fn_inputs = {
        "quality": (fund,),
        "growth": (fund,),
        "valuation": (fund,),
        "technical_setup": (sig,),
        "momentum": (sig,),
        "event_quality": (events,),
        "market_confirmation": (regime, sig),
        "liquidity": (fund, sig, avg_turnover_cr),
        "governance": (fund,),
        "risk": (sig, fund),
    }
    for name, fn in PILLAR_FNS.items():
        try:
            val, miss = fn(*fn_inputs[name])
        except Exception:  # noqa: BLE001 - a pillar must never kill scoring
            val, miss = 50.0, ["pillar_error"]
        components[name] = round(_clip(val), 2)
        missing.extend(miss)

    composite = round(
        sum(components[k] * w.get(k, 0.0) for k in components), 2
    )
    state = determine_state(composite, components, invalidation_hit)
    return {
        "opportunity_score": composite,
        "components": components,
        "state": state.value,
        "missing_info": sorted(set(missing)),
        "weights": w,
        "horizon": horizon,
        "model_version": "score_v1",
    }
