"""Evidence-based company research report — spec Part 12E.

Produces a structured 17-section report for one security. Every section
carries a ``kind`` tag so consumers can distinguish:

- ``fact``      — directly observed data (filings, prices, disclosures)
- ``calculated``— deterministic metric output (ratios, scores, models)
- ``assumption``— analyst/model input that could reasonably differ
- ``interpretation``— narrative judgment; weakest evidence tier
- ``unavailable``— section could not be populated; reported, not hidden

Sections follow the spec's 17-point structure. The report is assembled
from stored data only (DB + parquet prices); live yfinance calls are
opt-in via ``include_live=True`` so report generation stays reproducible.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import desc, select

from apex.db import SessionLocal
from apex.models import (
    Document,
    Event,
    EventSecurity,
    FundamentalSnapshot,
    Issuer,
    Prediction,
    PredictionOutcome,
    Relationship,
    Security,
    SignalScore,
)

SECTION_TITLES = [
    "business_overview", "industry_competitive_position",
    "fundamental_quality", "financial_statement_analysis", "valuation",
    "technical_condition", "relative_strength", "news_material_events",
    "ownership_governance", "sector_macro_context",
    "relevant_investment_strategies", "historical_evidence", "risk_factors",
    "contradictory_evidence", "data_quality_limitations",
    "scenario_analysis", "research_conclusion",
]


def _sec(sec: Security | None) -> dict[str, Any] | None:
    if sec is None:
        return None
    return {
        "security_id": sec.security_id, "symbol": sec.symbol,
        "name": sec.name, "country": sec.country, "exchange": sec.exchange,
        "sector": sec.sector, "industry": sec.industry,
        "asset_type": sec.asset_type.value, "segment": sec.segment.value,
        "currency": sec.currency, "status": sec.status.value,
    }


def build_report(
    security_id: str,
    *,
    include_live: bool = False,
    live_models: tuple[str, ...] = ("graham", "altman", "beneish", "dcf"),
) -> dict[str, Any]:
    """Assemble the 17-section report. Returns {"error": ...} on missing
    security rather than raising — API layer maps to 404."""
    with SessionLocal() as s:
        sec = s.get(Security, security_id)
        if sec is None:
            return {"error": "security not found", "security_id": security_id}
        issuer = s.get(Issuer, sec.issuer_id) if sec.issuer_id else None
        fund = s.execute(
            select(FundamentalSnapshot)
            .where(FundamentalSnapshot.security_id == security_id)
            .order_by(desc(FundamentalSnapshot.period_end))
            .limit(1)
        ).scalar_one_or_none()
        score = s.execute(
            select(SignalScore)
            .where(SignalScore.security_id == security_id)
            .order_by(desc(SignalScore.as_of)).limit(1)
        ).scalar_one_or_none()
        ev_rows = s.execute(
            select(Event, EventSecurity)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .where(EventSecurity.security_id == security_id)
            .order_by(desc(Event.created_at)).limit(25)
        ).all()
        preds = s.execute(
            select(Prediction, PredictionOutcome)
            .outerjoin(PredictionOutcome,
                       Prediction.prediction_id == PredictionOutcome.prediction_id)
            .where(Prediction.security_id == security_id)
            .order_by(desc(Prediction.created_at)).limit(25)
        ).all()
        rels = s.execute(
            select(Relationship).where(
                (Relationship.from_security_id == security_id)
                | (Relationship.to_security_id == security_id))
        ).scalars().all()
        docs = s.execute(
            select(Document).where(Document.security_id == security_id)
            .order_by(desc(Document.retrieved_at)).limit(25)
        ).scalars().all()

    metrics = (fund.metrics if fund else {}) or {}
    flags = metrics.get("flags") or {}
    sections: dict[str, dict[str, Any]] = {}

    # 1. business overview
    sections["business_overview"] = {
        "kind": "fact",
        "content": {
            "symbol": sec.symbol, "name": sec.name,
            "issuer": issuer.name if issuer else None,
            "exchange": sec.exchange, "country": sec.country,
            "sector": sec.sector, "industry": sec.industry,
            "asset_type": sec.asset_type.value, "segment": sec.segment.value,
            "description_available": bool(getattr(sec, "description", None)),
        },
    }

    # 2. industry & competitive position
    peer_count = None
    sections["industry_competitive_position"] = {
        "kind": "fact" if sec.sector else "unavailable",
        "content": {
            "sector": sec.sector, "industry": sec.industry,
            "peer_count_in_universe": peer_count,
            "note": "competitive-position analysis needs peer fundamentals; "
                    "universe coverage limits this to sector/industry tags",
        },
    }

    # 3. fundamental quality
    sections["fundamental_quality"] = {
        "kind": "calculated" if metrics else "unavailable",
        "content": {
            "metric_set": fund.metric_set if fund else None,
            "period_end": fund.period_end.isoformat() if fund else None,
            "source": fund.source if fund else None,
            "positives": flags.get("positives", []),
            "red_flags": flags.get("red_flags", []),
            "key_metrics": {k: metrics.get(k) for k in (
                "roe", "roa", "profit_margin", "operating_margin",
                "revenue_growth", "earnings_growth", "debt_equity",
                "current_ratio", "fcf", "dividend_yield")},
        },
    }

    # 4. financial statement analysis
    sections["financial_statement_analysis"] = {
        "kind": "calculated" if metrics else "unavailable",
        "content": {
            "available": bool(metrics),
            "note": "statement-level detail requires the factors/valuation "
                    "endpoints (live yfinance); snapshots store normalized "
                    "metrics only",
            "metrics_present": sorted(metrics.keys())[:40],
        },
    }

    # 5. valuation
    sections["valuation"] = {
        "kind": "calculated" if include_live else "unavailable",
        "content": {
            "live_models_run": list(live_models) if include_live else [],
            "note": "set include_live=true for DCF/forensic models "
                    "(slow yfinance fetch); deterministic outputs carry "
                    "their own assumptions",
        },
    }

    # 6. technical condition
    sections["technical_condition"] = {
        "kind": "calculated" if score else "unavailable",
        "content": {
            "latest_score_state": score.state.value if score else None,
            "score_as_of": score.as_of.isoformat() if score else None,
            "components": score.components if score else None,
            "regime": score.regime if score else None,
        },
    }

    # 7. relative strength
    sections["relative_strength"] = {
        "kind": "calculated" if score else "unavailable",
        "content": {
            "momentum_component": (score.components or {}).get("momentum")
            if score else None,
            "note": "full RS needs benchmark-relative returns — see "
                    "/api backtest metrics",
        },
    }

    # 8. news & material events
    sections["news_material_events"] = {
        "kind": "fact",
        "content": {
            "n_events": len(ev_rows),
            "events": [{
                "event_id": ev.event_id, "type": ev.event_type.value,
                "headline": ev.headline, "materiality": ev.materiality,
                "confidence": ev.confidence, "direction": ev.direction,
                "published_at": ev.published_at.isoformat()
                if ev.published_at else None,
                "verification": ev.verification.value,
            } for ev, _ in ev_rows[:15]],
        },
    }

    # 9. ownership & governance
    sections["ownership_governance"] = {
        "kind": "fact" if metrics else "unavailable",
        "content": {
            "institution_ownership": metrics.get("institution_ownership"),
            "short_pct_float": metrics.get("short_pct_float"),
            "governance_events": [
                e["type"] for e in sections["news_material_events"]
                ["content"]["events"]
                if e["type"] in {"promoter_buy", "promoter_sell",
                                 "insider_buy", "insider_sell",
                                 "share_pledge", "pledge_reduction",
                                 "mgmt_change", "auditor_resignation",
                                 "regulatory_action", "litigation"}],
            "note": "promoter pledging / shareholding pattern need BSE/NSE "
                    "disclosure collectors — not yet implemented",
        },
    }

    # 10. sector & macro context
    sections["sector_macro_context"] = {
        "kind": "interpretation",
        "content": {
            "sector": sec.sector, "industry": sec.industry, "country": sec.country,
            "note": "macro regime context lives in /api/regime; policy "
                    "exposures in /api/policies — cross-links not yet merged "
                    "into this section",
        },
    }

    # 11. relevant investment strategies
    sections["relevant_investment_strategies"] = {
        "kind": "calculated",
        "content": {
            "note": "strategy applicability requires running screens.py "
                    "classification + registry strategies; listed by family "
                    "below",
            "candidate_families": ["value", "quality", "momentum",
                                   "event-driven", "fundamental-change"],
        },
    }

    # 12. historical evidence
    resolved = [(p, o) for p, o in preds if o is not None]
    hits = [o.hit for _, o in resolved if o.hit is not None]
    sections["historical_evidence"] = {
        "kind": "calculated",
        "content": {
            "n_predictions": len(preds),
            "n_resolved": len(resolved),
            "hit_rate": round(sum(1 for h in hits if h) / len(hits), 3)
            if hits else None,
            "note": "ledger metrics are global; per-security sample is "
                    "usually too small for conclusions",
        },
    }

    # 13. risk factors
    rf = list(flags.get("red_flags", []))
    if metrics.get("beta") is not None:
        rf.append(f"beta={metrics['beta']}")
    sections["risk_factors"] = {
        "kind": "calculated" if (rf or metrics) else "unavailable",
        "content": {"flags": rf,
                    "high_leverage": (metrics.get("debt_equity") or 0) > 2,
                    "loss_making": (metrics.get("net_income_ttm") or 0) < 0},
    }

    # 14. contradictory evidence
    pos = flags.get("positives", [])
    neg = flags.get("red_flags", [])
    sections["contradictory_evidence"] = {
        "kind": "interpretation",
        "content": {
            "positives": pos, "red_flags": neg,
            "note": "both lists come from deterministic thresholds — "
                    "tension between them is the signal, not a bug",
        },
    }

    # 15. data quality limitations
    missing = [k for k in ("pe_ratio", "pb_ratio", "roe", "fcf",
                           "revenue_growth", "dividend_yield")
               if metrics.get(k) is None]
    sections["data_quality_limitations"] = {
        "kind": "fact",
        "content": {
            "fundamentals_snapshot_present": fund is not None,
            "metrics_missing": missing,
            "n_documents": len(docs),
            "n_events": len(ev_rows),
            "note": "yfinance .info coverage varies sharply by market; "
                    "India coverage is thinner",
        },
    }

    # 16. scenario analysis
    sections["scenario_analysis"] = {
        "kind": "assumption",
        "content": {
            "note": "scenario valuation needs analyst growth/margin "
                    "assumptions — run /valuation with explicit --growth/"
                    "--wacc and record assumptions in an experiment",
            "sensitivity_available_via": "dcf_fcff.sensitivity_per_share",
        },
    }

    # 17. research conclusion
    concl_bits = []
    if score:
        concl_bits.append(f"technical state={score.state.value} "
                          f"score={score.opportunity_score}")
    if flags.get("red_flags"):
        concl_bits.append(f"{len(flags['red_flags'])} red flag(s)")
    if flags.get("positives"):
        concl_bits.append(f"{len(flags['positives'])} positive(s)")
    sections["research_conclusion"] = {
        "kind": "interpretation",
        "content": {
            "summary": "; ".join(concl_bits) or "insufficient data for conclusion",
            "validation_gate": "RESEARCH_ONLY",
            "disclaimer": "descriptive synthesis only — no buy/sell advice; "
                          "no strategy here is validated out-of-sample",
        },
    }

    # live valuation (opt-in)
    live = None
    if include_live and sec.yf_symbol:
        try:
            live = _live_valuation(sec.yf_symbol, live_models)
            sections["valuation"]["content"]["models"] = live
            sections["valuation"]["kind"] = "calculated"
        except Exception as exc:  # noqa: BLE001
            sections["valuation"]["content"]["error"] = str(exc)

    # relationships summary (feeds section 2/10 context)
    rel_summary = [{
        "rel_type": r.rel_type, "direction": r.direction,
        "mechanism": r.mechanism, "confidence": r.confidence,
    } for r in rels[:20]]

    return {
        "security": _sec(sec),
        "generated_from": "db+parquet" + ("+yfinance" if include_live else ""),
        "sections": sections,
        "section_order": SECTION_TITLES,
        "relationships": rel_summary,
        "n_predictions": len(preds),
    }


def _live_valuation(yf_symbol: str, models: tuple[str, ...]) -> dict[str, Any]:
    """Opt-in live valuation — thin wrapper so report code stays clean."""
    import yfinance as yf

    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import valuation as val

    t = yf.Ticker(yf_symbol)
    info = t.info or {}
    snap = fund_mod.extract_metrics(info)
    out: dict[str, Any] = {}
    if "graham" in models:
        out["graham_defensive"] = val.graham_defensive(snap)
    if "dcf" in models:
        net_debt = ((snap.get("total_debt") or 0) - (snap.get("total_cash") or 0))
        out["dcf_fcff"] = val.dcf_fcff(
            fcf_ttm=snap.get("fcf"), growth_5y=0.08, wacc=0.09,
            terminal_growth=0.025, net_debt=net_debt,
            shares_out=snap.get("shares_outstanding"))
    if "ddm" in models:
        dps = info.get("trailingAnnualDividendRate")
        out["gordon_ddm"] = (val.gordon_ddm(dps, growth=0.05,
                                            required_return=0.09)
                             if dps else {"skipped": "no dividend data"})
    if "altman" in models or "beneish" in models:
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
                    except Exception:
                        return None
            return None

        def shift(df):
            return df.iloc[:, 1:] if df is not None and df.shape[1] > 1 else df

        bal, inc, cf = t.balance_sheet, t.financials, t.cashflow
        if "altman" in models:
            ca, cl = cell(bal, "Total Current Assets"), \
                cell(bal, "Total Current Liabilities")
            out["altman_z"] = val.altman_z(
                working_capital=(ca - cl) if ca is not None and cl is not None
                else None,
                total_assets=cell(bal, "Total Assets"),
                retained_earnings=cell(bal, "Retained Earnings"),
                ebit=cell(inc, "Operating Income", "EBIT"),
                market_cap_equity=info.get("marketCap") or None,
                total_liabilities=cell(
                    bal, "Total Liabilities Net Minority Interest",
                    "Total Liabilities"),
                revenue=cell(inc, "Total Revenue", "Revenue"))
        if "beneish" in models:
            out["beneish_m"] = val.beneish_m(
                inc, shift(inc), bal, shift(bal), cf, shift(cf))
    return out
