"""'What changed?' — the intelligence half of the morning briefing.

Summarizes verified recent events (last N hours) grouped by category,
plus events touching the screened symbols. Kept strictly separate from
the 'what should we do' decision — interesting events never become
recommendations by themselves.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select

from apex.db import SessionLocal
from apex.models import Event, EventSecurity, Security, VerificationStatus

_TYPE_GROUPS = {
    "orders_contracts": {"order_win", "contract_award", "new_customer",
                         "government_tender"},
    "ownership_insider": {"promoter_buy", "promoter_sell", "insider_buy",
                          "insider_sell", "bulk_deal", "block_deal",
                          "ownership_change", "share_pledge",
                          "pledge_reduction"},
    "governance_management": {"mgmt_change", "auditor_resignation",
                              "regulatory_action", "litigation"},
    "results": {"earnings_surprise", "margin_expansion",
                "margin_contraction", "cashflow_deterioration"},
    "corporate": {"ma_activity", "fundraising", "debt_reduction",
                  "capacity_expansion", "new_facility", "product_launch",
                  "regulatory_approval"},
    "macro_policy": {"policy_change", "sector_development",
                     "geopolitical", "commodity_move", "supply_chain"},
}

_GROUP_OF = {t: g for g, ts in _TYPE_GROUPS.items() for t in ts}


def intelligence_summary(*, hours: int = 48, market: str | None = None,
                         symbols: list[str] | None = None,
                         per_group: int = 3) -> dict[str, Any]:
    """Recent-event digest for the briefing's 'what changed' section."""
    since = datetime.utcnow() - timedelta(hours=hours)
    country = market.upper() if market else None
    with SessionLocal() as s:
        q = select(Event).where(
            (Event.published_at >= since) |
            (Event.event_date >= since)).order_by(
            Event.published_at.desc().nullslast())
        if country:
            q = q.where(Event.country == country)
        events = s.execute(q.limit(500)).scalars().all()

        # symbol-scoped events for screened names
        touched: list[dict] = []
        if symbols:
            symset = {x.upper() for x in symbols}
            links = s.execute(
                select(EventSecurity.event_id, Security.symbol)
                .join(Security,
                      EventSecurity.security_id == Security.security_id)
                .where(Security.symbol.in_(symset))).all()
            ev_ids = {eid for eid, _ in links}
            sym_by_ev = {}
            for eid, sym in links:
                sym_by_ev.setdefault(eid, sym)
            for ev in events:
                if ev.event_id in ev_ids:
                    touched.append({
                        "event_id": ev.event_id,
                        "type": ev.event_type.value,
                        "headline": ev.headline[:200],
                        "symbol": sym_by_ev.get(ev.event_id),
                        "materiality": ev.materiality,
                        "direction": ev.direction,
                        "verification": ev.verification.value,
                        "published_at": str(ev.published_at
                                             or ev.event_date)})

    groups: dict[str, list[dict]] = {}
    for ev in events:
        g = _GROUP_OF.get(ev.event_type.value, "other")
        if len(groups.setdefault(g, [])) >= per_group:
            continue
        groups[g].append({
            "type": ev.event_type.value,
            "headline": ev.headline[:200],
            "materiality": round(ev.materiality, 3),
            "direction": ev.direction,
            "verification": ev.verification.value,
            "source_tier": ev.source_tier.value,
            "published_at": str(ev.published_at or ev.event_date),
            "country": ev.country,
            "sector": ev.sector})

    verified = sum(1 for e in events
                   if e.verification in (VerificationStatus.MULTI_SOURCE,
                                         VerificationStatus.OFFICIALLY_CONFIRMED))
    return {
        "hours": hours, "market": country, "n_events": len(events),
        "n_verified": verified,
        "unverified_note": ("events marked unverified/single_source are "
                            "reported, not endorsed"),
        "groups": groups,
        "touched_symbols": touched[:20],
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }


__all__ = ["intelligence_summary"]
