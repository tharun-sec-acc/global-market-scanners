"""Cross-market intelligence — relationship engine + transmission.

Relationships are stored with evidence and confidence. We seed well-known
transmission channels (crude→Indian aviation/paint/OMC, US tech capex→Indian
EMS, USD/INR→exporters/importers, metal prices→Indian metal producers) as
``rel_type`` = commodity/currency/sector-pair links at SECTOR level first;
security-level links are added only when evidence exists (never inferred from
keyword similarity alone).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import (Event, EventSecurity, ListingStatus,
                         Relationship, Security)

log = get_logger("apex.intelligence.cross_market")

# Seed transmission map: source theme -> affected (market, sector keywords).
# direction: +1 means source-up is good for target; -1 inverse.
TRANSMISSION = [
    {
        "name": "crude_to_india_downstream",
        "source": {"kind": "commodity", "key": "crude"},
        "target_markets": ["IN"],
        "target_sectors": ["Aviation", "Paints", "Oil Marketing", "Logistics",
                           "Tyres", "Plastics"],
        "direction": -1,  # crude up hurts these
        "mechanism": "input cost pass-through lag",
        "confidence": 0.7,
        "evidence": "well-documented cost channel; sector-level, not firm-level",
    },
    {
        "name": "crude_to_india_upstream",
        "source": {"kind": "commodity", "key": "crude"},
        "target_markets": ["IN"],
        "target_sectors": ["Oil & Gas", "Oil Exploration", "Gas"],
        "direction": +1,
        "mechanism": "realisation uplift for upstream producers",
        "confidence": 0.7,
        "evidence": "documented; ONGC/OIL-type exposure",
    },
    {
        "name": "usd_inr_to_exporters",
        "source": {"kind": "currency", "key": "USDINR"},
        "target_markets": ["IN"],
        "target_sectors": ["IT Services", "Pharma", "Textiles", "Gem & Jewellery",
                           "Auto Ancillary"],
        "direction": +1,  # INR depreciation (USDINR up) helps exporters
        "mechanism": "revenue translation + competitiveness",
        "confidence": 0.75,
        "evidence": "standard FX exposure channel",
    },
    {
        "name": "usd_inr_to_importers",
        "source": {"kind": "currency", "key": "USDINR"},
        "target_markets": ["IN"],
        "target_sectors": ["Airlines", "Paints", "FMCG", "Consumer Durables",
                           "Oil Marketing"],
        "direction": -1,
        "mechanism": "input cost inflation for importers",
        "confidence": 0.7,
        "evidence": "standard FX exposure channel",
    },
    {
        "name": "us_tech_capex_to_india_ems",
        "source": {"kind": "theme", "key": "us_semis_capex"},
        "target_markets": ["IN"],
        "target_sectors": ["Electronics Manufacturing", "Capital Goods",
                           "Electronic Components"],
        "direction": +1,
        "mechanism": "India EMS/apple-supply-chain order flow",
        "confidence": 0.6,
        "evidence": "PLI-linked capacity build-out; firm-level links need evidence",
    },
    {
        "name": "us_rates_to_india_financials",
        "source": {"kind": "macro", "key": "us_10y_yield"},
        "target_markets": ["IN", "US"],
        "target_sectors": ["Banks", "NBFC", "Insurance", "Realty"],
        "direction": +1,  # rising rate expectations can help NIM near-term
        "mechanism": "global rate cycle -> domestic rate expectations",
        "confidence": 0.55,
        "evidence": "correlation-based; regime dependent",
    },
    {
        "name": "gold_to_india_jewellers",
        "source": {"kind": "commodity", "key": "gold"},
        "target_markets": ["IN"],
        "target_sectors": ["Gem & Jewellery", "Consumer Durables"],
        "direction": -1,  # gold up = input cost up for jewellers (mixed)
        "mechanism": "bullion cost vs. demand hedge",
        "confidence": 0.5,
        "evidence": "mixed sign historically; low confidence",
    },
    {
        "name": "global_metals_to_india_metals",
        "source": {"kind": "commodity", "key": "metals"},
        "target_markets": ["IN"],
        "target_sectors": ["Metals", "Mining", "Aluminium", "Steel"],
        "direction": +1,
        "mechanism": "LME/global benchmark pass-through",
        "confidence": 0.75,
        "evidence": "documented benchmark linkage",
    },
]


def seed_relationships() -> int:
    """Persist the seed transmission map as Relationship rows (idempotent)."""
    n = 0
    with SessionLocal() as s:
        for spec in TRANSMISSION:
            exists = s.execute(
                select(Relationship).where(
                    Relationship.mechanism == spec["mechanism"]
                )
            ).scalar_one_or_none()
            if exists:
                continue
            s.add(
                Relationship(
                    rel_type="transmission",
                    mechanism=spec["mechanism"],
                    direction="positive" if spec["direction"] > 0 else "negative",
                    confidence=spec["confidence"],
                    source="apex.seed_map",
                    evidence={
                        "name": spec["name"],
                        "source_theme": spec["source"],
                        "target_sectors": spec["target_sectors"],
                        "target_markets": spec["target_markets"],
                        "note": spec["evidence"],
                    },
                )
            )
            n += 1
        s.commit()
    return n


@dataclass
class TransmissionHit:
    security_id: str
    symbol: str
    direction: str
    mechanism: str
    confidence: float
    source_event_id: str | None = None


def affected_securities_for_event(event: Event) -> list[TransmissionHit]:
    """Given an event, find securities it may transmit to via the map.

    Only sector-level transmission is claimed — each hit is labelled with its
    mechanism and confidence so downstream scoring can discount it.
    """
    hits: list[TransmissionHit] = []
    if not event.sector and event.event_type.value not in {
        "commodity_move", "policy_change", "geopolitical",
    }:
        return hits

    text = f"{event.headline} {event.summary}".lower()
    with SessionLocal() as s:
        rels = s.execute(select(Relationship)).scalars().all()
        secs = s.execute(
            select(Security).where(
                Security.status == ListingStatus.ACTIVE)
        ).scalars().all()

        sector_of_sec = {
            sec.security_id: (sec.sector or "") for sec in secs
        }
        for rel in rels:
            ev = rel.evidence or {}
            targets = ev.get("target_sectors", [])
            markets = set(ev.get("target_markets", []))
            for sec in secs:
                sec_sector = (sec.sector or "").lower()
                if not sec_sector:
                    continue
                if markets and sec.country not in markets:
                    continue
                if any(t.lower() in sec_sector or sec_sector in t.lower()
                       for t in targets):
                    hits.append(
                        TransmissionHit(
                            security_id=sec.security_id,
                            symbol=sec.symbol,
                            direction=rel.direction,
                            mechanism=rel.mechanism,
                            confidence=rel.confidence * event.materiality,
                            source_event_id=event.event_id,
                        )
                    )
    # dedupe by security, keep max confidence
    best: dict[str, TransmissionHit] = {}
    for h in hits:
        cur = best.get(h.security_id)
        if cur is None or h.confidence > cur.confidence:
            best[h.security_id] = h
    return list(best.values())
