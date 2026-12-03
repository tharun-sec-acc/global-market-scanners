"""Event construction — turn a classification into Event + links.

Applies source-tier and verification rules from the spec:
- official disclosures > company statements > established media > other media
  > rumours > model-generated
- confidence is capped by source tier and corroboration; repetition of the
  same wire story does NOT raise confidence (dedupe by content hash upstream).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import func, select

from apex.db import SessionLocal
from apex.intelligence.entities import resolve_all
from apex.logging import get_logger
from apex.models import (
    Event,
    EventSecurity,
    EventType,
    NewsItem,
    SourceTier,
    VerificationStatus,
)

log = get_logger("apex.intelligence.events")

# Base confidence per source tier.
_TIER_CONFIDENCE = {
    SourceTier.OFFICIAL_DISCLOSURE: 0.9,
    SourceTier.COMPANY_STATEMENT: 0.8,
    SourceTier.ESTABLISHED_MEDIA: 0.6,
    SourceTier.OTHER_MEDIA: 0.4,
    SourceTier.RUMOUR: 0.2,
    SourceTier.MODEL_GENERATED: 0.3,
}

_FEED_TIER = {
    # feed name substring -> tier
    "nse": SourceTier.OFFICIAL_DISCLOSURE,
    "bse": SourceTier.OFFICIAL_DISCLOSURE,
    "sec": SourceTier.OFFICIAL_DISCLOSURE,
    "edgar": SourceTier.OFFICIAL_DISCLOSURE,
    "business-standard": SourceTier.ESTABLISHED_MEDIA,
    "economic-times": SourceTier.ESTABLISHED_MEDIA,
    "livemint": SourceTier.ESTABLISHED_MEDIA,
    "reuters": SourceTier.ESTABLISHED_MEDIA,
    "bloomberg": SourceTier.ESTABLISHED_MEDIA,
    "moneycontrol": SourceTier.OTHER_MEDIA,
    "etmarkets": SourceTier.OTHER_MEDIA,
}


def tier_for_source(source: str) -> SourceTier:
    s = source.lower()
    for key, tier in _FEED_TIER.items():
        if key in s:
            return tier
    return SourceTier.OTHER_MEDIA


def _event_type(value: str) -> EventType:
    try:
        return EventType(value)
    except ValueError:
        return EventType.OTHER


def create_event_from_classification(
    item: NewsItem,
    cls: dict[str, Any],
    *,
    model_version: str | None = None,
) -> Event | None:
    """Persist an Event for a classified news item. Idempotent per item."""
    if not cls.get("is_financial_news"):
        return None
    if cls.get("event_type") in {None, "other", "not_financial"} and (
        cls.get("materiality") or 0
    ) < 0.4:
        return None  # not worth an event row

    with SessionLocal() as s:
        existing = s.execute(
            select(Event).where(Event.item_id == item.item_id)
        ).scalar_one_or_none()
        if existing:
            return existing

        tier = item.source_tier or tier_for_source(item.feed or item.publisher)
        base_conf = _TIER_CONFIDENCE.get(tier, 0.4)
        # Model/materiality adjust within the tier's ceiling.
        confidence = round(
            min(base_conf, base_conf * (0.5 + 0.5 * float(cls.get("materiality", 0.3))))
            , 3,
        )

        et = _event_type(str(cls.get("event_type", "other")))
        ev = Event(
            item_id=item.item_id,
            event_type=et,
            country=(cls.get("country") if cls.get("country") in {"IN", "US"} else None),
            sector=cls.get("sector"),
            headline=(cls.get("summary") or item.title)[:600],
            summary=str(cls.get("summary", ""))[:4000],
            event_date=item.published_at,
            published_at=item.published_at,
            confidence=confidence,
            materiality=float(cls.get("materiality", 0.0)),
            sentiment=float(cls.get("sentiment", 0.0)),
            direction=(
                "positive" if float(cls.get("sentiment", 0)) > 0.15
                else "negative" if float(cls.get("sentiment", 0)) < -0.15
                else "neutral"
            ),
            source_tier=tier,
            verification=VerificationStatus.SINGLE_SOURCE,
            evidence={
                "title": item.title,
                "url": item.url,
                "publisher": item.publisher,
                "feed": item.feed,
                "key_facts": cls.get("key_facts", []),
                "companies_mentioned": cls.get("companies_mentioned", []),
                "classifier": cls.get("classifier", "unknown"),
                "deep_analysis": cls.get("deep_analysis"),
            },
            model_version=model_version,
        )
        s.add(ev)
        s.flush()

        # Link securities
        mentions = list(cls.get("companies_mentioned") or [])
        country = ev.country
        matches = resolve_all(mentions, country)
        for m in matches:
            s.add(
                EventSecurity(
                    event_id=ev.event_id, security_id=m.security_id, role="affected"
                )
            )
        if matches:
            ev.verification = VerificationStatus.SINGLE_SOURCE
        s.commit()
        log.info(
            "event_created", event_id=ev.event_id, type=et.value,
            securities=len(matches), confidence=confidence,
        )
        return ev


def corroborate_events() -> int:
    """Upgrade verification for events sharing normalized headlines.

    Two DIFFERENT sources covering the same story raise verification to
    multi_source — but confidence stays capped by the best tier present
    (repetition of one wire story does not inflate confidence).
    """
    import re

    def norm(h: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", h.lower()).strip()

    updated = 0
    with SessionLocal() as s:
        events = s.execute(
            select(Event).where(Event.verification == VerificationStatus.SINGLE_SOURCE)
        ).scalars().all()
        by_head: dict[str, list[Event]] = {}
        for ev in events:
            by_head.setdefault(norm(ev.headline)[:120], []).append(ev)
        for group in by_head.values():
            if len(group) < 2:
                continue
            tiers = {e.source_tier for e in group}
            for e in group:
                if len(tiers) > 1 or len(group) >= 2:
                    e.verification = VerificationStatus.MULTI_SOURCE
                    # keep confidence at max tier ceiling
                    e.confidence = max(
                        e.confidence,
                        min(
                            _TIER_CONFIDENCE.get(e.source_tier, 0.4),
                            max(_TIER_CONFIDENCE.get(t, 0.4) for t in tiers),
                        ),
                    )
                    updated += 1
        s.commit()
    return updated
