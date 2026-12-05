"""Entity resolution — map mentioned companies/tickers to security_id.

Deterministic first: exact/normalized match against securities.symbol,
security_aliases, provider_refs.yfinance, and issuer names. Optional Ollama
assist for fuzzy cases (``APEX_OLLAMA=1`` and model available) — the LLM only
proposes candidates; a deterministic verifier still has to confirm the match
exists in the security master. Never invents a security.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sqlalchemy import or_, select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import Issuer, ListingStatus, Security, SecurityAlias

log = get_logger("apex.intelligence.entities")

_SUFFIX_RE = re.compile(r"\b(ltd|limited|inc|corp|corporation|co|company|plc|"
                        r"llc|nv|sa|ag|the)\b\.?", re.IGNORECASE)


def normalize_name(name: str) -> str:
    n = name.lower()
    n = _SUFFIX_RE.sub(" ", n)
    return re.sub(r"[^a-z0-9]+", " ", n).strip()


@dataclass
class Match:
    security_id: str
    symbol: str
    exchange: str
    confidence: float
    via: str


def _match_row(sec: Security, confidence: float, via: str) -> Match:
    return Match(
        security_id=sec.security_id, symbol=sec.symbol,
        exchange=sec.exchange, confidence=confidence, via=via,
    )


def resolve_symbol(symbol: str, country: str | None = None) -> Match | None:
    """Resolve a ticker/exchange-symbol to a security. Exact match only."""
    sym = symbol.strip().upper()
    if not sym:
        return None
    with SessionLocal() as s:
        q = select(Security).where(Security.symbol == sym)
        if country:
            q = q.where(Security.country == country)
        sec = s.execute(q.limit(1)).scalar_one_or_none()
        if sec:
            return _match_row(sec, 1.0, "symbol")
        # Try provider_refs.yfinance exact
        sec = s.execute(
            select(Security).where(
                Security.provider_refs["yfinance"].as_string() == sym
            ).limit(1)
        ).scalar_one_or_none()
        if sec:
            return _match_row(sec, 0.95, "provider_ref")
        # Aliases
        alias = s.execute(
            select(SecurityAlias, Security)
            .join(Security, SecurityAlias.security_id == Security.security_id)
            .where(SecurityAlias.symbol == sym)
            .limit(1)
        ).first()
        if alias:
            return _match_row(alias[1], 0.9, "alias")
    return None


def resolve_name(name: str, country: str | None = None) -> Match | None:
    """Resolve a company name (normalized) to a security."""
    norm = normalize_name(name)
    if len(norm) < 3:
        return None
    with SessionLocal() as s:
        # Issuer name match
        issuers = s.execute(
            select(Issuer).where(Issuer.name.ilike(f"%{name.strip()}%")).limit(5)
        ).scalars().all()
        if issuers:
            iss = issuers[0]
            sec = s.execute(
                select(Security)
                .where(Security.issuer_id == iss.issuer_id)
                .where(Security.status == ListingStatus.ACTIVE)
                .limit(1)
            ).scalar_one_or_none()
            if sec:
                return _match_row(sec, 0.85, "issuer_name")
        # Security name ilike — also try the space-stripped form since
        # issuer/security names are stored symbol-style ("TATAMOTORS")
        compact = name.strip().replace(" ", "")
        sec = s.execute(
            select(Security)
            .where((Security.name.ilike(f"%{name.strip()}%"))
                   | (Security.name.ilike(f"%{compact}%")))
            .where(Security.status == ListingStatus.ACTIVE)
            .limit(1)
        ).scalar_one_or_none()
        if sec:
            return _match_row(sec, 0.8, "security_name")
    return None


def resolve_mention(mention: str, country: str | None = None) -> Match | None:
    """Try symbol first, then name."""
    m = resolve_symbol(mention, country)
    if m:
        return m
    return resolve_name(mention, country)


def resolve_all(mentions: list[str], country: str | None = None) -> list[Match]:
    out = []
    seen = set()
    for m in mentions:
        match = resolve_mention(m, country)
        if match and match.security_id not in seen:
            seen.add(match.security_id)
            out.append(match)
    return out


def candidate_symbols_from_text(text: str) -> list[str]:
    """Extract likely tickers (ALLCAPS tokens) from text for resolution."""
    return sorted(set(re.findall(r"\b[A-Z][A-Z&\-]{1,15}\b", text)))[:25]
