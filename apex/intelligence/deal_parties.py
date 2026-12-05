"""Deal-counterparty resolution — bulk/block deal client names ->
entity classes, securities and people.

NSE bulk/block deal disclosures name the aggressor client
("Goldman Sachs", "Retail Investors", "HDFC Bank", or an individual).
Raw strings live in event evidence; this module classifies them into
a small honest taxonomy and links what it can verify:

- ``fii`` / ``dii`` / ``mutual_fund`` — curated institutional registries
- ``broker`` — Indian equity brokers executing the trade
- ``retail`` / ``hni`` — non-institutional buckets
- ``promoter`` — client matches the subject company's own name
- ``institution`` / ``government`` — other corporates / state bodies
- ``person`` — looks like an individual; linked to ``people`` rows
  when a normalized name match exists (never auto-created from a
  single deal string)
- ``unknown`` — everything else; the raw name is preserved

Classification is a LABEL for evidence — it never moves event
direction or materiality.
"""
from __future__ import annotations

import re
from typing import Any

from sqlalchemy import select

from apex.db import SessionLocal
from apex.models import Person, Security

# --- curated registries (uppercase substring match on normalized name)
_FII = (
    "GOLDMAN SACHS", "MORGAN STANLEY", "JPMORGAN", "J P MORGAN",
    "CITIGROUP", "CITI", "UBS", "NOMURA", "JEFFERIES", "BAML",
    "BANK OF AMERICA", "DEUTSCHE", "HSBC", "WARBURG", "MACQUARIE",
    "CREDIT SUISSE", "BARCLAYS", "SOCIETE GENERALE", "BNP PARIBAS",
    "DAIWA", "KRONOS", "ING", "SEB", "NATIXIS", "MIZUHO", "SMBC",
    "CLSA", "CANTOR", "ARGUS", "KINGSPOT", "BURKE", "NEPEAN",
    "FOREIGN INSTITUTIONAL", "FII", "FIIS",
)
_DII = (
    "HDFC", "ICICI", "SBI", "STATE BANK", "KOTAK", "DSP", "BAJAJ",
    "AXIS", "ADITYA BIRLA", "CANARA", "UNION BANK",
    "NIPPON", "MIRAE ASSET", "WHITEOAK", "SAMCO",
    "GROWW", "UPSTOX", "ZERODHA", "ANGEL", "IIFL", "MOTILAL",
    "ANAND RATHI", "5PAISA", "KOTAK NEO", "PAYTM MONEY",
    "SUNDARAM", "FRANKLIN", "PPFAS", "UTI", "LIC", "GIC",
    "NATIONAL PENSION", "EBIL", "YES BANK", "IDBI", "PNB",
    "BANK OF BARODA", "INDUSIND", "RBL", "FEDERAL", "AAVGO",
    "DOMESTIC INSTITUTIONAL", "DII", "DIIS",
)
_MF_HINTS = ("MUTUAL FUND", "AMC", "ASSET MANAGEMENT",
             "INVESTMENT MANAGEMENT")
_BROKER = ("ZERODHA", "UPSTOX", "ANGEL ONE", "ANGEL BROKING",
           "IIFL SECURITIES", "MOTILAL OSWAL", "ANAND RATHI",
           "5PAISA", "KOTAK NEO", "PAYTM MONEY", "SAMCO",
           "SHAREKHAN", "HDFC SECURITIES", "ICICI DIRECT",
           "AXIS DIRECT", "SBICAP SECURITIES")
_RETAIL_HINTS = ("RETAIL", "NON-INSTITUTIONAL", "NON INSTITUTIONAL",
                 "PUBLIC", "HNI", "HIGH NETWORTH", "INDIVIDUAL")
_GOVT_HINTS = ("GOVERNMENT", "GOVT", "PRESIDENT", "RBI", "SEBI",
               "STATE OF", "UNION OF", "MINISTRY", "DEFENCE",
               "DEFENSE", "municipal", "MUNICIPAL")
_CORP_SUFFIX = ("LTD", "LIMITED", "PVT", "PRIVATE", "LLP", "INC",
                "CORP", "CORPORATION", "COMPANY", "CO.", "LLC",
                "PLC", "GMBH", "SA", "NV")
_PERSON_RE = re.compile(r"^[A-Z][a-z]+(\s+[A-Z][a-z.'-]+){1,3}$")


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").upper()).strip()


_BOUNDARY_CACHE: dict[str, re.Pattern] = {}


def _has_any(norm: str, keys: tuple[str, ...]) -> bool:
    """Word-boundary regex match — 'ING' must not hit 'BANKING',
    'SA' must not hit 'MESA'. Multi-word keys work as phrases."""
    for k in keys:
        rx = _BOUNDARY_CACHE.get(k)
        if rx is None:
            rx = re.compile(r"(?<![A-Z0-9])" + re.escape(k) +
                            r"(?![A-Z0-9])")
            _BOUNDARY_CACHE[k] = rx
        if rx.search(norm):
            return True
    return False


def _clean(name: str) -> str:
    """Strip NSE client decorations: '(FII)', '(DII)', trailing ids."""
    n = _norm(name)
    n = re.sub(r"\((FII|DII|MF|HNI|RETAIL|INST|PRO)S?\)", "", n)
    n = re.sub(r"\([^)]*\)", "", n)   # '(HUF)', '(Demat)', etc.
    n = re.sub(r"\s*\([^)]*$", "", n)  # unclosed '(HUF' fragments
    n = re.sub(r"\b\d{6,}\b", "", n)
    return re.sub(r"\s+", " ", n).strip(" -,")


_CORP_WORDS = (
    "BANK", "MOTORS", "STEEL", "POWER", "ENERGY", "CAPITAL",
    "FINANCE", "INSURANCE", "TEXTILES", "PHARMA", "INDUSTRIES",
    "ENTERPRISES", "SOLUTIONS", "TECH", "DIGITAL", "GROUP",
    "HOLDINGS", "TRADING", "EXPORTS", "IMPEX", "INFRA", "REALTY",
    "CONSTRUCTIONS", "MILLS", "FERTILIZERS", "CEMENTS", "HOTELS",
    "SHIPPING", "AVIATION", "TELECOM", "MEDIA", "RETAIL",
    "FUND", "FUNDS", "AUTHORITY", "INVESTMENT", "INVESTMENTS",
    "PARTNERS", "VENTURES", "SECURITIES", "BROKING", "AMCs",
)
# all-caps person names: 'CHANDRAMOGAN R G', 'MANOJ AGARWAL',
# 'VIKRAM M DOSHI' — corp-word exclusions keep companies out.
_PERSON_CAPS_RE = re.compile(
    r"^[A-Z]{2,}(?:\s+(?:[A-Z]{2,}\.?|[A-Z]\.?)){1,3}$")


def _looks_person(norm: str) -> bool:
    if _has_any(norm, _CORP_SUFFIX) or _has_any(norm, _FII + _DII):
        return False
    if _has_any(norm, _CORP_WORDS):
        return False
    return bool(_PERSON_RE.match(norm.title()) or
                _PERSON_CAPS_RE.match(norm))


def _find_security(name: str, market: str = "IN"):
    """Exact/alias security match for institution-named clients.

    Tries: normalized name -> despaced symbol ('HDFC BANK' ->
    'HDFCBANK') -> trailing-token trims. Returns Match or None.
    """
    from apex.intelligence.entities import (resolve_name,
                                            resolve_symbol)
    for cand in (name, name.replace(" ", "")):
        m = resolve_name(cand, country=market)
        if m is not None:
            return m
        m = resolve_symbol(cand, country=market)
        if m is not None:
            return m
    toks = name.split()
    for i in range(1, min(3, len(toks) - 1)):
        m = resolve_name(" ".join(toks[:-i]), country=market)
        if m is not None:
            return m
    return None


def _find_person(name: str, market: str = "IN"):
    """Normalized exact person match; never creates rows."""
    norm = _norm(name)
    with SessionLocal() as s:
        rows = s.execute(select(Person).where(
            Person.country == market.upper())).scalars().all()
    for p in rows:
        if _norm(p.name) == norm:
            return p
    return None


def classify_client(name: str, *, symbol: str = "",
                    market: str = "IN") -> dict[str, Any]:
    """Classify one deal-client string. Returns evidence-ready dict."""
    raw = (name or "").strip()
    norm = _clean(raw)
    if not norm:
        return {"client": raw, "client_class": "unknown"}

    out: dict[str, Any] = {"client": raw[:120],
                           "client_norm": norm[:120]}

    # promoter FIRST — promoter-group names often look institutional
    # ('Tata Motors', 'Reliance Industries') and would otherwise be
    # swallowed by the FII/DII registries.
    comp_norm = ""
    if symbol:
        from apex.intelligence.entities import resolve_symbol
        sec = resolve_symbol(symbol, country=market)
        if sec is not None:
            with SessionLocal() as s:
                row = s.get(Security, sec.security_id)
                comp_norm = _norm((row.name if row else "") or "")
    if (comp_norm and (comp_norm in norm or
                       _norm(symbol) in norm)) or \
            norm.startswith("PROMOTER"):
        out.update(client_class="promoter",
                   canonical=comp_norm or norm[:80])
        return out

    if _has_any(norm, _RETAIL_HINTS):
        cls = "hni" if "HNI" in norm or "HIGH NETWORTH" in norm \
            else "retail"
        out.update(client_class=cls, canonical=cls.upper())
        return out
    if _has_any(norm, _MF_HINTS):
        out.update(client_class="mutual_fund", canonical="MUTUAL FUND")
        return out
    if _has_any(norm, _FII):
        out.update(client_class="fii", canonical=norm[:80])
        return out
    if _has_any(norm, _BROKER):
        out.update(client_class="broker", canonical=norm[:80])
        return out
    if _has_any(norm, _DII):
        out.update(client_class="dii", canonical=norm[:80])
        return out
    if _has_any(norm, _GOVT_HINTS):
        out.update(client_class="government", canonical=norm[:80])
        return out

    # person-shaped name -> link existing Person rows only. Checked
    # BEFORE the generic multi-word institution bucket; corp-word and
    # registry exclusions inside _looks_person keep 'TATA MOTORS'-style
    # names out of this branch.
    if _looks_person(norm):
        p = _find_person(norm, market)
        out.update(client_class="person", canonical=norm[:80])
        if p is not None:
            out["person_id"] = p.person_id
        return out

    # institution with corporate suffix -> try security resolution
    if _has_any(norm, _CORP_SUFFIX) or len(norm.split()) >= 2:
        m = _find_security(norm, market)
        if m is not None:
            out.update(client_class="institution",
                       canonical=m.symbol, client_symbol=m.symbol,
                       client_security_id=m.security_id)
            return out
        out.update(client_class="institution", canonical=norm[:80])
        return out

    out.update(client_class="unknown", canonical=norm[:80])
    return out


def enrich_deal_event(ev: Any, *, refresh: bool = False) -> bool:
    """Patch one BULK/BLOCK_DEAL event's evidence with client class.

    Returns True when evidence changed. Idempotent — skips rows that
    already carry ``client_class`` unless ``refresh`` is set (used when
    classification rules improve).
    """
    evd = dict(ev.evidence or {})
    if "client_class" in evd and not refresh:
        return False
    client = evd.get("client") or ""
    sym = ""
    sec_ids = [getattr(link, "security_id", None)
               for link in getattr(ev, "securities", []) or []]
    sec_ids = [i for i in sec_ids if i]
    if sec_ids:
        with SessionLocal() as s:
            row = s.get(Security, sec_ids[0])
            sym = row.symbol if row else ""
    if not sym:
        # fallback: symbol is embedded in the headline 'BULK DEAL SYM'
        parts = (ev.headline or "").split()
        sym = parts[2] if len(parts) > 2 else ""
    evd.update(classify_client(client, symbol=sym,
                               market=getattr(ev, "country", "IN")))
    ev.evidence = evd
    return True


def backfill_deal_clients(*, market: str = "IN", days: int = 365,
                          limit: int = 2000,
                          refresh: bool = False) -> dict[str, int]:
    """Enrich stored deal events lacking client_class. Returns counts."""
    from datetime import datetime, timedelta, timezone
    from apex.db import SessionLocal as SL
    from apex.models import Event, EventType

    since = datetime.now(timezone.utc) - timedelta(days=days)
    n = patched = 0
    with SL() as s:
        rows = s.execute(select(Event).where(
            Event.event_type.in_([EventType.BULK_DEAL,
                                  EventType.BLOCK_DEAL]),
            Event.country == market.upper(),
            (Event.event_date >= since) |
            (Event.published_at >= since))
            .limit(limit)).scalars().all()
        for ev in rows:
            n += 1
            if enrich_deal_event(ev, refresh=refresh):
                patched += 1
        s.commit()
    return {"scanned": n, "patched": patched}


__all__ = ["classify_client", "enrich_deal_event",
           "backfill_deal_clients"]
