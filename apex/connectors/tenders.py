"""Government tender / contract-award connector — World Bank
procurement notices API.

Free, keyless, structured JSON covering WB-funded projects worldwide;
``project_ctry_name_exact=India`` isolates Indian government tenders.
Contract-award notices embed the winning bidder name(s) and contract
price inside ``notice_text`` HTML — parsed here into normalized rows.

Honesty notes:
- Coverage = WB-funded Indian projects only, NOT all Indian govt
  tenders (GeM/CPPP have no free structured feed — documented gap).
- ``agency`` is the WB project name (the implementing agency is not a
  separate structured field); bidder names are as-published strings —
  resolution to listed securities happens downstream, never guessed.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from html import unescape
from typing import Any

import requests

from apex.connectors.base import ProviderResult

API = "https://search.worldbank.org/api/v2/procnotices"
DETAIL = "https://search.worldbank.org/api/v2/procnotices/{nid}"
UA = {"User-Agent": "APEX research workstation (local)"}
TIMEOUT = 30

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_NAME_RE = re.compile(r"Name:\s*([^\n]+?)(?=\s*(?:Address|Bid Price|"
                      r"Evaluated|Technical|Financial|Final|$))")
# newer layout: 'Awarded Bidder(s): FIRM NAME (id) City Country: India'
_AWARDED_RE = re.compile(
    r"Awarded (?:Bidder|Consultant)\(s\)(?:/Firm)?:\s*(.*?)(?="
    r"Bid Price|Evaluated Bidder|Evaluated Bid Price|Contract Price|"
    r"Signed Contract|Method of|Duration|Evaluation Currency|$)", re.S)
_CONTRACTOR_ID_RE = re.compile(r"\s*\(\d{5,}\)")
_PRICE_RES = [
    re.compile(r"Signed Contract [Pp]rice\s*:?\s*([A-Z]{3})\s*"
               r"([\d,]+(?:\.\d+)?)"),
    re.compile(r"Contract Price:\s*([A-Z]{3})\s*([\d,]+(?:\.\d+)?)"),
    re.compile(r"Evaluated Bid Price\s*([A-Z]{3})\s*([\d,]+(?:\.\d+)?)"),
]
_EVAL_CUR_RE = re.compile(r"Evaluation Currency:\s*([A-Z]{3})")
_DATE_FMTS = ("%d-%b-%Y", "%Y-%m-%d")


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(html: str) -> str:
    return _WS_RE.sub(" ", unescape(_TAG_RE.sub(" ", html or ""))).strip()


def _parse_date(s: str) -> str | None:
    s = (s or "").strip()
    for fmt in _DATE_FMTS:
        try:
            return datetime.strptime(s[:11], fmt).date().isoformat()
        except ValueError:
            continue
    return s[:10] or None


def parse_award_text(notice_text: str) -> dict[str, Any]:
    """Extract bidders / prices / scope from an award notice's HTML."""
    txt = _text(notice_text)
    bidders = []
    # layout A (older): 'Awarded Consultant(s)/Firm: Name: X Address: ...'
    for m in re.finditer(r"Awarded (?:Bidder|Consultant)\(s\)[^:]*:"
                         r"(.*?)(?=(?:Contract|Method of|Duration|"
                         r"Evaluation|Scope of|This|$))", txt):
        seg = m.group(1)
        for nm in _NAME_RE.finditer(seg):
            name = nm.group(1).strip(" .")
            if name and name not in bidders:
                bidders.append(name)
    # layout B (current): 'Awarded Bidder(s): FIRM (id) City Country: ..'
    if not bidders:
        for m in _AWARDED_RE.finditer(txt):
            seg = _CONTRACTOR_ID_RE.sub("", m.group(1))
            # drop trailing 'Country: ...' tail if it leaked in
            seg = re.split(r"Country:", seg)[0]
            name = seg.strip(" .")
            if len(name) > 2 and name not in bidders:
                bidders.append(name)
    price = currency = None
    for rx in _PRICE_RES:
        pm = rx.search(txt)
        if pm:
            currency = pm.group(1)
            try:
                price = float(pm.group(2).replace(",", ""))
            except ValueError:
                price = None
            break
    if currency is None:
        cm = _EVAL_CUR_RE.search(txt)
        currency = cm.group(1) if cm else None
    return {"bidders": bidders[:10], "price": price,
            "currency": currency or "INR", "text": txt[:4000]}


def worldbank_procnotices(*, country: str = "India",
                          notice_type: str = "Contract Award",
                          rows: int = 100,
                          lang: str = "English") -> ProviderResult:
    """Newest procurement notices for a country (WB API, keyless)."""
    params = {
        "format": "json", "rows": rows, "os": 0,
        "order": "desc", "srt": "noticedate",
        "project_ctry_name_exact": country,
        "notice_type_exact": notice_type,
        "notice_lang_name_exact": lang,
    }
    try:
        r = requests.get(API, params=params, headers=UA, timeout=TIMEOUT)
        r.raise_for_status()
        payload = r.json()
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="worldbank.procnotices",
                              error=str(exc)[:200],
                              retrieved_at=_utcnow())
    notices = payload.get("procnotices") or []
    out = []
    for n in notices:
        parsed = parse_award_text(n.get("notice_text") or "")
        out.append({
            "notice_id": n.get("id"),
            "notice_type": n.get("notice_type"),
            "noticedate": _parse_date(n.get("noticedate", "")),
            "notice_status": n.get("notice_status"),
            "project_name": n.get("project_name"),
            "country": n.get("project_ctry_name"),
            "bid_reference_no": n.get("bid_reference_no"),
            "bid_description": (n.get("bid_description") or "")[:500],
            "procurement_method": n.get("procurement_method_name"),
            "bidders": parsed["bidders"],
            "price": parsed["price"],
            "currency": parsed["currency"],
            "detail_url": DETAIL.format(nid=n.get("id")),
            "raw_text": parsed["text"][:1500],
        })
    return ProviderResult(ok=True, source="worldbank.procnotices",
                          data=out, retrieved_at=_utcnow(),
                          meta={"count": len(out),
                                "total_reported": payload.get("total")})


__all__ = ["worldbank_procnotices", "parse_award_text"]
