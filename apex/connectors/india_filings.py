"""NSE ownership & dealing disclosures — shareholding pattern, bulk/
block deals, FII/DII flows, company identity.

Primary path is ``nsepython`` (maintained OSS wrapper that performs
NSE's cookie handshake). Every function returns a ProviderResult —
failures are honest errors, never fabricated rows.

Reporting-delay contract (directive): shareholding patterns are
QUARTERLY reported holdings, bulk/block deals are same-day disclosures,
FII/DII flows are daily aggregates (market-level, not per-symbol).
Nothing here is a real-time portfolio feed.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from apex.connectors.base import ProviderResult
from apex.connectors.india import _optional_import, _utcnow


def _ns():
    return _optional_import("nsepython")


def _df_records(df: pd.DataFrame, limit: int | None = None
                ) -> list[dict[str, Any]]:
    if df is None or getattr(df, "empty", True):
        return []
    recs = df.to_dict("records")
    return recs[:limit] if limit else recs


def shareholding_pattern(symbol: str) -> ProviderResult:
    """Quarterly shareholding pattern for one NSE symbol.

    nsepython returns promoter/public/employee-trust percentages per
    quarter-end. FII/DII/pledge detail lives in the XBRL filing itself —
    those fields stay None rather than being invented.
    """
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        df = ns.share_holding(symbol.upper())
        rows = []
        for r in _df_records(df):
            def pct(*keys):
                for k in keys:
                    if k in r and r[k] not in (None, "", "-"):
                        try:
                            return float(str(r[k]).replace("%", ""))
                        except (TypeError, ValueError):
                            return None
                return None
            rows.append({
                "symbol": symbol.upper(),
                "quarter_end": str(r.get("date", "")),
                "promoter": pct("Promoter & Promoter Group",
                                "promoter", "Promoter"),
                "public": pct("Public Shares held by Employee Trusts",
                              "public", "Public"),
                "employee_trust": pct("Total"),
                "raw": {str(k): str(v) for k, v in r.items()},
            })
        return ProviderResult(ok=True, source="nsepython.share_holding",
                              data=rows, retrieved_at=_utcnow(),
                              meta={"count": len(rows)})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.share_holding",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def bulk_deals(limit: int = 500) -> ProviderResult:
    """Latest-session bulk deals (market-wide)."""
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        df = ns.get_bulkdeals()
        rows = _df_records(df, limit)
        for r in rows:
            r["_kind"] = "bulk"
        return ProviderResult(ok=True, source="nsepython.bulk_deals",
                              data=rows, retrieved_at=_utcnow(),
                              meta={"count": len(rows)})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.bulk_deals",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def block_deals(limit: int = 500) -> ProviderResult:
    """Latest-session block deals (market-wide)."""
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        df = ns.get_blockdeals()
        rows = _df_records(df, limit)
        for r in rows:
            r["_kind"] = "block"
        return ProviderResult(ok=True, source="nsepython.block_deals",
                              data=rows, retrieved_at=_utcnow(),
                              meta={"count": len(rows)})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.block_deals",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def fiidii_flows() -> ProviderResult:
    """Latest daily FII/DII net cash flows (market-level aggregates)."""
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        df = ns.nse_fiidii()
        return ProviderResult(ok=True, source="nsepython.fiidii",
                              data=_df_records(df), retrieved_at=_utcnow())
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.fiidii",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def insider_trades(from_date: str | None = None,
                   to_date: str | None = None) -> ProviderResult:
    """SEBI PIT Regulation-7 insider-trading disclosures (market-wide).

    ``corporates-pit`` returns one row per disclosed transaction leg:
    person, category, security, buy/sell quantity & value, holdings
    before/after, trade window, intimation date and the XBRL filing
    link. Dates are DD-MM-YYYY. Rows are returned raw — parsing and
    event materiality live in ``apex.intelligence.insider``.
    """
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    from datetime import datetime, timedelta
    today = datetime.now()
    fd = from_date or (today - timedelta(days=30)).strftime("%d-%m-%Y")
    td = to_date or today.strftime("%d-%m-%Y")
    url = ("https://www.nseindia.com/api/corporates-pit"
           f"?index=equities&from_date={fd}&to_date={td}")
    try:
        payload = ns.nsefetch(url)
        if not isinstance(payload, dict):
            return ProviderResult(ok=False, source="nse.corporates-pit",
                                  error="unexpected response",
                                  retrieved_at=_utcnow())
        rows = payload.get("data") or []
        return ProviderResult(ok=True, source="nse.corporates-pit",
                              data=rows, retrieved_at=_utcnow(),
                              meta={"count": len(rows),
                                    "from": fd, "to": td})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nse.corporates-pit",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def insider_filings(from_date: str | None = None,
                     to_date: str | None = None) -> ProviderResult:
    """Current PIT Reg-7 filing list (``corporates-pit-gg``).

    NSE migrated insider filings to XBRL in May 2026; this endpoint is
    the live feed. Each row carries symbol, broadcast time, submission
    type and the ``xmlFileName`` link to the transaction facts.
    Transaction details require fetching that XBRL — see
    ``insider_xbrl_facts``.
    """
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    from datetime import datetime, timedelta
    today = datetime.now()
    fd = from_date or (today - timedelta(days=7)).strftime("%d-%m-%Y")
    td = to_date or today.strftime("%d-%m-%Y")
    url = ("https://www.nseindia.com/api/corporates-pit-gg"
           f"?index=equities&from_date={fd}&to_date={td}")
    try:
        payload = ns.nsefetch(url)
        if not isinstance(payload, dict):
            return ProviderResult(ok=False, source="nse.corporates-pit-gg",
                                  error="unexpected response",
                                  retrieved_at=_utcnow())
        rows = payload.get("data") or []
        return ProviderResult(ok=True, source="nse.corporates-pit-gg",
                              data=rows, retrieved_at=_utcnow(),
                              meta={"count": len(rows),
                                    "from": fd, "to": td})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nse.corporates-pit-gg",
                              error=str(exc)[:200], retrieved_at=_utcnow())


_ARCHIVE_SESSION = None


def _archive_session():
    """Cookie-warmed session for nsearchives.nseindia.in — plain
    requests time out on that host without NSE cookies."""
    global _ARCHIVE_SESSION
    if _ARCHIVE_SESSION is None:
        import requests
        s = requests.Session()
        s.headers.update({
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/141.0.0.0 Safari/537.36"),
            "Accept": "*/*",
            "Referer": "https://www.nseindia.com/"})
        try:
            s.get("https://www.nseindia.com", timeout=20)
        except Exception:  # noqa: BLE001 — archives may still answer
            pass
        _ARCHIVE_SESSION = s
    return _ARCHIVE_SESSION


def insider_xbrl_facts(xml_url: str) -> ProviderResult:
    """Fetch & parse a PIT XBRL filing into per-context fact groups.

    Returns ``{"contexts": {ctx_id: {tag: [values]}}, "symbol": ...,
    "company": ...}`` — the intelligence layer maps tags onto the
    normalized insider-row shape. Parsing is namespace-agnostic
    (local-name match); unexpected structures yield empty groups,
    never invented facts.
    """
    import xml.etree.ElementTree as ET
    try:
        r = _archive_session().get(xml_url, timeout=60)
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nse.xbrl",
                              error=str(exc)[:200], retrieved_at=_utcnow())
    try:
        root = ET.fromstring(r.content)
    except ET.ParseError as exc:
        return ProviderResult(ok=False, source="nse.xbrl",
                              error=f"xml parse: {exc}"[:200],
                              retrieved_at=_utcnow())

    def _local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1].rsplit(":", 1)[-1]

    contexts: dict[str, dict[str, list[str]]] = {}
    symbol = company = ""
    for el in root.iter():
        ctx = el.get("contextRef")
        if not ctx:
            continue
        name = _local(el.tag)
        text = (el.text or "").strip()
        if not text:
            continue
        if ctx == "MainI":
            if name == "Symbol":
                symbol = text
            elif name == "NameOfTheCompany":
                company = text
            continue
        contexts.setdefault(ctx, {}).setdefault(name, []).append(text)
    return ProviderResult(
        ok=True, source="nse.xbrl",
        data={"contexts": contexts, "symbol": symbol,
              "company": company},
        retrieved_at=_utcnow(),
        meta={"n_contexts": len(contexts)})


def pledge_data() -> ProviderResult:
    """Promoter share-pledge disclosures (market-wide snapshot).

    ``corporate-pledgedata`` returns one row per company per reporting
    period: pledged share counts and percentages of total/promoter
    holding. Rows carry ``comName`` (not symbol) — callers must resolve
    the listing themselves.
    """
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        payload = ns.nsefetch(
            "https://www.nseindia.com/api/corporate-pledgedata"
            "?index=equities")
        if not isinstance(payload, dict):
            return ProviderResult(ok=False,
                                  source="nse.corporate-pledgedata",
                                  error="unexpected response",
                                  retrieved_at=_utcnow())
        rows = payload.get("data") or []
        return ProviderResult(ok=True, source="nse.corporate-pledgedata",
                              data=rows, retrieved_at=_utcnow(),
                              meta={"count": len(rows)})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False,
                              source="nse.corporate-pledgedata",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def company_info(symbol: str) -> ProviderResult:
    """NSE company identity: ISIN, industry, series, listing status."""
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        info = ns.nse_eq(symbol.upper())
        if not isinstance(info, dict):
            return ProviderResult(ok=False,
                                  source="nsepython.nse_eq",
                                  error="unexpected response",
                                  retrieved_at=_utcnow())
        meta = info.get("metadata") or {}
        inf = info.get("info") or {}
        return ProviderResult(
            ok=True, source="nsepython.nse_eq",
            data={
                "symbol": inf.get("symbol") or symbol.upper(),
                "isin": inf.get("isin"),
                "industry": inf.get("industry"),
                "series": inf.get("series"),
                "company_name": inf.get("companyName")
                or meta.get("companyName"),
                "identifier": meta.get("identifier"),
            }, retrieved_at=_utcnow())
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.nse_eq",
                              error=str(exc)[:200], retrieved_at=_utcnow())


__all__ = ["shareholding_pattern", "bulk_deals", "block_deals",
           "fiidii_flows", "insider_trades", "insider_filings",
           "insider_xbrl_facts", "pledge_data", "company_info"]
