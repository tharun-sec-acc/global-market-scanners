"""Alternative & macro data connectors — free/public endpoints verified live.

Every function returns ProviderResult and never raises. Sources verified
2026-12 (see docs/data_sources/SOURCE_STATUS.md for the full audit):

- GDELT DOC 2.0 API — global news event stream, no key, ~15min updates.
- World Bank Indicators API — annual macro series, no key.
- IMF DataMapper API — annual macro series, no key.
- ECB SDMX data API — daily FX/rates, no key.
- CFTC Commitment-of-Traders — weekly positioning txt files, no key.
- OpenAlex / Crossref — research metadata, no key (polite pool).
- Key-gated stubs return honest ``needs_key`` results — never fake data.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import requests

from apex.connectors.base import ProviderResult, register
from apex.logging import get_logger

log = get_logger("apex.connectors.altdata")

UA = {"User-Agent": "APEX research admin@example.com"}
TIMEOUT = 30


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ok(source: str, data: Any, **meta) -> ProviderResult:
    return ProviderResult(ok=True, source=source, data=data,
                          retrieved_at=_utcnow(), meta=meta)


def _err(source: str, exc: Any) -> ProviderResult:
    return ProviderResult(ok=False, source=source, error=str(exc)[:300],
                          retrieved_at=_utcnow())


# ------------------------------------------------------------------ GDELT

def gdelt_articles(query: str, *, market: str = "",
                   maxrecords: int = 25, timespan: str = "1d",
                   sourcecountry: str = "") -> ProviderResult:
    """GDELT DOC 2.0 ArtList — global news articles matching ``query``.

    Free, no key. ``query`` supports GDELT syntax (``"apple" sourcecountry:US``).
    Returns articles with url/title/seendate/domain/lang — the catalyst feed
    for both markets. Publication timestamp preserved (``seendate``).
    """
    params = {
        "query": query, "mode": "ArtList", "format": "json",
        "maxrecords": str(maxrecords), "timespan": timespan,
        "sort": "DateDesc",
    }
    if sourcecountry:
        params["sourcecountry"] = sourcecountry
    try:
        resp = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params=params, headers=UA, timeout=45)
        resp.raise_for_status()
        arts = (resp.json() or {}).get("articles", [])
        out = [{
            "title": a.get("title", ""),
            "url": a.get("url", ""),
            "domain": a.get("domain", ""),
            "seendate": a.get("seendate", ""),   # publication ts (UTC)
            "socialimage": a.get("socialimage", ""),
            "language": a.get("language", ""),
            "sourcecountry": a.get("sourcecountry", ""),
        } for a in arts]
        return _ok("gdelt.doc", out, count=len(out), query=query)
    except Exception as exc:  # noqa: BLE001
        return _err("gdelt.doc", exc)


def gdelt_timeline(query: str, *, timespan: str = "1w") -> ProviderResult:
    """GDELT timeline volume — attention/salience proxy for a query."""
    try:
        resp = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params={"query": query, "mode": "TimelineVol",
                    "format": "json", "timespan": timespan,
                    "timelineSmooth": "5"},
            headers=UA, timeout=45)
        resp.raise_for_status()
        return _ok("gdelt.timeline", resp.json(), query=query)
    except Exception as exc:  # noqa: BLE001
        return _err("gdelt.timeline", exc)


# ------------------------------------------------------------------ World Bank

WB_BASE = "https://api.worldbank.org/v2"

# Macro indicators relevant to the dual-market regime engine.
WB_INDICATORS = {
    "US": {
        "NY.GDP.MKTP.CD": "gdp_usd", "FP.CPI.TOTL.ZG": "inflation_us",
        "FR.INR.LEND": "lending_rate_us", "PA.NUS.FCRF": "fx_rate",
        "GC.DOD.TOTL.GD.ZS": "gov_debt_gdp_us",
        "NE.TRD.GNFS.ZS": "trade_gdp_us",
        "CM.MKT.LCAP.CD": "market_cap_us",
        "SL.UEM.TOTL.ZS": "unemployment_us",
    },
    "IN": {
        "NY.GDP.MKTP.CD": "gdp_inr_usd", "FP.CPI.TOTL.ZG": "inflation_in",
        "FR.INR.LEND": "lending_rate_in", "PA.NUS.FCRF": "fx_rate_inr",
        "GC.DOD.TOTL.GD.ZS": "gov_debt_gdp_in",
        "NE.TRD.GNFS.ZS": "trade_gdp_in",
        "CM.MKT.LCAP.CD": "market_cap_in",
        "SL.UEM.TOTL.ZS": "unemployment_in",
        # India-specific depth
        "BN.CAB.XOKA.GD.ZS": "current_account_gdp_in",
        "GC.REV.XGRT.GD.ZS": "gov_revenue_gdp_in",
        "MS.MIL.XPND.GD.ZS": "military_gdp_in",
    },
}


def worldbank_indicator(country: str, indicator: str, *,
                        per_page: int = 60) -> ProviderResult:
    """World Bank time series — annual observations, no key needed.

    ``country`` is ISO3 ('USA', 'IND') or 'all'. Returns
    [{date, value, indicator}] — publication lag is inherent (WB revises).
    """
    try:
        resp = requests.get(
            f"{WB_BASE}/country/{country}/indicator/{indicator}",
            params={"format": "json", "per_page": per_page},
            headers=UA, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or len(payload) < 2:
            return _ok("worldbank", [], indicator=indicator,
                       country=country)
        rows = [{"date": r.get("date"),
                 "value": r.get("value"),
                 "countryiso": r.get("countryiso3code"),
                 "indicator": indicator}
                for r in payload[1] if r.get("value") is not None]
        return _ok("worldbank", rows, indicator=indicator,
                   country=country, count=len(rows))
    except Exception as exc:  # noqa: BLE001
        return _err("worldbank", exc)


def worldbank_macro(country: str = "US") -> ProviderResult:
    """All configured WB indicators for a market ('US'|'IN')."""
    key = "US" if country.upper() in {"US", "USA"} else "IN"
    iso3 = "USA" if key == "US" else "IND"
    out: dict[str, Any] = {}
    for ind, label in WB_INDICATORS[key].items():
        res = worldbank_indicator(iso3, ind)
        rows = sorted(res.data or [],
                      key=lambda r: str(r.get("date") or ""))
        latest_row = rows[-1] if rows else {}
        out[label] = {"ok": res.ok, "n": len(rows),
                      "latest": latest_row.get("value"),
                      "latest_date": latest_row.get("date")}
    return _ok("worldbank.macro", out, market=key)


# ------------------------------------------------------------------ IMF

IMF_BASE = "https://www.imf.org/external/datamapper/api/v1"

# DataMapper indicator codes (NGDPD=gdp_usd, NGDP_RPCH=gdp_growth, PCPIPCH=inflation)
IMF_INDICATORS = {
    "gdp_usd": "NGDPD", "gdp_growth": "NGDP_RPCH",
    "inflation": "PCPIPCH", "unemployment": "LUR",
    "current_account": "BCA_NGDPD", "gov_debt": "GGXWDG_NGDP",
    "exports": "TX_RPCH", "imports": "TM_RPCH",
    "population": "LP", "trade_balance": "BCA",
}


def imf_indicator(indicator_code: str, countries: str = "US,IN",
                  *, start_year: int = 2000) -> ProviderResult:
    """IMF DataMapper API — {indicator}/{countries} → nested year dicts.

    ``countries`` uses ISO-2 codes (US, IN, ...); invalid codes make the
    API silently return ALL countries — we filter client-side too.
    Returns [{country, year, value}] flattened. Free, no key.
    """
    # DataMapper v1 ignores the country path segment and returns all
    # ~229 economies keyed by alpha-3 — filter client-side. Accept ISO-2
    # or ISO-3 input.
    _iso3 = {"US": "USA", "IN": "IND", "GB": "GBR", "CN": "CHN",
             "JP": "JPN", "DE": "DEU", "FR": "FRA", "AU": "AUS"}
    want = set()
    for c in countries.split(","):
        c = c.strip().upper()
        if c:
            want.update({c, _iso3.get(c, c)})
    try:
        resp = requests.get(
            f"{IMF_BASE}/{indicator_code}/{countries}",
            headers=UA, timeout=30)
        resp.raise_for_status()
        vals = (resp.json() or {}).get("values", {}).get(
            indicator_code, {})
        rows = [{"country": c, "year": int(y), "value": v}
                for c, series in vals.items()
                if (not want or c.upper() in want)
                for y, v in series.items()
                if int(y) >= start_year and v is not None]
        return _ok("imf.datamapper", rows, indicator=indicator_code,
                   countries=countries, count=len(rows))
    except Exception as exc:  # noqa: BLE001
        return _err("imf.datamapper", exc)


def imf_macro_snapshot(countries: str = "US,IN") -> ProviderResult:
    """Latest value of every configured IMF indicator per country."""
    out: dict[str, Any] = {}
    for label, code in IMF_INDICATORS.items():
        res = imf_indicator(code, countries)
        latest: dict[str, Any] = {}
        for r in (res.data or []):
            c = r["country"]
            if c not in latest or r["year"] > latest[c]["year"]:
                latest[c] = {"year": r["year"], "value": r["value"]}
        out[label] = {"ok": res.ok, "latest": latest}
    return _ok("imf.macro", out, countries=countries)


# ------------------------------------------------------------------ ECB

ECB_BASE = "https://data-api.ecb.europa.eu/service/data"

ECB_SERIES = {
    "EURUSD": ("EXR", "D.USD.EUR.SP00.A"),
    "EURINR_proxy": ("EXR", "D.INR.EUR.SP00.A"),  # EUR/INR cross
    "EURIUS_2y": ("FM", "D.U2.EUR.4F.BB.U2_10Y.YLD"),
}


def ecb_series(flow: str, key: str, *, last_n: int = 250) -> ProviderResult:
    """ECB SDMX-JSON data API — daily/monthly official series, no key."""
    try:
        url = f"{ECB_BASE}/{flow}/{key}"
        resp = requests.get(
            url, params={"lastNObservations": last_n},
            headers={**UA, "Accept":
                     "application/vnd.sdmx.data+json;version=1.0.0"},
            timeout=30)
        resp.raise_for_status()
        # SDMX-JSON: observations are flat arrays with time dims — parse generically
        payload = resp.json()
        rows = _sdmx_json_to_rows(payload)
        return _ok("ecb.sdmx", rows, flow=flow, key=key,
                   count=len(rows))
    except Exception as exc:  # noqa: BLE001
        return _err("ecb.sdmx", exc)


def _sdmx_json_to_rows(payload: dict) -> list[dict]:
    """Best-effort flatten of ECB SDMX-JSON v1.0 messages."""
    rows: list[dict] = []
    try:
        data = payload["dataSets"][0]["series"]
        # dimension order from structure
        dims = payload.get("data", {}).get("dataSets", [{}])[0] \
            if isinstance(payload.get("data"), dict) else {}
        # Fallback: walk observations with TIME_PERIOD from attributes
        for _sid, series in data.items():
            obs = series.get("observations", {})
            attrs = series.get("attributes", [{}])[0] \
                if series.get("attributes") else {}
            for idx, values in obs.items():
                # idx encodes dimension positions; time is usually last
                entry = {"series": _sid,
                         "value": values[0] if values else None}
                entry.update({k: v.get("id") or v.get("name")
                              for k, v in attrs.items()
                              if isinstance(v, dict)})
                rows.append(entry)
    except Exception:  # noqa: BLE001
        return []
    return rows


# ------------------------------------------------------------------ CFTC COT

CFTC_SOCRATA = "https://publicreporting.cftc.gov/resource/jun7-fc8e.json"
# jun7-fc8e = "Legacy - Combined" (futures+options), weekly COT, named
# fields — verified live. The txt files under /dea/newcot use a fragile
# fixed-column legacy layout; Socrata is the clean path.


def cftc_cot_market(market_code: str, *, n_weeks: int = 52) -> ProviderResult:
    """COT positioning history for one contract market via Socrata.

    ``market_code`` is a substring of contract_market_name, e.g.
    'NASDAQ MINI', 'EURO FX', 'JAPANESE YEN', 'S&P 500'. Returns weekly
    rows with noncomm/comm/nonrept long+short and open interest — the
    classic sentiment/positioning feature.
    """
    safe = market_code.replace("'", "''")
    try:
        resp = requests.get(
            CFTC_SOCRATA, headers=UA, timeout=45,
            params={
                "$where": f"contract_market_name like '%{safe}%'",
                "$order": "report_date_as_yyyy_mm_dd DESC",
                "$limit": str(n_weeks),
            })
        resp.raise_for_status()
        raw = resp.json()
        # disambiguate: 'JAPANESE YEN' also substring-matches the
        # 'EURO FX/JAPANESE YEN XRATE' cross — prefer plain contracts
        # (no '/' in name) when the query has none
        if "/" not in market_code:
            plain = [r for r in raw
                     if "/" not in (r.get("contract_market_name") or "")]
            if plain:
                raw = plain
        rows = []
        for r in raw:
            rows.append({
                "market": r.get("contract_market_name"),
                "exchange": r.get("market_and_exchange_names"),
                "report_date": (r.get("report_date_as_yyyy_mm_dd")
                                or "")[:10],
                "open_interest": _f(r.get("open_interest_all")),
                "noncomm_long": _f(r.get("noncomm_positions_long_all")),
                "noncomm_short": _f(r.get("noncomm_positions_short_all")),
                "comm_long": _f(r.get("comm_positions_long_all")),
                "comm_short": _f(r.get("comm_positions_short_all")),
                "nonrept_long": _f(r.get("nonrept_positions_long_all")),
                "nonrept_short": _f(r.get("nonrept_positions_short_all")),
                "chg_oi": _f(r.get("change_in_open_interest_all")),
                # net speculative positioning — the headline signal
                "spec_net": _f(r.get("noncomm_positions_long_all"))
                - _f(r.get("noncomm_positions_short_all"))
                if _f(r.get("noncomm_positions_long_all")) is not None
                and _f(r.get("noncomm_positions_short_all")) is not None
                else None,
            })
        rows.reverse()  # chronological
        return _ok("cftc.cot", rows, market=market_code,
                   count=len(rows))
    except Exception as exc:  # noqa: BLE001
        return _err("cftc.cot", exc)


def _f(v: Any) -> float | None:
    try:
        if v in (None, "", "-"):
            return None
        return float(str(v).replace(",", ""))
    except (ValueError, AttributeError):
        return None


def cftc_cot_snapshot(codes: list[str] | None = None) -> ProviderResult:
    """Latest COT positioning for key FX/equity-index markets."""
    codes = codes or ["JAPANESE YEN", "EURO FX", "U.S. DOLLAR",
                      "NASDAQ MINI", "S&P 500 STOCK"]
    out = {}
    for code in codes:
        res = cftc_cot_market(code, n_weeks=1)
        out[code] = (res.data or [{}])[-1] if res.ok and res.data \
            else {"error": res.error or "no rows"}
    return _ok("cftc.snapshot", out, count=len(out))


# ------------------------------------------------- research metadata

def openalex_search(query: str, *, per_page: int = 10) -> ProviderResult:
    """OpenAlex works search — research/academic signal, polite pool."""
    try:
        resp = requests.get(
            "https://api.openalex.org/works",
            params={"search": query, "per-page": per_page,
                    "mailto": "admin@example.com"},
            headers=UA, timeout=30)
        resp.raise_for_status()
        works = [{
            "title": w.get("title"),
            "year": w.get("publication_year"),
            "doi": w.get("doi"),
            "cited_by": w.get("cited_by_count"),
            "url": w.get("id"),
        } for w in resp.json().get("results", [])]
        return _ok("openalex.works", works, query=query,
                   count=len(works))
    except Exception as exc:  # noqa: BLE001
        return _err("openalex.works", exc)


def crossref_search(query: str, *, rows: int = 10) -> ProviderResult:
    """Crossref works search — DOI-linked research metadata."""
    try:
        resp = requests.get(
            "https://api.crossref.org/works",
            params={"query": query, "rows": rows},
            headers={**UA, "Accept": "application/json"}, timeout=30)
        resp.raise_for_status()
        items = [{
            "title": (it.get("title") or [""])[0],
            "doi": it.get("DOI"),
            "published": it.get("published-print", {}).get(
                "date-parts", [[None]])[0][0]
            or it.get("published-online", {}).get("date-parts",
                                                 [[None]])[0][0],
            "type": it.get("type"),
            "publisher": it.get("publisher"),
        } for it in resp.json()["message"].get("items", [])]
        return _ok("crossref.works", items, query=query, count=len(items))
    except Exception as exc:  # noqa: BLE001
        return _err("crossref.works", exc)


# ------------------------------------------------------- key-gated stubs

def _needs_key(source: str, env_var: str, note: str = "") -> ProviderResult:
    """Honest gate: report the key requirement, never fake data."""
    import os
    have = bool(os.environ.get(env_var))
    return ProviderResult(
        ok=False, source=source,
        error=(f"{env_var} {'is set — adapter pending' if have else 'not set'}"
               + (f"; {note}" if note else "")),
        retrieved_at=_utcnow(),
        meta={"requires_key": env_var, "key_present": have})


def alphavantage_quote(symbol: str) -> ProviderResult:
    return _needs_key("alphavantage", "ALPHAVANTAGE_API_KEY",
                      "free tier 25 req/day; TIME_SERIES_DAILY + NEWS_SENTIMENT")


def tiingo_daily(symbol: str) -> ProviderResult:
    return _needs_key("tiingo", "TIINGO_API_KEY",
                      "free tier EOD + IEX; good for IN supplement")


def eodhd_daily(symbol: str, exchange: str = "US") -> ProviderResult:
    return _needs_key("eodhd", "EODHD_API_KEY",
                      "covers NSE/BSE + US in one plan")


def twelvedata_quote(symbol: str) -> ProviderResult:
    return _needs_key("twelvedata", "TWELVEDATA_API_KEY",
                      "free tier 800 credits/day, 85+ exchanges")


def marketstack_eod(symbol: str) -> ProviderResult:
    return _needs_key("marketstack", "MARKETSTACK_API_KEY",
                      "free tier 100 req/mo — EOD only")


def financialdatasets_fundamentals(symbol: str) -> ProviderResult:
    return _needs_key("financialdatasets", "FINANCIALDATASETS_API_KEY",
                      "clean fundamentals API, free tier")


def nasdaq_data_link(query: str) -> ProviderResult:
    return _needs_key("nasdaq_data_link", "NASDAQ_DATA_LINK_API_KEY",
                      "premium datasets mostly paid")


# ------------------------------------------------------------------ SEC XBRL

def edgar_company_facts(cik: str) -> ProviderResult:
    """SEC XBRL companyfacts — point-in-time fundamental facts.

    Returns the raw facts tree; callers extract us-gaap concepts
    (Revenues, NetIncomeLoss, Assets, ...). ~4MB per large filer —
    cache aggressively. This is the PIT fundamentals goldmine.
    """
    try:
        cik10 = str(cik).zfill(10)
        resp = requests.get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json",
            headers=UA, timeout=60)
        resp.raise_for_status()
        return _ok("sec.edgar.companyfacts", resp.json(),
                   cik=cik10,
                   meta_size=len(resp.content))
    except Exception as exc:  # noqa: BLE001
        return _err("sec.edgar.companyfacts", exc)


class AltDataAdapter:
    name = "altdata_probe"

    def health(self) -> ProviderResult:
        return gdelt_articles("stock market", maxrecords=1,
                              timespan="1d")


register(AltDataAdapter())
