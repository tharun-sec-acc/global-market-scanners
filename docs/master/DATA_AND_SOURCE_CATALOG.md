# Data & Source Catalog

Companion to `docs/intelligence/SOURCE_CATALOG.md` (intelligence-
specific). This file catalogs *all* acquisition with license/access
class. Rule: official APIs/feeds first; no paywall/CAPTCHA/auth
bypass; every source's status is verifiable via
`/api/intelligence/source-health`.

## Market data

| Source | Markets | Access | Status |
|---|---|---|---|
| Yahoo Finance (`yfinance`) | IN (.NS/.BO), US | unofficial, rate-limited | **core dependency — reliability risk**; daily bars only |
| NSE (nsepython) | IN | public endpoints + cookie handshake | verified live |
| BSE (HTML) | IN | public pages | corporate actions + scrip universe |
| SEC EDGAR | US | official API, fair-access | verified; XBRL companyfacts |

## India disclosures (verified 2026-12)

shareholding pattern (quarterly), bulk deals (daily), block deals
(daily), FII/DII flows (daily), company info, circulars, annual
reports, past results — all via `nsepython`.

## News/intelligence

RSS feeds (permitted), GDELT DOC 2.0 API (official), per-symbol
Google News, Ollama LLM extraction (local, optional).

## Macro/alternative

GDELT events, COT/macro series in `external.py` — experimental.

## Known reliability risks

1. **yfinance is the single price source for both markets** — no
   fallback. A paid/fallback provider (e.g. exchange-certified,
   Tiingo, Alpha Vantage, or broker API) is the top data-risk item.
2. NSE Akamai protection can break `nsepython` without notice —
   failures surface as `ok=False` + worker heartbeat, never silent.
3. BSE HTML scraping is brittle to markup changes.
4. Indian press depth is thin (RSS only); GDELT breadth ≠ depth.

## Not yet sourced (honest gaps)

IN XBRL fundamentals, SAST/insider Reg-7 disclosures, pledge detail,
AMFI MF portfolios, tender portals, market breadth/index
constituents history, options chains, intraday, alternative data.
