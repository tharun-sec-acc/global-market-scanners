# Source Catalog

Access classes: **official API/feed**, **permitted public page**,
**restricted** (needs license/credentials — not used).

## India — implemented

| Source | Access | Cadence | Used by |
|---|---|---|---|
| NSE shareholding pattern (`nsepython.share_holding`) | public endpoint via nsepython handshake | quarterly data, polled rotating | `OwnershipWorker` |
| NSE bulk deals (`nsepython.get_bulkdeals`) | public endpoint | daily | `OwnershipWorker` |
| NSE block deals (`nsepython.get_blockdeals`) | public endpoint | daily | `OwnershipWorker` |
| NSE FII/DII flows (`nsepython.nse_fiidii`) | public endpoint | daily | `OwnershipWorker` |
| NSE company info (`nsepython.nse_eq`) | public endpoint | on demand | connectors |
| NSE announcements/circulars/annual reports/past results (`nsepython.*`) | public endpoint | daily | `IndiaFilingsWorker` |
| BSE corporate actions (`connectors/india.py`) | public page | daily | `IndiaFilingsWorker` |
| NSE delivery % (`connectors/india.py`) | public endpoint | daily | volume/liquidity |
| RSS news feeds (`workers/news.py`) | permitted feeds | hourly | news pipeline |
| GDELT DOC 2.0 API (`connectors/altdata.py`) | official API | daily | `GDELTWorker` |

## India — identified, not yet wired

| Source | Notes |
|---|---|
| BSE bulk/block deals page | HTML scrape — deferred; NSE covers most large caps |
| SEBI corporate filings curation | aggregate portal; per-company XBRL via NSE preferred |
| AMFI monthly MF portfolios | PDF/Excel — P1 work item |
| India tender portals (GeM, CPSE) | `GovernmentContract`/`PolicyExposure` models exist; connector pending |

## US — existing

| Source | Access | Used by |
|---|---|---|
| SEC EDGAR full-text + XBRL (`connectors/edgar*.py`, `secfacts`) | official API | `USFilingsWorker`, fundamentals |
| Yahoo Finance (`yfinance`) | unofficial; rate-limited | prices (both markets) |

## Honesty notes

- `nsepython` performs NSE's cookie handshake; raw `requests` gets 403.
  If NSE changes protection, connector returns `ok=False` — surfaced via
  `/api/intelligence/source-health`, never silently skipped.
- No paywalls/CAPTCHAs/auth are bypassed anywhere.
