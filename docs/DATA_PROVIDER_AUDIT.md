# APEX — Data Provider Audit

Free/public providers APEX uses, with verified behaviour as of the build.
"Verified" means actually called during smoke tests, not assumed.

## India

| Provider | Coverage | Verified | Limits / caveats |
|---|---|---|---|
| NSE `nsepython` / `EQUITY_L.csv` | ~2,641 NSE equities | Yes — 2,641 rows synced | Series/industry fields sparse in CSV fallback |
| BSE `ListofScripData` | ~5,135 BSE scrips | Yes — after adding browser-like headers (Referer/Origin); plain UA gets 403 | No yfinance symbol mapping; duplicates NSE listings |
| NSE SME listing CSV | SME segment | **No — endpoint returns 404** | SME coverage currently absent; needs alternate source (see KNOWN_LIMITATIONS) |
| NSE corporate announcements API | Official announcements | Endpoint exists; nsepython path preferred | Requires session cookies for direct API; nsepython handles it |
| BSE announcements API | Corporate actions | Implemented, not yet exercised end-to-end | — |
| jugaad-data bhavcopy | Delivery %, bhavcopy | Optional dep; soft-fails if absent | Monthly files; intraday unavailable |
| yfinance `.NS` | OHLCV, info | Yes (shared GMS dep) | Delayed data; rate-limited; ticker changes break history |

## United States

| Provider | Coverage | Verified | Limits / caveats |
|---|---|---|---|
| SEC EDGAR `company_tickers.json` | ~10,348 filers | Yes — after fixing URL (`www.sec.gov`, not `data.sec.gov`) and UA (SEC rejects "localhost" UAs with 403) | Includes non-exchange filers (delisted, private) — needs enrichment filter |
| SEC EDGAR `submissions` API | Per-CIK filing index | Yes — 474 filing items ingested in first run | 10 req/s fair-access cap; requires declared UA |
| SEC full-text search | 8-K etc. full text | Implemented; endpoint shape unstable | Soft-fail path only |
| yfinance | OHLCV, fundamentals, options | Yes | Delayed; options chains partial for small caps |

## Macro / global

| Provider | Coverage | Verified | Limits |
|---|---|---|---|
| FRED | Rates, CPI, macro series | Implemented | Free API key recommended; rate limits |
| RBI / MOSPI public pages | India macro | Implemented | Page-structure drift risk; browser worker fallback |
| ECB press RSS | EZ policy | Yes — feed polled OK | RSS only |
| SEC press RSS | US regulatory news | Yes — 25 items | RSS only |

## News / RSS (verified in rss_collection run)

Working: Economic Times markets (50), Livemint markets (35), Business
Standard markets (35), SEC press (25), ECB press (15) → 160 new items.

Failed (recorded, retried next run):

- `moneycontrol.com` marketupdates.xml — HTTP 503
- `nseindia.in` corporateAnnouncements.xml — HTTP 404 (not a real feed; NSE
  announcements come via the API connector instead)
- `feeds.reuters.com` — DNS failure from this network
- `feeds.marketwatch.com` — HTTP 400
- `sebi.gov.in`, `fed.gov` press — 0 items (empty feeds or blocked)

Feed list is config-driven (`apex/config.py` / feed config); failures are
isolated per-feed and never block the worker.

## Timestamp semantics

- All provider timestamps normalised to UTC ISO-8601 in `ProviderResult`.
- `published_at` vs `retrieved_at` stored separately on news items — required
  for point-in-time correctness (no lookahead).
- Exchange timezones handled via `market_holidays.py` calendars; US DST and
  India IST (no DST) handled by the scheduler, not hardcoded offsets.

## Honest limitations

- **No real-time data.** Everything is delayed (yfinance EOD, RSS, filings).
  APEX is an intelligence/research system, not a trading feed.
- **No paid vendor.** Coverage of SME, intraday, options OI, and delivery %
  is partial — labelled as such in `apex.models` provenance fields.
- **EDGAR universe ≠ listed universe.** 10,348 filers include delisted and
  non-listed entities; a yfinance-enrichment filter is needed before treating
  it as the tradeable US universe.
