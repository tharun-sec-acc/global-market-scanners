# External Data Source Audit — 2026-12-04

Every source from the master URL catalogue was visited, classified, and
live-probed where programmatic access is plausible. Machine-readable
catalogue: `apex/connectors/sources.py` (`apex source-status`).
Raw probe output: `docs/data_sources/probe_results.json`
(57 reachable / 15 failed / 47 skipped-by-design out of 119 entries).

## Status legend

| status | meaning |
|---|---|
| `integrated` | working adapter in `apex.connectors`, verified live |
| `probe` | endpoint reachable, adapter pending |
| `needs_key` | free/paid API key required — honest stub returns the requirement |
| `manual` | no programmatic API; browser/xlsx export only |
| `blocked` | anti-bot / geo / auth wall from this environment |
| `paywall` | subscription content — not integrated |
| `fragile` | unofficial endpoint, may break — cache aggressively |

## INTEGRATED this pass (verified live, no key)

| source | endpoint | what it gives | adapter |
|---|---|---|---|
| SEC EDGAR | `data.sec.gov/api/xbrl/companyfacts/CIK{}.json` | **PIT XBRL fundamentals** — 512 us-gaap concepts for AAPL, frame-aware filed dates | `altdata.edgar_company_facts` |
| SEC EDGAR | `data.sec.gov/submissions/CIK{}.json` | filing index (8-K/10-Q/10-K dates → event study) | `us.edgar_submissions` (existing) |
| SEC EDGAR | `www.sec.gov/files/company_tickers.json` | ~10k filer universe | `us.edgar_company_tickers` (existing) |
| SEC EDGAR | `efts.sec.gov/LATEST/search-index` | full-text filing search | `us.edgar_full_text_search` (existing) |
| GDELT DOC 2.0 | `api.gdeltproject.org/api/v2/doc/doc` | global news event stream, ~15 min latency, both markets | `altdata.gdelt_articles` + `GDELTWorker` |
| World Bank | `api.worldbank.org/v2/country/{c}/indicator/{i}` | GDP/inflation/rates/debt/trade/market-cap, US+IN, to 2025 | `altdata.worldbank_*` |
| IMF DataMapper | `imf.org/external/datamapper/api/v1/{ind}/{cc}` | WEO macro (GDP, inflation, debt, CA) — **note: returns all 229 countries; filter client-side; latest years are forecasts** | `altdata.imf_*` |
| ECB SDMX | `data-api.ecb.europa.eu/service/data` | EURUSD, EURINR, 2Y yield — daily | `altdata.ecb_series` |
| CFTC COT | `publicreporting.cftc.gov/resource/jun7-fc8e.json` | weekly positioning (spec net, OI) — Socrata named fields, futures+options combined | `altdata.cftc_cot*` |
| OpenAlex | `api.openalex.org/works` | research metadata (polite pool) | `altdata.openalex_search` |
| Crossref | `api.crossref.org/works` | DOI-linked research | `altdata.crossref_search` |
| FRED | `fred.stlouisfed.org/graph/fredgraph.csv` | macro series no-key (existing) | `connectors.macro` |
| Google News RSS | `news.google.com/rss/search?q=` | per-symbol catalyst feed | `workers.news.fetch_symbol_news` |

## BLOCKED from this environment (verified)

- **NSE** (`nseindia.com`, `nsearchives`) — Akamai bot-wall, read timeouts.
  The cookie-session path (`nsepython`, announcements API) is degraded;
  `EQUITY_L.csv` timed out. Indian prices currently come via yfinance `.NS`.
- **BSE** (`bseindia.com`, `api.bseindia.com`) — HTTP 403 Access Denied
  without browser session cookies.
- **NiftyIndices, nasdaq.com, rbi.org.in, pib.gov.in** — timeouts/403.
- **data.gov.in CKAN** (`catalogs.json`) — 403; `api.data.gov.in/lists`
  returns metadata shell without key.

## NEEDS KEY (free tier available — stubs return honest errors)

`ALPHAVANTAGE_API_KEY` (incl. NEWS_SENTIMENT) · `TIINGO_API_KEY` ·
`EODHD_API_KEY` (best all-in-one for NSE/BSE+US) · `TWELVEDATA_API_KEY`
(85+ exchanges incl. NSE) · `MARKETSTACK_API_KEY` ·
`FINANCIALDATASETS_API_KEY` · `NASDAQ_DATA_LINK_API_KEY` ·
`FRED_API_KEY` (ALFRED vintages = true PIT macro) · BLS/BEA/EIA/Census
keys · FINRA · OECD SDMX · UN Comtrade · OpenCorporates · NewsAPI ·
Guardian · PatentsView (USPTO) · Reddit OAuth.

## MANUAL / PAYWALL / FRAGILE

- **RBI DBIE** (`data.rbi.org.in`) — Angular SPA, no public API;
  browser/xlsx export only. Repo rate etc. mirrored via FRED/WB.
- **MCA, MOSPI, SEBI filings, ICRA/CRISIL/CARE** — portal/captcha or paid.
- **NSE data vending, NYSE data products** — paid licences.
- **Google Trends** (pytrends), **Stocktwits public streams**,
  **Google Patents scrape** — fragile/unofficial; cache daily.
- **Seeking Alpha, Bloomberg, WSJ, FT, Barron's, Investing.com** —
  paywall/scrape-hostile; RSS where offered is already in `FEEDS`.

## Pipeline wiring (what connects where)

- **News/catalysts** → `NewsItem` table via `GDELTWorker` (30 min),
  `RSSWorker` (15 min, +5 new feeds), `fetch_symbol_news` for
  per-symbol catalyst sections in `decide`/`recommend` explainers.
- **Macro** → `connectors.macro.fetch_all_macro` (FRED) + new
  `worldbank_macro`/`imf_macro_snapshot` — feeds `analysis.regime`.
- **Positioning** → `cftc_cot_snapshot` — FX/index spec-net sentiment.
- **US fundamentals PIT** → `edgar_company_facts` — frame-aware XBRL;
  candidate to replace/augment yfinance fundamentals snapshots.
- **Local LLM** → `apex.ai.ollama` explains verified quantitative output
  only (per directive §D — never invents probabilities).

## Known gaps / next steps

1. NSE/BSE price+fundamentals depth is the binding constraint — a paid
   or key-gated source (EODHD/TwelveData) or Playwright session-cookie
   scraper is the realistic unblock.
2. `decide`/`recommend` don't yet consume GDELT/COT/macro features —
   wire as optional feature blocks in `ml.features` next.
3. IMF WEO latest years are forecasts — label before use in backtests.
4. COT `spec_net` is weekly lagged (Tuesday release) — PIT-safe.
