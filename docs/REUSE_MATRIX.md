# APEX — Reuse Matrix

What APEX reuses, from where, and through which adapter. "Adapter" means the
APEX module that isolates the dependency so providers can be swapped.

## Data providers

| Capability | Provider | Adapter | Fallback |
|---|---|---|---|
| India equity universe | NSE (`nsepython` → `EQUITY_L.csv`) | `apex.connectors.india.nse_equity_universe` | NSE CSV archive |
| BSE universe | BSE `ListofScripData` API | `apex.connectors.india.bse_equity_universe` | none (soft-fail) |
| NSE SME universe | NSE SME listing CSV | `apex.connectors.india.sme_universe` | none (endpoint 404 — see KNOWN_LIMITATIONS) |
| NSE announcements | nsepython → NSE corporate-announcements API | `apex.connectors.india.nse_announcements` | direct API call |
| BSE announcements | BSE `AnnSubCategoryGetData` | `apex.connectors.india.bse_corporate_actions` | none |
| India delivery % | jugaad-data bhavcopy | `apex.connectors.india.india_delivery_percent` | skipped if dep absent |
| US universe | SEC EDGAR `company_tickers.json` | `apex.connectors.us.edgar_company_tickers` | none |
| US filings index | SEC EDGAR `submissions` API | `apex.connectors.us.edgar_submissions` | none |
| US full-text search | SEC EDGAR full-text search | `apex.connectors.us.edgar_full_text_search` | soft-fail |
| OHLCV (both markets) | yfinance | `apex.analysis.prices` (parquet store) | — |
| US fundamentals | yfinance `.info` | `apex.connectors.us.yf_ticker_info` | — |
| Macro series | FRED / RBI / MOSPI public endpoints | `apex.connectors.macro` | soft-fail per series |
| News | RSS/Atom feeds | `apex.workers.news` (rss_collection) | — |
| JS-heavy pages | Playwright/Chromium | `apex.workers.browser` | — |

## Platform reuse (global-market-scanners)

| Capability | Source module | Used by |
|---|---|---|
| Market holiday calendars | `market_holidays.py` | `apex.scheduler` (business-hour scheduling) |
| DuckDB warehouse patterns | `warehouse.py` | `apex.analysis.prices` parquet store |
| yfinance price path | GMS scanners | APEX market-data workers (same dep, isolated store) |
| FastAPI serving pattern | `serve.py` | `apex.api.main` |

## Screener reuse (vendored)

| Capability | Screener command/module | Used by |
|---|---|---|
| Backtesting | `screener backtest-rolling/-historical/-monte-carlo` | Manual/CLI validation of APEX signals |
| Walk-forward validation | `screener optimize walk-forward` | Prediction-model evaluation |
| Screens | `screener screen/conviction/garp/...` | Cross-check APEX opportunity scores |
| Options/event studies | `screener options`, `earnings-pead` | Derivatives & event workers' research baseline |

APEX does **not** import screener internals; it shells out or uses it as a
separate CLI so the two can evolve independently.

## AI layer

| Capability | Provider | Adapter |
|---|---|---|
| Classification/extraction | Ollama (local) | `apex.ai.ollama` |
| Structured output validation | Pydantic | `apex.ai.schemas` |
| Embeddings | Ollama embedding models (optional) | `apex.ai.ollama` |

## Deliberately not reused

- GMS `market_store.py` (Cassandra/Kafka dependency) — APEX uses SQLite +
  parquet instead.
- Screener `~/.screener/` state — APEX keeps its own `data/` store.
- Any paid/real-time data vendor — none configured; see
  `DATA_PROVIDER_AUDIT.md`.
