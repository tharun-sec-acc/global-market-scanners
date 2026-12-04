# APEX Repository Audit & Integration Matrix

Audit date: this session. Scope: `global-market-scanners` (primary),
`screener` (`fin/screener`, secondary, uv-based CLI), vendored
`screener/` copy inside the primary repo, and the `fin/` folder.

Status legend: **C** complete · **P** partial · **B** broken/concern ·
**S** only in screener · **M** missing both · **D** duplicated ·
**X** external/licensing · **N/A** not appropriate.

---

## 1. Repository structure

### `global-market-scanners/` (primary — git repo)

- `apex/` — the APEX application package (76 py files):
  - `analysis/` — prices, fundamentals, factors, factor_research,
    technical, screens, valuation, forensics, risk, portfolio,
    backtest, event_study, pairs, stress, validation, anomaly,
    regime, growth, scoring, data_quality, options, signal_lifecycle.
  - `connectors/` — india, us, macro provider abstraction.
  - `workers/` — scheduler-driven: market_data, news, signals,
    predictions, analysis, documents, entities, alerts, universe,
    health, ollama_worker, evaluate, browser, base/registry.
  - `api/main.py` — FastAPI app + single-page `_DASHBOARD_HTML`.
  - `models.py` — SQLAlchemy schema: Issuer, Security, Listing,
    SecurityAlias, Document, NewsItem, Event, EventSecurity,
    Relationship, FundamentalSnapshot, SignalScore, RegimeHistory,
    Prediction(+Outcome), ModelRegistry, WorkerHeartbeat,
    JobCheckpoint, WorkerFailure, Alert, Watchlist(+Item), Person,
    DocumentChunk, GovernmentContract, PolicyExposure,
    ResearchReport, Signal, Hypothesis.
  - `research/` — gates (validation vocabulary), experiments registry,
    resources (KB), company_report (17 sections).
  - `ml/` — evaluate harness + numpy baselines.
  - `strategies/registry.py` — 36 strategy cards, all `unvalidated`.
  - `integrations/screener_bridge.py` — shells `python -m screener`
    screen → apex `Signal` rows.
  - `predictions/ledger.py`, `intelligence/` (classifier, events,
    entities, cross_market), `ai/` (ollama, router, schemas,
    evaluate), `migrations/` (alembic).
- `screener/` — **vendored copy** of `fin/screener/screener/`
  (~249 py files, near-identical tree). Runs via `python -m screener`
  inside the apex venv — verified `--help` works.
- Legacy top-level scripts (~80 files): `pit_backtest.py`,
  `marketdata.py`, `portfolio.py`, `risk.py`, `dvm_engine.py`,
  `quality_factor.py`, `factor_research.py`, `pead_factor.py`,
  `options_iv.py`, `crowding.py`, `survivorship.py`, `warehouse.py`,
  `watchlists.py`, `dashboard.py`, `serve.py`, etc. — pre-apex
  research code, partially superseded by `apex/analysis/`.
- `docs/`, `tests/` (apex suite: 132 passed, 1 skipped), `data/`,
  `deploy/`, `scripts/`, `architecture/`, `notebooks/`, parquet
  stores, `pit_backtest*.db`, `viability_summary*.db`.

### `fin/screener/` (secondary — separate uv project, git repo)

- `screener/` package (248 py files): `backtester/` (historical,
  rolling, core, metrics, data, pine, sizing, optimization,
  factor_tearsheet, vbt_sweep), `criteria/plugins/`, `scoring/`,
  `strategies/plugins/`, `factors/`, `options/` (12 modules),
  `earnings_backtest/`, `commands/`, `unusual_volume/`, `operator/`,
  `sector_rotation/`, `research/`, plus top-level `garp.py`,
  `insiders.py`, `rs_breakout.py`, `minervini.py`, `conviction.py`,
  `seasonality.py`, `index_inclusion.py`, `institutional.py`,
  `filings.py`, `pledge.py`, `history.py`, `universes.py`, `fmp.py`,
  `providers.py`, `scanner.py`.
- 200 test files, `uv.lock`, `screener.yaml`, `universes.yaml`,
  `design/`, `docs/` (incl. `docs/options.md`, ADRs).
- Skill-verified CLI surface: `screen`, `backtest-rolling`,
  `backtest-historical`, `vbt-sweep`, `factor-tearsheet`,
  `research-report`, `conviction`, `earnings-backtest`,
  `earnings-pead`, `filings`, `history-backup`, plus screen aliases
  (`garp`, `rs-breakout`, `unusual-volume`, `promoter-buys`, ...).

### `fin/global-market-scainers/`

Stale non-git duplicate of an older scanners tree. **Not a source of
truth; nothing written there.** Recommend deletion by user.

### `fin/` root

Only the three project dirs + this audit target. No stray docs found
beyond the repos above.

---

## 2. Comparison matrix (30 dimensions)

| # | Capability | scanners/apex | screener | Verdict |
|---|---|---|---|---|
| 1 | Data ingestion | connectors/{india,us,macro} + workers/market_data + price parquet store | providers.py, fmp.py, TradingView scanner, NSE bhavcopy, yfinance, openscreener | **D** — different stacks; apex owns persistence, screener owns breadth |
| 2 | Security master | Issuer/Security/Listing/SecurityAlias/Person — normalized, PIT-aware | symbols.py, universes.py — ticker-level, less normalized | **C (apex)** — screener maps onto it via bridge |
| 3 | Market coverage | IN+US, NSE/BSE+NYSE/NASDAQ intent; SME unverified | IN+US, TradingView universes incl. SME-ish lists | **P** — neither proven full-market |
| 4 | Stock screening | analysis/screens.py (Lynch/GARP/MF/quality) + screener bridge | criteria/plugins + scoring + screen aliases — much broader | **D** — bridge already unifies signals |
| 5 | Technical indicators | analysis/technical.py | indicators/, criteria plugins — far broader | **D** — screener wins breadth; apex wins normalization |
| 6 | Fundamental analysis | fundamentals.py, growth.py, forensics.py | financials.py, enrich.py, sector_rotation | **D** |
| 7 | Financial statements | factors.py frames + forensics + valuation | FMP/screener.in statements | **D** — different providers |
| 8 | Valuation | valuation.py: DCF FCFF/FCFE, DDM, RIM, reverse DCF, comps, net-net, Graham, Altman, Beneish | garp.py only | **C (apex)** |
| 9 | Quant factors | factor_research.py (IC/deciles/panels), factors.py | factors/recipes.py, factor_tearsheet | **D** — complementary: apex=research, screener=production recipes |
| 10 | Options/derivatives | options.py NEW (BSM, IV, greeks, PCR, max pain) — US/yfinance only | options/ full layer: NSE bhavcopy, CBOE, yf chains, panels, position backtest | **S→partial port** — apex now has analytics; screener has data+backtest |
| 11 | Earnings analysis | event_study.py (CAR), predictions ledger | earnings_backtest/, PEAD sim, earnings_dates providers | **S** — PEAD engine is screener-only |
| 12 | Corporate actions | connectors/india.bse_corporate_actions + price-store adjustment | corporate-actions handling in backtester data layer | **P** — connector exists, no dedicated model/history table |
| 13 | News/events | intelligence/ (classifier, events, entities), workers/news, Event model | news_sentiment.py legacy, report_theme.py | **P (apex)** |
| 14 | Insider/promoter | governance endpoint, pledge via screener | insiders.py, pledge.py, promoter-buys screen | **S** — screener stronger for IN |
| 15 | Institutional ownership | governance/{id} endpoint | institutional.py (13F) | **S** |
| 16 | Backtesting | analysis/backtest.py (signal-fn, costs?) + validation.py suite | backtester/ full engine: sizing rules, pine expr, rolling/historical, metrics, optimization | **S** — screener engine is far more complete |
| 17 | Strategy optimization | none | backtester/optimization/ + vbt_sweep + research-report | **S** |
| 18 | Portfolio construction | portfolio.py 8 schemes + stress.py | portfolio.py legacy top-level | **C (apex)** |
| 19 | Risk management | risk.py, stress.py, validation.py | metrics.py, sizing.py risk rules | **D** — complementary |
| 20 | AI/LLM | ai/ollama + router + schemas + eval harness + model registry | none (agentio.py is I/O helper) | **C (apex)** |
| 21 | ML | ml/evaluate + numpy baselines; sklearn absent | ml_viability legacy scripts only | **P (apex)** |
| 22 | Research reports | research/company_report.py 17 sections + /report API | html_report.py, report_theme.py, conviction.py | **D** |
| 23 | Alerting | workers/alerts.py + Alert model + Telegram push (token/chat env) | — | **C (apex)** — delivery path exists; dedup/fatigue rules partial |
| 24 | API | FastAPI ~80 routes + dashboard HTML | api.py (screener's own) | **C (apex)** — screener api not bridged |
| 25 | Dashboard | single HTML page in api/main.py | html_report.py, display.py | **P** — no real frontend in either |
| 26 | Database | SQLite via SQLAlchemy + alembic + apex.db | history.db SQLite, Turso mirror option | **C (apex)** — single DB preserved |
| 27 | Scheduling | workers/ + scheduler.py + heartbeats | — (CLI-driven) | **C (apex)** |
| 28 | Testing | 132 apex tests + legacy tests/ dir | 200 test files, ruff+mypy clean per AGENTS | **D** — both real |
| 29 | Deployment | deploy/ + docker-compose + Makefile | uv project, justfile | **P** |
| 30 | Documentation | docs/METHODOLOGY, KNOWN_LIMITATIONS, ARCHITECTURE* | docs/, design/, ADRs, USER_GUIDE | **D** |

## 3. Feature inventory (condensed — highest-signal rows)

| Feature | Repo | Location | Does | Quality | Decision |
|---|---|---|---|---|---|
| Screen→Signal bridge | apex | integrations/screener_bridge.py | shells vendored screener, writes Signal rows | Works (verified import; live run untested this session) | Retain |
| Pine expression engine | screener | backtester/pine.py (42KB) | safe expr eval for backtest entries | Mature, tested | **Candidate port** — Part 19 custom screens; defer: needs data-contract adapter |
| Position sizing rules | screener | backtester/sizing.py | equal_slot/fixed_fraction/fixed_risk/atr_risk/inverse_vol | Mature | **Port-lite** — adapt sizing fns into apex backtest metrics; defer |
| Options data layer | screener | options/ (12 modules) | NSE bhavcopy, CBOE, yf, greeks, PCR, position backtest | Mature | **Partial** — apex/options.py covers analytics; data layer stays in screener, callable via bridge later |
| PEAD/earnings backtest | screener | earnings_backtest/ | earnings-date providers, surprise, PEAD sim | Mature | Retain in screener; expose via bridge command later |
| Conviction card | screener | conviction.py | composite pillar score, PIT-aware | Mature | Retain in screener |
| Factor recipes | screener | factors/recipes.py | bar-derived factor formulas single-sourced | Mature | Retain — apex factor_research can consume same panels later |
| Optimization/sweeps | screener | backtester/optimization/, vbt_sweep | param search, walk-forward, MC | Mature | Retain in screener |
| Data-quality service | apex | analysis/data_quality.py NEW | freshness/completeness/duplicates/outliers/score | New, tested | Implemented |
| Options analytics | apex | analysis/options.py NEW | BSM, IV, greeks, PCR, max pain, IV rank | New, tested | Implemented |
| Signal lifecycle | apex | analysis/signal_lifecycle.py NEW | WATCH→…→EXPIRED deterministic FSM | New, tested | Implemented |
| Validation suite | apex | analysis/validation.py | DSR, bootstrap, MC tests, purged CV | Implemented prior cycle | Retain |
| 17-section report | apex | research/company_report.py | evidence-tagged sections | Implemented | Retain |
| ML eval harness | apex | ml/evaluate.py + models.py | time-split, metrics, registry | Implemented | Retain |

## 4. Gap analysis → this cycle's implementation

Verified-missing items implemented now (all tested, 23 new tests):

1. **Data-quality engine** (Part 14) — `analysis/data_quality.py`:
   OHLCV frame assessment (completeness, duplicates, gaps, OHLC
   consistency, invalid/extreme values, staleness → 0-100 score +
   verdict), fundamentals-snapshot scoring, universe coverage with
   explicit survivorship note, freshness report.
2. **Options analytics** (Parts 34-35, US scope) —
   `analysis/options.py`: BSM price/greeks, bisection IV, chain
   summary (PCR volume+OI, max pain descriptive), IV rank/percentile,
   nearest-ATM IV+greeks. India F&O documented as unsupported via
   yfinance (screener's NSE layer is the path).
3. **Signal lifecycle** (Part 39) — `analysis/signal_lifecycle.py`:
   deterministic WATCH→SETUP_FORMING→CONFIRMED_SETUP→INVALIDATED/
   AVOID/EXPIRED with cooldown recovery, absorbing terminals, full
   transition history in `Signal.evidence["lifecycle"]` (no migration).
4. **API**: `/api/options/chain`, `/api/data-quality`.

## 5. Integration decisions (screener → apex)

- **Keep the bridge pattern.** The vendored screener + subprocess
  bridge is the correct architecture: screener owns its dependency
  stack (uv), apex owns persistence/signals. Do NOT merge codebases.
- **Do not port pine.py/sizing.py yet.** They are backtest-internal;
  apex's backtester is a different contract. Port when a concrete
  screen-creation feature needs them (Part 19) — then adapt, not copy.
- **Options**: apex analytics + screener data layer = complement, not
  duplication. NSE F&O requires screener's bhavcopy path.
- **PEAD, conviction, optimization**: stay in screener; expose via
  bridge-style commands when dashboard needs them.
- **Reject**: screener's own api.py/dashboard as a second frontend —
  apex API is canonical.

## 6. Honest remaining gaps (not done — with reason)

- Full-market universe proof (all NSE/BSE/NYSE/NASDAQ listings incl.
  delisted) — no survivorship-free universe source integrated yet.
- PIT fundamentals panel — multi-date factor ICs still snapshot-bound.
- Real sklearn/xgboost estimators — not installed; numpy baselines only.
- Expression-language screens (Part 19) — screener pine exists but
  needs contract adapter; deferred.
- Next.js/frontend — dashboard remains single HTML page.
- Telegram alerting — implemented in workers/alerts.py; end-to-end
  delivery (real bot token + dedup/fatigue tuning) unverified.
- Backup/restore testing, systemd units — deploy/ exists, unverified.
- Political-exposure research (Part 33) — no verifiable data source
  integrated; correctly not fabricated.
- India F&O options chains — blocked on data source (screener bhavcopy
  path exists but not wired into apex API).
