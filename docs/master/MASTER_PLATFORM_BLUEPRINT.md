# Master Platform Blueprint — reconciliation

The blueprint's 12 capabilities mapped onto what actually exists in
this repository today. Statuses: **built** (works with real data),
**partial** (real but incomplete), **missing**.

| # | Capability | Status | Where |
|---|---|---|---|
| 01 | Universal data acquisition | partial | `connectors/` (yfinance, SEC EDGAR/XBRL, NSE via nsepython, BSE, RSS, GDELT); no plugin contract registry yet |
| 02 | Lakehouse / evidence store | partial | parquet prices + SQLite ORM (`models.py`, ~40 tables); raw docs in `Document`; no DuckDB/Polars lakehouse, no object store |
| 03 | Entity & relationship intelligence | partial | `Security`/`Issuer`/`SecurityAlias`/`Person`/`Relationship` (temporal edges w/ evidence); `entities.py` resolution; person/investor population sparse |
| 04 | Market intelligence | partial | OHLCV + delivery% + volume/liquidity workers; no options/derivatives surface, no breadth index yet (`analysis/anomaly.py` partial) |
| 05 | Corporate intelligence | partial | `FundamentalSnapshot` (US XBRL only), filings→events; no IN XBRL, no order-book extraction |
| 06 | Information intelligence | built | `workers/news.py` (RSS+GDELT+per-symbol), `ollama_worker` extraction, `classifier/entities/events/cross_market`, dedupe+corroboration |
| 07 | Global/macro/alt intelligence | partial | `connectors/altdata.py` (GDELT, macro series); `RegimeHistory`; no shipping/satellite/hiring — correctly deferred (paid/licensed) |
| 08 | Research laboratory | built | `ml/zoo.py` (6 members), `meta.py` (chrono OOF stacking, DMA/BMA/regime weights, ablation, diversity), `econometrics`, `statistical`, `deep`, `foundation` modules; `ModelRegistry`/`ModelRun` tables |
| 09 | Strategy laboratory | partial | `strategies/registry.py` + `integrations/screener_bridge.py` + `/api/strategies`, `Hypothesis`/`AlphaCandidate`/`AlphaExperiment` models; no autonomous hypothesis generation loop |
| 10 | Forecasting/decision/risk | built | `decisions.py` (UP/DOWN/NEUTRAL/ABSTAIN, calibrated bands via `quantile.py`), `briefing.py` 10 gates → ONE pick/NO_RECOMMENDATION, `policy_eval.py` |
| 11 | Investment products/interface | partial | `/api/briefing`, `/api/intelligence/*`, dashboard HTML, watchlists, alerts; no research terminal UI, no portfolio simulator UI (`analysis/portfolio*.py` exist headless) |
| 12 | Evaluation/continuous improvement | partial | `PredictionOutcome` tracking, `DirectionEval`, `evaluate_wf` (walk-forward/purged/rolling), drift module, `policy_eval`; no scheduled evidence-pack report |

## Cross-cutting

- **Scheduler**: `workers/` + `registry.py` + `WorkerHeartbeat`/`JobCheckpoint`/`WorkerFailure` — daily/market_open schedules per market; no event-driven orchestration yet.
- **Extensibility**: `zoo.get_model` registry + `ProviderResult` connector envelope exist, but there is **no unified plugin contract** (schema/license/health/version per the blueprint §24). This is the top architectural gap.
- **PIT**: features causal by construction; `OwnershipSnapshot.pattern_date` + `Event.published_at/event_date` preserve reporting delays; fundamentals PIT for IN missing.
- **Hardware**: all CPU; LightGBM/XGBoost/CatBoost optional deps; Ollama optional for NLP.

See `EXISTING_REPOSITORY_AUDIT.md` for the file-level inventory and
`ARCHITECTURE_GAP_ANALYSIS.md` for prioritized gaps.
