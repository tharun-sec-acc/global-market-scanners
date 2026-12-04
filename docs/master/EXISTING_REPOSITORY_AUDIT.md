# Existing Repository Audit

Audit date: 2026-12-04. Tree: `apex/` package, `tests/`, `docs/`,
`data/` (parquet prices + SQLite `apex.db`).

## Package inventory

| Path | Contents | Assessment |
|---|---|---|
| `apex/connectors/` | `base.py` (ProviderResult/ProviderAdapter), `india.py` (yfinance universe, BSE actions, delivery%), `india_filings.py` (nsepython: shareholding, bulk/block, FII/DII, company info, circulars, results), `edgar*.py`/`secfacts` (US filings/XBRL), `altdata.py` (GDELT, macro), `prices` fetch | Real connectors, honest error envelopes. **No capability metadata** (license, rate limits, coverage) — gap. |
| `apex/workers/` | `base.py` (Schedule, heartbeat, checkpoint, stop flag), `registry.py` (23 workers), market_data, news (RSS/GDELT/per-symbol), filings IN/US, documents, entities, ollama, analysis suite (fundamental/technical/volume/derivatives/sector/cross_market/scoring), signal_synthesis, prediction, backtest_eval, briefing ×2, alerts, health, ownership, universe | Solid scheduler. Schedules are per-worker constants — no market-calendar abstraction. |
| `apex/models.py` | ~40 tables: securities/issuers/aliases/listings, documents/news/events(+securities), relationships, fundamentals, scores, regime, predictions(+outcomes), model registry/runs, workers/heartbeats/checkpoints/failures, alerts, watchlists, persons, doc chunks, gov contracts, policy exposure, research reports, signals, hypotheses, feature defs, alpha candidates/experiments, rankings, recommendation snapshots, ensemble/direction predictions(+eval), portfolio sim, ownership snapshots | Rich schema; mostly populated for IN/US equities. Person/investor tables under-populated. |
| `apex/intelligence/` | `classifier.py`, `entities.py`, `events.py`, `cross_market.py`, `ownership.py`, `briefing_intel.py` | Event pipeline real; ownership verified live (179 deal events). |
| `apex/ml/` | `datasets.py` (universe→panel→labels), `features.py` (54 causal features), `tasks.py` (6 precisely-defined targets), `zoo.py` (model registry), `meta.py` (chrono_wf OOF, fit_meta honest eval, member_diversity, ablation, DMA/BMA/regime weights), `quantile.py` (return bands), `walkforward.py`, `evaluate.py`, `econometrics.py`, `statistical.py`, `deep.py`, `foundation.py`, `external.py`, `contracts.py` (immutable snapshots), `rankeval.py`, `alphasearch.py` | Strongest area. chrono_wf OOF + holdout-tail meta metrics landed 2026-12-04. |
| `apex/research/` | `decisions.py` (per-symbol UP/DOWN/NEUTRAL/ABSTAIN + rankings + evidence), `briefing.py` (10 gates, funnel, near-misses, what_changed intel, session label), `policy_eval.py` | Product core. |
| `apex/analysis/` | prices store, technical, fundamentals, valuation, risk, costs, backtest, event_study, factors/factor_research, anomaly, regime, portfolio(+build), sizing, stress, forensics, data_quality, validation, pit_panel, options, pairs, screens, growth, magic_formula, signal_lifecycle | Broad quant toolkit; much is library code not yet wired into daily path. |
| `apex/strategies/` | `registry.py` — screener-bridge strategies | Thin vs blueprint §15 (15 families). |
| `apex/api/main.py` | FastAPI: overview, securities, events, scores, predictions, briefing, regime, workers, universe, documents, alerts, discovery, signals, strategies, watchlists, experiments, ml models, kb, intelligence/* | Working JSON API + single-page dashboard. |
| `apex/ai/` | `ollama.py`, `router.py`, `schemas.py`, `evaluate.py` | Optional LLM extraction; not required for core path. |
| `apex/eval/`, `apex/predictions/` | ledger, news_classification.jsonl | Light. |
| `apex/migrations/`, `alembic.ini` | schema migrations exist | SQLite create_all is primary path. |

## Secondary repo

`screener` (sibling directory `C:\Users\SI1107\fin\screener`) is a
separate uv-based CLI with its own backtester — bridged read-only via
`apex/integrations/screener_bridge.py` and `/api/strategies`. Not a
submodule; treat as external data source.

## Mock/incomplete/misleading — honest list

- `OwnershipSnapshot.promoter_pledged_pct/fii_pct/dii_pct` — columns
  exist, producer doesn't populate them (nsepython summary lacks
  those fields; XBRL needed). NULL ≠ zero.
- `Person` table — schema only; no SAST/insider producer yet.
- `Relationship` — schema + evidence fields; population sparse.
- `strategies/registry.py` — registry exists; most blueprint strategy
  families unimplemented.
- Agents (blueprint §20) — **none exist**; correctly deferred until
  evidence pipeline matures.
- Alternative data (satellite/shipping/hiring) — none; requires paid
  sources, deferred by design.
- Intraday data — daily bars only.
- US fundamentals — real (SEC XBRL); IN fundamentals — price-only.

## Resource profile

i5 CPU / 16 GB / no GPU. Hot paths: parquet price loads (~3k IN
files), feature panel builds, GBM fits. Ollama optional. No Redis/MQ —
single-process scheduler + SQLite is the correct size for now.
