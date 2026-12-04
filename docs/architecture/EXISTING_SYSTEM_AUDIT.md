# EXISTING SYSTEM AUDIT — global-market-scanners / APEX

**Audit date**: 2025-12-04 · **Baseline**: 209 tests passing, commit `bd458d8`
**Update 2025-12-04 (commit `2b265db`+feature-v2)**: 284 tests passing.
Deltas since baseline audit: unified decision engine (`research/decisions.py`
+ `ml/meta.py` OOF stacking/DMA/BMA/regime-aware), §8 explanation engine
(`research/explain.py`), §9 drift detection (`research/drift.py`),
119-source data programme (`connectors/altdata.py` + `sources.py`),
external feature families (`ml/external.py`), econometrics module
(`ml/econometrics.py`), feature factory expanded 35→**54 features**
(registry v2: +Parkinson/GK vol, downside dev, skew/kurt, ES, max-DD,
Chaikin A/D slope, vol-price corr, RSI/MACD/ADX/BB%/stoch/Donchian,
momentum accel/efficiency/reversal/vol-adj momentum). Model zoo now 45
registered / ~27 runnable (torch+catboost installed since baseline).
Canonical contracts tables (feature_definitions, model_runs,
alpha_candidates/experiments, ensemble_predictions,
direction_predictions/evals) landed in `886ac50` — several §7 "NEW"
items in TARGET_ARCHITECTURE are now DONE.
**Scope**: full repo incl. vendored `screener/` (~253 files) · verified by
inspection + live runs, not by trusting prior claims.

---

## 1. Module inventory & responsibilities

### `apex/` — the platform (95 Python files)

| Package | Files | Responsibility | Status |
|---|---|---|---|
| `apex/db.py`, `apex/models.py` | 2 | SQLAlchemy schema: 27 tables | **Working** — rich coverage of §24 list |
| `apex/connectors/` | 4 | Provider adapter protocol (`ProviderAdapter`, `ProviderResult`, registry) + india/us/macro adapters | Working abstraction; thin — most data still flows through direct yfinance calls |
| `apex/workers/` | 15 | Scheduler workers: market_data, news, signals, fundamental_analysis, evaluate (outcome resolution), universe, documents, entities, alerts, analysis, health, ollama, predictions, browser | **Working** — heartbeats + failure tables; scheduler via `apex run` |
| `apex/analysis/` | 23 | backtest(+costs), pairs(+backtest), event_study, factor_research/factors, forensics, fundamentals, growth, magic_formula, options, pit_panel, portfolio, prices, regime, risk, scoring, screens, signal_lifecycle, sizing, stress, technical, validation, valuation, anomaly, data_quality | **Working** — the quant core |
| `apex/ml/` | 12 | features, tasks, datasets, zoo, evaluate, walkforward, ensemble, alphasearch, statistical, quantile, importance, models | **Working** — see §4 |
| `apex/research/` | 6 | company_report, recommender, search, gates, experiments, resources | Working; recommender is the §19 product layer (partial) |
| `apex/ai/` | 4 | ollama client, router, evaluate, schemas | Working — local-LLM assist only, no paid APIs |
| `apex/api/` | 1 | FastAPI app + dashboard | Working — single HTML page |
| `apex/predictions/`, `apex/intelligence/`, `apex/strategies/`, `apex/eval/`, `apex/integrations/`, `apex/deploy/`, `apex/migrations/` | ~15 | Prediction ledger, entity/event intelligence, strategy registry, eval harness, integrations, deploy configs, alembic | Partially wired — see §7 |
| `apex/cli.py`, `apex/__main__.py` | 2 | ~45 CLI commands | Working |

### `screener/` — vendored secondary repo (~253 files)

Subpackages: `backtester, criteria, earnings_backtest, factors, indicators,
operator, options, research, scoring, sector_rotation, strategies,
unusual_volume, assets, commands`.

**Integration quality**: accessed through a bridge
(`run_screen('us','ema',universe=...)`) plus selective ports into
`apex/analysis/` (sizing rules, some screens). **Not** a disconnected copy —
but also not deeply integrated: screener signals have no lifecycle feed
(KNOWN_LIMITATIONS #34), and the bridge path is slow for full universes.

### Root-level legacy scanners

`full_*_market_scan.py`, `ml_signal_engine.py`, `ml_viability.py`,
`screen_viability.py`, `apply_costs.py`, `notebooks/` — the **original**
scanner codebase (DVM/Piotroski/Coffee-Can scans, viability backtests).
Functional but largely superseded by `apex/`; kept for the Excel-export
workflows. Some duplication with `apex/analysis/` (see §6).

---

## 2. Working capabilities (verified)

- **Security master**: 27-table schema — Issuer, Security, SecurityAlias,
  Listing, Document, NewsItem, Event/EventSecurity, Relationship, Person,
  GovernmentContract, PolicyExposure, FundamentalSnapshot, SignalScore,
  RegimeHistory, Prediction/PredictionOutcome, ModelRegistry,
  WorkerHeartbeat/JobCheckpoint/WorkerFailure, Alert, Watchlist,
  DocumentChunk, ResearchReport, Signal, Hypothesis. Coverage: IN 7,779 /
  US 10,348 securities.
- **Market data**: parquet OHLCV store (~382 files, ~1y daily bars),
  yfinance fetch path, index series (SPY, ^NSEI).
- **Workers**: hourly scheduler; fundamental worker accrued 241 PIT
  snapshots in one manual run.
- **Quant engine**: rule backtester w/ market-specific costs (India STT/
  brokerage vs US SEC/TAF), 10 signal rules, pairs diagnostics + 2-leg
  backtest, event study, factor IC, Piotroski/Greenblatt/Magic Formula,
  forensics, valuation, options (US), regime, stress, portfolio weighting.
- **ML platform**: 33 causal features (truncation-verified), 6 task
  families, 38-model zoo (19 runnable), walk-forward/purged-CV, ensembles
  (uniform/weighted/rank), bounded alpha search w/ multiple-testing
  correction, per-series ARIMA/GARCH/Kalman/HMM, quantile bands,
  permutation importance.
- **Product**: `apex recommend` — ranked picks w/ probabilities,
  fundamentals, catalysts, thesis, ATR invalidation, validation badge.
- **Infra**: FastAPI + dashboard, ~45 CLI commands, 209 tests.

## 3. Integration quality of the secondary repo

**Verdict: partial, honest, not faked.** The vendored `screener/` runs
through `apex/analysis/screens.py` bridge for screen evaluation; sizing
rules were *ported* (not imported) into `apex/analysis/sizing.py`.
Genuine reuse; no duplicate DB, no parallel universe definitions.
Gap: screener-originated signals bypass the lifecycle FSM.

## 4. Model coverage

- **Runnable (19)**: numpy logistic/ridge; sklearn logistic/ridge/lasso/
  elastic-net/Bayesian-ridge/SVR/SVC; RF, ExtraTrees, HistGB (clf+reg),
  sklearn GBM, XGBoost, LightGBM (clf+reg), IsolationForest.
- **Stubbed honestly (19)**: ARIMA/SARIMA/GARCH/Kalman/HMM (per-series
  runners exist in `statistical.py` — not panel models), CatBoost,
  quantile_gbm (real impl in `quantile.py`), all deep (7), foundation
  (Chronos/TimesFM), graph (GCN/GraphSAGE), RL (PPO/A2C).
- **Blockers**: torch absent (no cp314 wheel path used), hmmlearn/catboost
  no wheels, foundation models need weights + licence review.

## 5. Data coverage limitations

- **~1y daily bars only** — the binding constraint on every OOS metric
  (AUC ≈ 0.55 on C_outperform is data-limited, not model-limited).
- No intraday, no bid/ask, no VWAP history; volume present.
- Fundamentals: snapshot-level PIT only (PIT w.r.t. *retrieval*, not
  fiscal period); single generation accrued — multi-date panels need
  worker runs over time.
- No delisted securities, no historical index membership, no ISIN/CUSIP
  coverage verified, no corporate-action table populated.
- Events/news exist but sparse; no earnings-transcript or filing-text
  corpus beyond stored documents.

## 6. Duplicate / overlapping implementations

| Area | Copies | Assessment |
|---|---|---|
| Backtesting | `apex/analysis/backtest.py` (rules+costs) vs `screener/backtester/` vs legacy `screen_viability.py` | Three engines, different scopes. **Keep all** — they answer different questions; document which to use when. Do NOT merge blindly. |
| Screens | `apex/analysis/screens.py` (Lynch/GARP/quality) vs `screener/` screen catalog | Bridge is the integration point; acceptable. |
| Valuation | `apex/analysis/valuation.py` vs legacy scanners' Piotroski | apex version is canonical; legacy kept for Excel workflows. |
| Features | `apex/ml/features.py` (33) vs `screener/indicators/`+`factors/` | **Gap**: screener indicators are NOT in the feature store — §7 feature factory is incomplete vs directive §7 list. |

## 7. Broken / incomplete workflows

- `apex/intelligence/`, `apex/predictions/`, `apex/strategies/`,
  `apex/eval/` — present but thinly wired; prediction ledger resolves
  outcomes on schedule but long-horizon (>20d) outcomes need wall-clock
  time. No confirmed end-to-end "predict → rank → recommend → track"
  scheduled loop yet — `recommend` is on-demand CLI only.
- Lifecycle reaper covers apex-native signal types only.
- `quantile_gbm`/`arima`/etc. zoo entries are stubs *by design* — real
  code lives in sibling modules; zoo entries point at them in notes.
- No experiment tracker (MLflow or equiv.) — `model_registry` +
  `eval` registry partially cover it but lack hyperparameter/seed/
  data-version fields required by §10.
- No canonical feature registry table — features are code-defined in
  `features.py` (documented, tested) but not versioned in DB (§24 gap).
- No alpha lifecycle table (§12 states machine not persisted).
- No stock_rankings/recommendation_snapshots tables — recommendations
  are computed on demand, not snapshotted (§26 "what did we recommend
  30d ago" is NOT answerable today — **critical gap**).

## 8. Lookahead / survivorship risks — honest assessment

| Risk | Status |
|---|---|
| Feature lookahead | **Mitigated** — truncation test in suite; causal by construction |
| Label leakage | **Mitigated** — NaN-label drop + embargo in walk-forward + holdout in predict_latest |
| Random splits | **Mitigated** — all eval paths time-ordered |
| Survivorship bias | **OPEN** — universe = currently-listed only; delisted absent (§6 directive violation until data sourced) |
| PIT fundamentals | **Partial** — snapshot PIT exists; fiscal-period PIT needs EDGAR companyfacts parse |
| Index membership history | **OPEN** — benchmarks are point series, not membership-aware |
| Corporate actions | **OPEN** — adjustment relies on provider-adjusted closes; no CA table |

## 9. Technical debt

1. Shallow price history (~1y) — backfill is the highest-leverage fix.
2. `screener/` vendored copy drifts from upstream `fin/screener`.
3. Some legacy root scanners duplicate apex analysis (acceptable, but
   undocumented which is canonical — now documented here).
4. `zoo._xy_arrays` is a private helper imported by CLI/alphasearch —
   should be promoted to a public API.
5. Ensemble weights are fixed/inverse-error — no learned stacking.
6. No resource profiles (LOCAL/STANDARD/CLOUD/RESEARCH per §22) —
   everything runs eagerly.
7. API/dashboard is single-page; §27 wants ranked discovery views.
8. 24 uncommitted-then-committed files landed in one commit — history
   is coarse; future milestones should commit per-phase.

## 10. Implementation priorities (feeds TARGET_ARCHITECTURE)

1. **Canonical schemas** (§3): prediction schema, feature registry,
   signal schema, eval framework — currently implicit in code.
2. **Recommendation snapshots + stock_rankings tables** — makes §26
   answerable; prerequisite for all monitoring.
3. **Experiment tracker fields** on model_registry (hyperparams, seed,
   data version, split spec) — §10 compliance.
4. **Price-history backfill** — data depth beats every model upgrade.
5. **Alpha lifecycle persistence** — §12 state machine.
6. **Stacking ensemble + regime-aware weighting** — §11.
7. **Feature factory expansion** toward §7 list (Parkinson/GK vol,
   OBV, Amihud, RSI/MACD/ADX, valuation percentiles, xsec ranks).
8. **Torch decision** — user-level install choice; unblocks Phase 7.
