# HANDOFF — global-market-scanners / APEX

**Audience**: the next LLM (or human) continuing this repo.
**Last verified**: 307 tests passing, Python 3.14 venv, Windows/PowerShell.
**Read this first**, then `docs/RUNBOOK.md` (commands), `docs/METHODOLOGY.md`
(quant rationale), `docs/KNOWN_LIMITATIONS.md` (numbered caveats 1–42).

---

## 0. Environment & traps (read before running anything)

- Repo root: `C:\Users\SI1107\fin\global-market-scanners`. **NOT** the sibling
  `fin\global-market-scanners` vs `fin\global-market-scainers` — a stale
  near-identical directory exists; always confirm you're in `-scanners`.
- `fin\screener` is a **separate uv-based project** with its own AGENTS.md —
  do not run its tooling here. A vendored copy lives at `screener/` in this
  repo for the bridge.
- Python: always `.\.venv\Scripts\python.exe` from repo root, with
  `$env:PYTHONUTF8='1'` first. PowerShell has **no `&&` and no heredocs** —
  use `;` and the file tools, not `python - <<EOF`.
- Tests: `.\.venv\Scripts\python.exe -m pytest tests/apex -q`
  (isolated sqlite + tmp data dir via env vars set inside the test files).
- CLI: `.\.venv\Scripts\python.exe -m apex <cmd>` — full list in RUNBOOK §2.
- Price store: `data/prices/<CC>/<SYM>.parquet` — US ~10y daily bars
  (379 syms, backfilled); IN backfill in progress (~1.7k files and
  counting, 5y target). IN depth is still the binding constraint.
- DB: `data/apex.db` (SQLite). `fundamental_snapshots` accrues via the
  `fundamental_analysis` worker (~241 rows after one manual run).

## 1. Regression state (verified this session)

| Check | Result |
|---|---|
| `pytest tests/apex -q` | **307 passed, 1 skipped** |
| `apex zoo-status` | ~46 models registered, ~28 runnable, rest dep/stub-gated |
| `apex decide -m US --horizon 20d` | live UP/DOWN/NEUTRAL/ABSTAIN snapshots persisted |
| `apex source-status [--probe]` | 119-source audited catalogue |

If tests drop below 307 or `zoo-status` runnable count drops, something
regressed — investigate before adding features.

## 2. What is DONE (verified working, don't rebuild)

### Data & platform
- Dual-market security master (IN 7,779 / US 10,348 securities), unified
  `Security` model with `yf_symbol` provider refs.
- OHLCV price store (parquet per symbol), fundamentals snapshots with
  PIT fields (`period_end`/`filed_at`/`retrieved_at`), news/events/documents
  tables, model registry with lifecycle states.
- Scheduler + workers (`apex run`): market_data, news, signals,
  fundamental_analysis, evaluate (prediction-outcome resolution).
- REST API + single-page dashboard (`apex api`, port 8700).
- Signal lifecycle FSM wired into the signal worker incl. invalidation
  reaper (KNOWN_LIMITATIONS #34: pillar-scoped only).

### Quant research (`apex/analysis/`)
- Backtester with **market-specific transaction costs** (`costs.py`:
  India STT/brokerage/DP vs US SEC/FINRA — verified US net > IN net).
- Validation toolkit: walk-forward/expanding/rolling/purged-CV splitters,
  deflated Sharpe, multiple-testing correction (`validation.py`).
- Pairs trading: diagnostics + **two-leg backtest** (PIT hedge refit,
  z-score entry/exit, costs) — live result honestly negative (−24.5%).
- Event study, factor research/xsec IC, Piotroski F + Greenblatt ROC/EY,
  Magic Formula universe screen (`magic_formula.py`, sign bug fixed),
  forensics (Sloan accruals etc.), valuation models, options (US/yfinance),
  regime detection, stress tests, portfolio weighting comparison,
  position sizing (6 rules ported from screener, `sizing.py`).

### ML stack (`apex/ml/`) — the model-zoo backbone
- `features.py` — 54 causal features, 5 blocks (price/vol/volume/tech/
  fund), truncation-verified no-lookahead; registry version "2".
- `tasks.py` — all six directive §4 targets (A_rank, B_return horizons,
  C_outperform, D_downside×2, E_trend, F_event) as separate label builders.
- `datasets.py` — panel builder joining features+labels+benchmark
  (SPY/^NSEI), NaN-label drop, median imputation.
- `zoo.py` — central registry, 38 models / 6 families, lifecycle
  persisted to `model_registry` (`zoo.promote`).
- `evaluate.py` — classifier/regressor harness, time-split, registry.
- `walkforward.py` — walk-forward/rolling/purged-CV eval with embargo +
  label-span protection, pooled OOS + fold stability.
- `ensemble.py` — uniform/weighted/rank voting; `evaluate_ensemble`,
  `predict_latest` (embargoed holdout).
- `alphasearch.py` — bounded automated discovery: task×horizon×feature-
  block×model screen → walk-forward confirm → binomial + multiple-
  testing correction. Research leads only.
- `statistical.py` — per-series ARIMA/SARIMA/GARCH/EGARCH/Kalman/HMM
  runners (univariate baselines; HMM dep-gated).
- `quantile.py` — per-quantile pinball-loss GBM return bands.
- `importance.py` — permutation feature importance on held-out tail.
- `meta.py` — OOF member predictions → logistic stack (meta on OOF rows
  only) + **DMA** (recency-decayed OOF loss), **BMA** (BIC-weighted
  subsets), **regime-aware** weighting, **`ablation_stats`** (leave-one-
  member-out OOF refits → per-family incremental AUC/logloss).
  `decide --meta-method` selects; `decide --ablation` reports deltas.
- `rankeval.py` — cross-sectional ranking metrics: per-date rank IC +
  IC IR, NDCG@k, precision@k, top-decile spread; `eval_ensemble_
  predictions` on the persisted ledger; `apex rank-eval` CLI.
- `zoo.evaluate_ranker` + `lgbm_rank` — LightGBM LambdaRank LTR routed
  by `kind="ranking"`; per-date groups recovered from dataset keys,
  relevance = int(4·y) grades, metric = mean per-date rank IC.
- `external.py` — opt-in external feature families (`decide --external`,
  `build_dataset(external=True)`): FRED/COT macro panels + per-symbol
  GDELT/Google-News attention, asof-joined PIT.
- `econometrics.py` — Hurst (R/S), ADF, KPSS, OU half-life, Ljung-Box;
  all return honest error dicts, never raise. `diagnose_series()` battery.
- `research/explain.py` — §8 explanation engine: deterministic template
  for EVERY row + optional Ollama narrative (top-N via `decide
  --explain N`; `--no-llm` forces template). LLM sees only verified
  decision fields; schema forbids invented numbers.
- `research/drift.py` — §9 drift detection over `direction_evals`
  history: accuracy/calibration/coverage/IC drift vs trailing baseline.
  `apex drift -m US --horizon 20d`.
- `connectors/secfacts.py` — SEC companyfacts → PIT `sec_xbrl_*`
  snapshots (real `filed` dates, restatement-aware); live-verified
  AAPL 185 periods. `fundamentals_for_symbol()` bridges latest FY
  snapshots → `FUND_FEATURES` ratios (PIT via `as_of`) for
  `build_dataset(fund_by_symbol=...)`.
- `docs/MODEL_INVENTORY.md` — honest §3 coverage audit: runnable vs
  stubbed, priority gaps.

### Product layer (`apex/research/`)
- `recommender.py` — `recommend_market()`: ranked picks per market with
  ensemble score, per-member probabilities, price/ATR, fundamentals,
  catalysts, thesis (real fields only), ATR invalidation stop,
  validation badge. CLI `apex recommend`.
- `search.py` — IDF keyword retrieval over methodology/documents/news.
- `company_report.py`, `gates.py`, `experiments.py`, `resources.py`.

### CLI surface (all tested/live-verified where noted)
`report screens valuation risk forensics magic pit-panel search size
stats-run quantile zoo-status zoo-train zoo-compare zoo-registry
wf-eval ensemble-eval recommend decide decide-resolve drift alpha-search
zoo-importance source-status alt-fetch backtest
validate portfolio stress pairs options-via-API predict eval regime
factor-xsec factors anomaly? event-study universe worker workers run
status api init-db ml-models eval-models llm-bench`

## 3. What is PENDING (with blocker type)

| Item | Blocker | Notes |
|---|---|---|
| Deep learning family | **PARTIAL** — torch 2.15.0+cpu + catboost installed; `apex/ml/deep.py` MLP/ResMLP/LSTM runnable through the same harness; TCN/transformer/patchtst/nbeats/deepar still stubs (need seq-native archs) | LSTM needs `--sequence` flattened data |
| Time-series foundation models | **PARTIAL** — chronos-forecasting + timesfm installed; `apex/ml/foundation.py` adapters + `foundation-eval` CLI verified live on Chronos; TimesFM adapter written, unverified | Univariate only; forecast ≠ ranking signal; weights auto-download from HF |
| Graph models (GCN/GraphSAGE), RL (PPO/A2C) | torch now present; still need torch_geometric/stable_baselines3 + **relationship data** / env specs | Graph needs supplier/customer/ownership data; RL is allocation research only, never live trading |
| CatBoost, hmmlearn | catboost **installed + runnable**; hmmlearn still no cp314 wheel — `gmm` regime runner added as honest alternative | — |
| ~~Fiscal-period PIT fundamentals~~ | **DONE (US)** — `connectors/secfacts.py` companyfacts → `sec_xbrl_fy/q*` snapshots with real `filed_at`; `apex sec-facts SYM`; `fundamentals_for_symbol()` feeds `fund_by_symbol`. India still needs MCA/BSE XBRL (data.gov.in needs OGD key) |
| Survivorship-free universe, delisted securities, SME (India) | **data source absent** | yfinance doesn't serve delisted history reliably |
| Financial NLP embeddings / knowledge graph | embedding model decision + relation data | Lexical `search` is the shipped interim |
| Event-impact features (Task F) | event-study infra exists; per-event-type label builders thin | Needs more event history to be meaningful |
| ~~Stacking/meta-learner~~ | **DONE** — `apex/ml/meta.py` (OOF stacking, logistic meta, disagreement stats, DMA/BMA/regime combiners, `ablation_stats`) + `apex/research/decisions.py` unified engine: §A fields (p_pos/p_neg/p_neutral, p_outperform/p_underperform, expected return/excess, quantile distribution, expected vol, ES-q05, confidence) + §G uncertainty decomposition (aleatoric/epistemic/data) persisted in `direction_predictions.evidence`; `direction_evals` accountability now sliced `by_regime`; `decide`/`decide-resolve`/`decide --ablation` CLI | Meta trains on OOF only; UP/DOWN/NEUTRAL/ABSTAIN per horizon |
| Learned ensemble weights / per-market model selection | **PARTIAL** — meta-model exists for `decide`; `recommend` still fixed DEFAULT_MODELS | Auto-select per market per task still open |
| ~~DMA/BMA/regime-aware meta variants~~ | **DONE** — `dma_weights`, `bma_weights`/`bma_predict`, `regime_meta_weights`/`regime_predict` in `ml/meta.py`; `DirectionConfig.meta_method` dispatches in `decide_market`; `ablation_stats` (§C incremental value) via `decide --ablation` | Rank aggregation/correlation-aware selection still open; `lgbm_rank` LTR objective now runnable |
| Explanation depth (§D 20-field) | **DONE pass 2** — `research/explain.py`: template for all rows + Ollama narrative top-N (`decide --explain`), evidence = verified fields only | LLM narrative quality unverified live (needs Ollama running) |
| Ranking views §E | **PARTIAL** — 7 boards in decide payload (upside/downside/outperform/risk-adj/agreement/uncertainty/downside-risk); sector/mcap splits need fundamentals join | Universe = dataset limit, not full exchange |
| External data programme | **DONE pass 2** — SEC XBRL/GDELT/WB/IMF/ECB/CFTC/OpenAlex/Crossref adapters live-verified; `--external` feature families wired into `build_dataset`; `docs/data_sources/SOURCE_STATUS.md` | Key-gated sources (FRED/EODHD/TwelveData) stubbed honestly — set env keys to activate |
| Next.js frontend | large project, out of scope so far | Current UI = single HTML dashboard |
| Sizing→portfolio simulation | budgets compare correctly; no fill simulator | APEX backtester evaluates signals, not positions |
| India F&O data | data source absent | Options module is US/yfinance only |
| Political-business collectors | data source absent | — |
| **Directive sections 6+** | **user's directive text truncated mid-§5** | Ask user for the rest before planning UI/deployment/deliverables |

## 4. What is UNNECESSARY / deliberately not built

- **Fake implementations**: every zoo stub returns an honest
  `{"error"/"note"}` — do NOT fill stubs with pretend factories to make
  `zoo-status` look greener. Runnable count is a honesty metric.
- **RL live trading**: directive forbids it; RL entries are allocation
  research stubs only.
- **Forecasted price → BUY**: explicitly rejected by directive; quantile
  bands and ARIMA paths are ranges/regime info, surfaced as such.
- **One arbitrary score mixing tasks**: §4 forbids mixing targets; tasks
  stay separate end-to-end.
- **Silent index-only universes**: screens require explicit universe
  args; full-universe runs are documented as slow, not silently scoped.
- **Rebuilding `screener/`**: vendored copy is a bridge target; the real
  fixes belong upstream or in `apex/analysis/*` ports (sizing already
  ported).
- **More tests for their own sake**: 244 is the regression floor; add
  tests only for new behavior.

## 5. Priority next steps (recommended order)

1. **Get the rest of the directive** — it truncated mid-§5; sections on
   UI/deployment/deliverables may reprioritize everything below.
2. **Deepen data, not models** — backfill more price history (the ~1y
   store caps every OOS metric); let `fundamental_analysis` worker run
   on schedule so PIT snapshots accrue multi-date panels.
3. **Per-series statistical runners → panel features** — ARIMA/GARCH/
   Kalman/HMM outputs (vol forecast, regime, level-gap) can become
   *features* in the panel; that's the honest way statistical models
   feed the zoo.
4. **Auto-selection**: use `zoo-compare`/`wf-eval` results to pick the
   best model *per market per task*, persist choice in `model_registry`,
   have `recommend` consume it instead of fixed DEFAULT_MODELS.
5. ~~Stacking ensemble~~ — **done**: `ml/meta.py` OOF stack +
   `research/decisions.py` unified engine; regime-aware weighting,
   DMA/BMA, and §C ablation also landed. Next: wire `recommend` to
   consume meta probabilities instead of fixed votes, and DLQ/
   WebSocket ingestion for real-time decision refresh (not built —
   batch `apex decide` runs are the current path).
6. **If torch gets installed**: start with MLP + simple LSTM on the
   existing panel (features already causal); every arch must pass
   `wf-eval` before joining ensembles.
7. **Event-impact (Task F)**: wire `event_study` CARs as labels once
   enough events accrue.

## 6. Honesty invariants (do not break)

- No-lookahead: features truncate-verified; labels embargoed near "now";
  walk-forward uses purge+embargo.
- Every recommendation carries `invalidation` + `validation` badge +
  disclaimer; thesis text uses only real fields.
- Costs are market-specific; never reintroduce a flat bps default.
- Registry lifecycle is the only promotion path — no auto-promote.
- Multiple-testing correction applied in `alpha-search`; p-values are
  screening aids, not proof.
- PIT caveat stands: snapshots are PIT w.r.t. *retrieval*, not fiscal
  period — say so wherever PIT panels are consumed.

## 7. Quick verification cheatsheet

```powershell
cd C:\Users\SI1107\fin\global-market-scanners
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m pytest tests/apex -q      # expect 278
.\.venv\Scripts\python.exe -m apex zoo-status           # ~27 runnable
.\.venv\Scripts\python.exe -m apex recommend -m US --top 3 --limit 30
.\.venv\Scripts\python.exe -m apex wf-eval hgb_clf -m US --task C_outperform --splits 3
.\.venv\Scripts\python.exe -m apex stats-run AAPL --model kalman
.\.venv\Scripts\python.exe -m apex status                # worker health
```
