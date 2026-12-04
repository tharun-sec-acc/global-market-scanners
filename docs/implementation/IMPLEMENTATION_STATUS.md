# IMPLEMENTATION STATUS — global-market-scanners / APEX

**Last verified**: 373 tests passing, 2 skipped (Python 3.14 venv,
Windows/PowerShell). **Git**: see `git log`; ~20 commits ahead of
`origin/main` at time of writing.
**Companion docs**: `FINAL_GAP_AUDIT.md`, `REMAINING_WORK.md`,
`../architecture/FINAL_TARGET_ARCHITECTURE.md`, `../HANDOFF.md`.

Status legend: ✅ working & tested · 🟡 partial · ❌ missing ·
⛔ blocked on external data/keys.

## P0 — Correctness

| Item | Status | Evidence / notes |
|---|---|---|
| Repository audit | ✅ | `docs/REPOSITORY_AUDIT.md`, `docs/HANDOFF.md` |
| Security master (dual-market) | ✅ | IN 7,779 / US 10,348 securities, `Security` + `yf_symbol` refs |
| Data provenance | ✅ | source/retrieved_at/period_end/filed_at on snapshots |
| Point-in-time financials | 🟡 | US: SEC companyfacts → `sec_xbrl_*` PIT snapshots ✅; IN: no XBRL source ⛔ |
| Corporate actions | 🟡 | price-store adjustments exist; dedicated CA table thin |
| Historical universe | ❌ | today's constituents only; no delisted/symbol-history (data absent) |
| Data validation | 🟡 | `analysis/data_quality.py` checks; not yet a gate in decide() |
| Backtesting correctness | ✅ | purge+embargo walk-forward, market-specific costs, PIT joins |

## P1 — Research quality

| Item | Status | Notes |
|---|---|---|
| Feature factory | ✅ | `ml/features.py` — 54 causal features, 5 blocks, no-lookahead verified |
| Fundamental quality | 🟡 | Piotroski/Greenblatt/forensics + `fund_by_symbol` bridge (US XBRL) |
| Growth inflection | 🟡 | ranking board exists; dedicated inflection labels thin |
| Governance | 🟡 | IN: PIT Reg-7 insider trades (XBRL) + promoter pledge monitor → events + `PledgeSnapshot` ✅; US insider/Form-4 and RPT data absent |
| Sector & macro regime | ✅ | regime detection + `by_regime` accountability slices |
| Statistical models | ✅ | ARIMA/SARIMA/GARCH/EGARCH/Kalman/HMM/GMM/OU battery (`ml/statistical.py`, `econometrics.py`) |
| Classical ML | ✅ | zoo registry (~46 models, ~28 runnable) |
| Gradient boosting | ✅ | LightGBM/XGBoost/CatBoost incl. `lgbm_rank` LTR |
| Deep learning | 🟡 | MLP/ResMLP/LSTM runnable (torch cpu); TCN/transformers stubbed |
| Foundation models | 🟡 | Chronos verified via `foundation-eval`; TimesFM adapter unverified |
| Model calibration | ✅ | quantile bands, OOF calibration in meta stack |

## P2 — Decision engine

| Item | Status | Notes |
|---|---|---|
| Out-of-fold predictions | ✅ | `ml/meta.py` OOF member matrix |
| Stacking / meta-learners | ✅ | logistic OOF + DMA/BMA/regime combiners |
| Regime-aware weighting | ✅ | `regime_meta_weights`/`regime_predict` |
| Risk model | ✅ | quantile bands → vol, ES-q05, predictive distribution |
| Uncertainty decomposition | ✅ | §G aleatoric/epistemic/data breakdown |
| Abstention | ✅ | UP/DOWN/NEUTRAL/**ABSTAIN** per row + `NO_RECOMMENDATION` at briefing level |
| Recommendation gates | ✅ | `research/briefing.py` — 10 configurable gates, per-gate funnel, near-miss reporting; missing risk/calibration fields fail honestly |
| §A–§G decision fields | ✅ | all persisted via `direction_predictions` |
| Ablation (§C) | ✅ | leave-one-member-out via `decide --ablation` |
| Ranking boards (§E) | ✅ | 14 boards incl. momentum/growth/undervalued/market-cap/sector/exchange |

## P3 — Daily product

| Item | Status | Notes |
|---|---|---|
| Scheduler | ✅ | `apex/scheduler.py` tick loop, market_open/close calendar gates |
| Morning briefing | ✅ | `research/briefing.py` + `apex briefing` CLI + `MorningBriefingWorker`/`USMorningBriefingWorker` (09:20 IST / 09:35 ET, market-aware) — pick or persisted NO_RECOMMENDATION with gate funnel + near-misses |
| Immutable snapshots | ✅ | `direction_predictions` + `snapshot_recommendation` insert-if-absent |
| Research reports | 🟡 | `research/recommender.py` ranked picks + thesis; §10 20-field report partially covered by `explain.py` template |
| Historical tracker | 🟡 | `direction_evals` + `apex drift`; dedicated rec-outcome tracker thin |
| Dashboard | 🟡 | single-page HTML API dashboard; no dedicated briefing page |
| Notifications | ❌ | none |

## P4 — Advanced intelligence

| Item | Status | Notes |
|---|---|---|
| NLP / research agent | 🟡 | `ai/` Ollama router + `research/search.py` lexical; no document-claim provenance store |
| Graph intelligence | ❌ | no relationship data |
| Alpha discovery | ✅ | `ml/alphasearch.py` bounded screen + multiple-testing correction |
| LTR | ✅ | `lgbm_rank` LambdaRank, per-date groups |
| Intelligence orchestrator | ✅ | `orchestrator/` — executable capabilities, budgeted persisted investigations, adaptive follow-ups; `apex investigate` + `/api/investigations` |
| Event-outcome stats | 🟡 | `intelligence/event_stats.py` + weekly worker — per-type post-event CARs persisted w/ usable flag; attached to `decide()` as evidence context only (directional use awaits ablation) |

## Data coverage (honest)

- **US prices**: ~10y daily, 379 symbols ✅
- **IN prices**: backfill stalled ~2,729 files; ~5.5k universe symbols uncovered — resume with `apex prices-backfill -m IN --from-universe`
- **IN financials**: no PIT source (MCA/BSE XBRL blocked on data.gov.in OGD key)
- **Key-gated**: FRED/EODHD/TwelveData adapters stubbed until env keys set
- **Live briefing caveat**: legacy `direction_predictions` rows predate §A quantitative persistence → `briefing --from-db` correctly returns NO_RECOMMENDATION until a fresh `decide` run populates `evidence.quantitative`
