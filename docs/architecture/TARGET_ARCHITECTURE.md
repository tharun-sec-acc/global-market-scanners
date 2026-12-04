# TARGET ARCHITECTURE — APEX quant intelligence platform

Maps directive §3's logical pipeline onto the **existing** modules —
extend, don't rebuild. "NEW" = doesn't exist yet; everything else is
already built and verified (see EXISTING_SYSTEM_AUDIT.md).

```
MARKET DATA ────────────── connectors/ (ProviderAdapter protocol)
   │                        + price store (parquet) + fundamentals
   │                          snapshots + news/events/documents
   ▼
GLOBAL EQUITY UNIVERSE ─── models.py: Issuer/Security/SecurityAlias/
   │                        Listing (+ filters: liquidity, mcap, history)
   ▼                        GAP: no delisted/historical membership (§4)
DATA VALIDATION ────────── analysis/data_quality.py, prices.py loaders
   │
   ▼
POINT-IN-TIME DB ───────── FundamentalSnapshot(filed_at/retrieved_at),
   │                        PredictionOutcome; GAP: fiscal-period PIT,
   │                        corporate_actions, universe_snapshots tables
   ▼
FEATURE ENGINEERING ────── ml/features.py (33 causal feats)
   │                        NEW: feature registry table + §7 expansion
   ├── FUNDAMENTAL ──────── analysis/fundamentals.py, pit_panel.py,
   │                        growth.py, forensics.py
   └── TECHNICAL ────────── analysis/technical.py + ml feature blocks
   ▼
ALPHA DISCOVERY ────────── ml/alphasearch.py (bounded search)
   │                        NEW: alpha_candidates/experiments tables +
   │                        lifecycle FSM (DISCOVERED→…→RETIRED)
   ▼
MODEL ZOO ──────────────── ml/zoo.py (38 registered / 19 runnable)
   │                        NEW: common fit/predict/evaluate/save/load
   │                        interface wrapper + experiment metadata
   ▼
MODEL EVALUATION ───────── ml/evaluate.py + ml/walkforward.py
   │                        NEW: MLflow-equivalent run records
   │                        (hyperparams/seed/data-version/split)
   ▼
REGIME-AWARE ENSEMBLES ─── ml/ensemble.py (uniform/weighted/rank)
   │                        NEW: stacking meta-learner, regime-conditional
   │                        weights (regime.py exists for detection)
   ▼
CROSS-SECTIONAL RANKING ── research/recommender.py + ml/tasks.py
   │                        NEW: stock_rankings + recommendation_
   │                        snapshots tables, §19 category taxonomy,
   │                        calibrated probabilities, NO-REC path
   ▼
RISK & PORTFOLIO ───────── analysis/sizing.py, portfolio.py, risk.py,
   │                        stress.py, costs.py; NEW: constraint-aware
   │                        optimizer wiring (PyPortfolioOpt optional)
   ▼
VALIDATED RECOMMENDATIONS ─ research/recommender.py output schema
   │
   ▼
AI RESEARCH & EXPLANATIONS ─ ai/ollama.py + research/company_report.py
   │                        + search.py; agents = evidence-linked
   │                        explainers over structured outputs (§25)
   ▼
CONTINUOUS MONITORING ──── workers/evaluate.py (ledger metrics),
                            workers/signals.py (lifecycle reaper),
                            NEW: drift/decay monitors + scheduled
                            retrain gate via model_registry lifecycle
```

## Canonical contracts to build (Milestone 1)

The directive demands "one canonical prediction schema, one canonical
feature registry, one canonical signal schema, one common evaluation
framework." Today these exist only implicitly in code. Milestone 1
persists them:

1. **`feature_definitions` table** — name, block, formula ref, source,
   lookback, missing-policy, version, unit-test ref. `features.py`
   registers itself at import (self-describing registry).
2. **`model_runs` table** (or extend `model_registry`) — experiment
   record: model, version, hyperparams, feature set, target, train/
   val/test windows, universe, benchmark, data version, seed, metrics,
   artifact path. §10 compliance.
3. **`alpha_candidates` + `alpha_experiments`** — §12 lifecycle FSM.
4. **`stock_rankings` + `recommendation_snapshots`** — persisted daily
   rankings; makes "what did we recommend 30/60/90d ago" answerable.
5. **`ensemble_predictions`** — per-member + combined scores per
   (date, symbol, task, horizon) so stacking weights can be learned
   from OOS member predictions only.

## Evaluation framework (exists, formalize)

`ml/evaluate.py` (split metrics + registry) + `ml/walkforward.py`
(purged/embargoed OOF) + `analysis/validation.py` (deflated Sharpe,
multiple-testing) + `analysis/backtest.py` (portfolio-level metrics +
market costs). Add: rank-IC/NDCG/precision@K for §8.7 ranking eval,
calibration error (§10), and a `leaderboard` view over `model_runs`.

## Regime layer

`analysis/regime.py` (HMM-free regime detection exists) +
`RegimeHistory` table + `ml/statistical.py::run_hmm` (needs hmmlearn).
Ensemble weighting becomes regime-conditional in Phase 5.

## Compute profile (§22)

Everything currently runs CPU-eager. Add `apex/config.py` profiles:
LOCAL (default: skip deep/foundation, cap universe), STANDARD, CLOUD,
RESEARCH (explicit opt-in for expensive fits). Zoo `runnable` set
becomes profile-dependent — honest degradation, never blocking.

## Phasing (aligned to directive §29, adjusted to audit)

- **M1 (now)**: canonical contracts — feature registry, model_runs,
  alpha tables, ranking/recommendation snapshots, ensemble_predictions.
  Pure schema + wiring, fully tested. Makes every later phase measurable.
- **M2**: price-history backfill + data-quality reports; PIT fiscal
  period via EDGAR companyfacts (US first).
- **M3**: feature factory §7 expansion (vol estimators, OBV/Amihud,
  RSI/MACD/ADX, valuation percentiles, xsec ranks) — all registered.
- **M4**: ranking eval metrics (IC/NDCG/P@K) + calibration + leaderboard.
- **M5**: stacking ensemble + regime-aware weights (learned on OOS only).
- **M6**: alpha lifecycle FSM + genetic/symbolic search extension.
- **M7**: torch decision → MLP/LSTM baselines through same wf-eval gate.
- **M8**: growth-inflection engine + governance/political module
  (evidence-graded, §16 rules).
- **M9**: portfolio optimizer constraints + unified backtest of
  recommendation portfolios.
- **M10**: monitoring — drift, decay, retrain gates, rec-history eval.
- **M11+**: research agents (evidence-linked only), dashboard §27,
  production hardening.

## Explicit non-goals (unchanged)

No live trading. No paid APIs. No fabricated metrics. No LLM-generated
"conviction" — explanations cite structured evidence only. Foundation/
deep models optional and profile-gated.
