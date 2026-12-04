# APEX Methodology Notes

How the quantitative pieces are defined — so results can be reproduced and
challenged. Everything here is deterministic unless marked otherwise.

## Piotroski F-score (`apex/analysis/factors.py`)

9 binary tests over 3 years of annual statements (yfinance orientation:
line items = index, fiscal years = columns, most recent first):

| # | Test | Pass condition |
|---|------|----------------|
| 1 | ROA positive | NI_t / |TA_t| > 0 |
| 2 | CFO positive | Operating cash flow > 0 |
| 3 | ROA improving | ROA_t > ROA_t-1 |
| 4 | Accrual quality | CFO > Net income |
| 5 | Leverage down | D/E_t < D/E_t-1 |
| 6 | Current ratio up | CA/CL_t > CA/CL_t-1 |
| 7 | No dilution | shares_t <= 1.02 * shares_t-1 |
| 8 | Gross margin up | GP/Rev_t > GP/Rev_t-1 |
| 9 | Asset turnover up | Rev/TA_t > Rev/TA_t-1 |

- Missing inputs → test = `None`, excluded from `evaluable`; **never**
  counted as pass or fail. `coverage` reports evaluable/9.
- Interpretation bands: >=7 & coverage>=7 → "high"; >=4 → "mid"; else "low".
- Intended use: conditioning variable for *value* screens, not a standalone
  signal (Piotroski 2000 tests it among high B/M firms).
- Verified live: AAPL → 8/9 evaluable (current_ratio unevaluable).

## Greenblatt inputs (`greenblatt()`)

- `roc` = EBIT / invested capital (caller supplies IC; we use
  TA - current liabilities as the yfinance proxy — a known approximation,
  not standard IC = debt + equity).
- `earnings_yield` = EBIT / EV, EV = market_cap + total_debt - cash.
- No magic-formula rank is computed — that requires a cross-sectional
  universe sort which does not exist yet.

## Point-in-time backtest (`apex/analysis/backtest.py`)

`evaluate_rule(df, signal_fn, ...)`:

- Signal sees only `df.iloc[:t+1]` — enforced by slicing, tested by
  `test_backtest_signal_sees_only_past`.
- Entry at **next bar's open** (t+1), exit at close t+1+horizon — no
  same-bar fills.
- Round-trip cost `cost_bps` per side deducted from every trade.
- Benchmark window matched **by date**, not position (handles calendar
  gaps); if the benchmark series is missing it is fetched once via yfinance
  and cached in the price store — never fabricated.
- Overlapping trades allowed by default; `cooldown` suppresses re-entry.

`performance_metrics()` reports: n, win_rate, mean/median return, avg
win/loss, profit factor, compounded return, max drawdown (on the
cumprod equity curve of per-trade returns), per-trade Sharpe and Sortino
(**not annualized** — per-trade frequency is not constant), and
benchmark-relative excess when a benchmark series was supplied.

**Known limitations**: ~1y of stored bars means 12-1 momentum
(278-bar warmup) cannot yet be evaluated — the engine reports n=0 rather
than fabricating. Per-trade Sharpe is not annualized; regime/sector
splits are not yet implemented; delisted securities are absent from the
price store (survivorship caveat applies to all backtests here).

## Model routing & evaluation (`apex/ai/`)

- `router.route(task)` resolves task → model via env vars
  (`APEX_LLM_SMALL`/`APEX_LLM_LARGE`/`APEX_EMBED_MODEL`) — no model is
  hardcoded as permanent.
- `evaluate.py` runs the frozen dataset
  `apex/eval/news_classification.jsonl` (24 hand-labeled real headlines
  from the live DB) and scores schema validity + per-field accuracy +
  latency + tok/s. Results append to `data/model_benchmarks.jsonl`.
- Measured (2026-12-03, this machine):
  - `qwen2.5:1.5b-instruct`: schema 100%, event-type 75%, relevance 100%,
    ~12 tok/s, ~6 s/item → routine classification
  - `ornith-1.5:9b`: schema 100%, event-type 66.7%, relevance 66.7%,
    ~2.1 tok/s, ~45 s/item → **not better on routine tasks**; reserved for
    deep_extract/synthesize where reasoning matters
- Schema-constrained output (`format=` JSON schema) + one repair retry;
  invalid output is never silently accepted.

## What is NOT claimed

- No strategy is "validated" — `apex/strategies/registry.py` marks all 23
  entries `unvalidated` until out-of-sample evidence exists.
- F-score/EY are descriptive features; no backtested edge is claimed.
- LLM outputs are classifications/extractions only — never prices,
  accounting figures, or recommendations.

## Valuation & forensic models (`apex/analysis/valuation.py`)

- **Graham defensive screen**: PE<15, PB<15, current ratio>2, D/E<1, plus
  10y-earnings / 20y-dividend checks reported as `null` when the data
  window is unavailable — never fabricated. Verdict names which subset ran.
- **DCF (FCFF)**: 5y explicit FCF growth decaying to terminal growth;
  WACC = rf + beta·ERP with stated defaults; Gordon-growth terminal value.
  Outputs per-share value plus a 3×3 WACC/terminal-growth sensitivity grid.
  `terminal_share_of_ev` is reported — a high share means the answer is
  mostly assumption.
- **Gordon DDM**: D1/(r−g); caveat attached (stable dividend growers only).
- **Altman Z (manufacturing)**: five components; missing inputs reduce
  `coverage` and the zone reports `insufficient_coverage` rather than a
  fabricated score. Bank/insurer variants are a documented TODO.
- **Beneish M-score**: all eight indices. TATA is single-period
  accruals/assets per Beneish (1999), not YoY. Near-zero denominators
  (|x| < 1e-9) yield `None`. Partial coverage →
  `insufficient_coverage`, never a silent score.
- Every output carries `coverage` (fraction of inputs present) and a
  `caveat` string. Verified live on AAPL.

## Screens & style classification (`apex/analysis/screens.py`)

- **Lynch classification**: fast/steady/slow grower, stalwart, cyclical,
  turnaround, asset-play — heuristic labels with the evidence dict attached.
  `debt_equity` is normalised (>10 treated as percent — yfinance is
  inconsistent); raw value remains visible.
- **GARP screen**: PEG ≤ max_peg + growth + leverage + profitability
  checks, each returning pass/fail/None with reasons.
- **Magic Formula**: cross-sectional ROC + EY rank-sum over a caller-supplied
  universe; missing inputs are skipped and counted.
- **Quality score**: fixed-band 0-100 components (profitability, financial
  strength, consistency); missing inputs yield `None`, never 0.

## Risk models (`apex/analysis/risk.py`)

- `beta_alpha`: per-period OLS vs benchmark; alpha annualized, R²,
  tracking error, information ratio. ≥10 aligned obs required.
- `var_cvar`: historical (distribution-free) + parametric-normal at any
  confidence; CVaR = expected shortfall. Parametric uses `NormalDist` —
  fat tails make it optimistic; both reported.
- `performance`: annualized Sharpe/Sortino/Calmar, CAGR, max drawdown,
  skew/kurtosis; zero-vol → `None`, never inf.

## Portfolio (`apex/analysis/portfolio.py`)

- equal / market-cap / inverse-vol / min-variance (GMV with diagonal
  shrinkage, long-only clip — documented approximation).
- concentration (HHI, effective N, top-1/top-5), one-way turnover,
  `compare_weightings` runs all schemes on the same window.

## Event studies (`apex/analysis/event_study.py`)

- Market-adjusted model: AR = stock ret − bench ret on the security's
  calendar; CAR over [t0−pre, t0+post]. Uses actual `published_at`.
- Events lacking dates/coverage are reported as skipped with reasons.
- Cross-event dependence is NOT handled — mean CAR significance is not
  claimed; std/SE reported for honesty.

## Factor research (`apex/analysis/factor_research.py`)

- `ic_series`: Spearman rank IC per formation date vs forward returns →
  IC mean/std/ICIR/hit-rate (scipy-free rank implementation).
- `factor_decile_spread`, `cross_sectional_ic`, `build_factor_series`
  (value/momentum/quality/low-vol/size, cross-sectionally z-scored),
  `factor_correlation`.
- Factors are only as PIT-correct as the metrics snapshots supplied.

## ML harness (`apex/ml/evaluate.py`)

- Dependency-free: any estimator with fit/predict_proba works; sklearn is
  NOT installed in this env (declared in requirements but absent —
  `available_estimators()` reports truthfully).
- Contiguous 60/20/20 time split — no shuffling.
- Metrics: accuracy, per-class P/R/F1, log-loss, Brier, Mann-Whitney AUC,
  10-bin calibration table. No probabilities → proba metrics null.
- Every run appends to `data/model_registry.jsonl` incl. failures.
- Walk-forward / purged-embargoed CV NOT implemented (single split only).

## Research infrastructure (`apex/research/`)

- `gates.py`: validation-gate vocabulary (REJECTED → RETIRED) — the
  lifecycle every strategy/experiment must pass through.
- `experiments.py`: experiment registry recording EVERY run including
  failures, with a variants-tested count so selection bias stays visible.
- `resources.py`: research knowledge base — entries carry methodology,
  formulas, required data, status, and limitations.

## Second quantitative batch (this cycle)

- `apex/analysis/validation.py`: Bailey–Lopez de Prado deflated Sharpe
  (expected-max Sharpe under null across n_trials), stationary block-
  bootstrap CIs for mean/Sharpe, Bonferroni + Benjamini-Hochberg
  multiple-testing, walk-forward / expanding / rolling / purged-CV
  index splitters (embargo + label-span aware).
- `apex/analysis/forensics.py`: `forensic_report()` over yfinance-style
  statement frames — Sloan accruals, CFO/NI, FCF conversion,
  receivables/inventory vs revenue growth, interest coverage,
  net-debt/EBITDA, goodwill & capex intensity, deleveraging. Missing
  components -> None; coverage fraction reported; flags are
  investigation targets, not verdicts.
- `valuation.py` extensions: `dcf_fcfe`, `residual_income` (RIM with
  ROE fade to terminal), `reverse_dcf` (bisection implied growth),
  `relative_comps` (peer median + IQR), `net_net_screen` (NCAV with
  inventory haircut).
- `apex/analysis/pairs.py`: OLS log-hedge, rolling spread z-score, OU
  half-life from lag-1 autocorrelation, variance-ratio diagnostic.
  Diagnostics only — no two-leg backtest engine exists.
- `apex/analysis/stress.py`: historical worst-window stress,
  stationary-block bootstrap Monte Carlo (terminal wealth, VaR/CVaR,
  max-DD distribution), instantaneous scenario shocks.
- `portfolio.py` additions: risk parity (cyclical coordinate descent),
  vol targeting (leverage-capped), max diversification (iterative DR
  maximisation). All now included in `compare_weightings`.
- `backtest.py` stat-arb signals: zscore_mr, bollinger_mr, rsi_reversion,
  vol_adj_momentum, tsmom, donchian_breakout, dual_momentum — all
  SignalFn factories registered as `unvalidated` in the strategy
  registry (36 total entries).
- `apex/ml/models.py`: NumpyLogistic (L2 GD, standardised features,
  binary-only) + NumpyRidge baselines — the harness now has real
  estimators that beat nothing yet; sklearn/xgboost remain absent.
- CLI: `forensics`, `pairs`, `stress`, `validate` added; API:
  `/api/forensics`, `/api/pairs`, `/api/stress`, `/api/validate`;
  `/api/portfolio/compare` now returns 8 schemes.

## Audit-cycle additions

- `analysis/options.py`: BSM/IV/greeks are theoretical; yfinance IV is
  model-dependent; American early-exercise ignored; India F&O chains
  unsupported via yfinance (screener NSE layer is the path).
- `analysis/data_quality.py`: heuristic 0-100 score; 'good' != PIT-
  correct; staleness threshold is configurable, not exchange-calendar
  aware.
- `analysis/signal_lifecycle.py`: states persist in
  Signal.evidence["lifecycle"]; transitions are deterministic but the
  condition predicates are caller-supplied — no strategy yet wires
  conditions automatically.

## Costs, lifecycle wiring, bridge verification (this cycle)

- `analysis/costs.py`: market-specific transaction-cost schedules.
  India delivery: ₹20/order brokerage + 0.1% STT (sell) + 0.015%
  stamp (buy) + ~0.0035% exchange txn + SEBI + 18% GST + ₹15.93 DP —
  ~10-15 bps/side at ₹1L clips, higher for small orders (flat fees).
  US: SEC fee 0.278bps sell + FINRA TAF — ~0.3-1 bps/side. 2024-25
  approximations; verify before relying.
- `backtest.py`: `evaluate_rule`/`evaluate_universe` accept `market=`
  to resolve realistic per-side cost_bps; explicit cost_bps unchanged.
- `workers/signals.py`: every emitted Signal now carries
  `evidence.lifecycle` advanced by the deterministic FSM; a reaper
  pass marks signals INVALIDATED when their pillar/state conditions
  break (10-day lookback, terminal states untouched).
- Bridge verified live: `run_screen('us','ema',universe='sp500')` →
  real rows in ~8s warm. Full-universe default screen exceeds 280s on
  this hardware — always pass `universe` for interactive runs.
