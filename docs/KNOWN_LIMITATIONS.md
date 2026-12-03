# APEX — Known Limitations

Honest list of what does not work yet, works partially, or is a known risk.
Ordered roughly by impact.

## Coverage gaps

1. **NSE SME universe missing.** The SME listing CSV endpoint returns 404.
   SME securities are specified in the requirements but currently uncovered.
   Fix: find the current NSE SME/Emerge listing endpoint or use BSE SME
   scrip list; add to `connectors/india.py::sme_universe`.

2. **US universe is over-broad.** EDGAR `company_tickers.json` returns ~10.3k
   filers including delisted, bankrupt, and non-exchange entities. They are
   ingested (useful for historical/PIT testing) but pollute the "active"
   universe until a yfinance-exchange enrichment pass filters them.
   `market_data_us` currently wastes cycles on delisted tickers.

3. **BSE-only symbols lack price mapping.** BSE scrip codes are stored but
   `yfinance` symbol is `None`; BSE-only listings get no OHLCV until a
   BSE→Yahoo mapping is built.

4. **Intraday data absent.** All prices are daily. VWAP, intraday volume
   profile, and live monitoring are out of scope for v1 hardware anyway.

5. **Derivatives data thin.** F&O OI/IV/PCR is "where reliable data exists"
   — currently yfinance options chains only; labelled delayed/incomplete.

## Data quality risks

6. **yfinance rate limits.** ~400 symbols/run × hourly will hit Yahoo
   throttling on a residential connection. The worker checkpoints progress
   and resumes, but expect degraded runs. Mitigation: reduce universe slice,
   increase interval, or add a second provider later.

7. **Feed failures are normal.** Reuters DNS, MarketWatch 400, Moneycontrol
   503 observed on first run. Feeds are config-driven; prune dead ones in
   `config.py` periodically.

8. **Duplicate news.** Same story across ET/Livemint/BS is deduplicated by
   URL hash only; near-duplicate detection is the entity/event layer's job
   and is still basic.

9. **Corporate actions not yet normalised.** Splits/dividends from yfinance
   `auto_adjust=True` are handled implicitly, but explicit corp-action
   tracking (for PIT correctness) is not implemented.

## AI layer

10. **Ollama benchmarked on the dev box.** `ornith-1.5:9b` measured
    ~2.2 tokens/sec on CPU (122s for 256 tokens, ~6GB RAM) — fine for the
    deep-analysis pass (materiality ≥ 0.7, capped at 5/run) but far too slow
    for routine classification. `qwen2.5:1.5b-instruct` is configured as the
    small model for routine work. Re-benchmark on the actual i5-1155G7
    laptop; if ornith is similarly slow there, keep the large-model floor at
    0.7 or raise it.

11. **LLM output is advisory.** Schemas validate shape, not truth. The spec's
    rules (no invented numbers, no trade decisions) are enforced by prompt +
    deterministic downstream checks, not guaranteed.

## Predictions / validation

12. **Prediction ledger is young.** Walk-forward/purged validation machinery
    exists (`apex.predictions.ledger`, `backtest_evaluation` worker) but has
    no resolved outcomes yet — needs weeks of accumulated predictions.

13. **No production model yet.** Baseline interpretable models first, per
    spec. XGBoost/LightGBM are installed-capable but not yet justified by
    data volume.

## Ops

14. **Windows dev, Linux target.** Everything runs on Windows now; systemd
    units in `apex/deploy/` are written but untested on the actual laptop.
    `msvcrt` lock fallback in screener is Windows-only; Linux uses `fcntl`.

15. **Single point of failure.** Laptop-hosted SQLite + parquet. No backup
    strategy implemented yet — `data/` should be backed up or synced.

16. **Dashboard covers key views, not all 26 spec pages.** `apex.api.main`
   exposes overview, universe coverage, workers+system metrics, scores,
   events, regime, predictions, prediction metrics, documents/filings,
   security detail, alerts. Missing dedicated pages: technical charts
   (TradingView Lightweight Charts), watchlists UI, research assistant,
   derivatives panel. The JSON API has the data; pages are Phase-8 polish.

## Phase-map status (latest spec revision)

- **Phase 3 ISIN dedup**: NSE `EQUITY_L.csv` ISIN now captured; same-ISIN
  cross-exchange listings share one issuer (tested). BSE scrip list has no
  ISIN field — BSE↔NSE dedup still relies on name matching until a BSE ISIN
  source is wired.
- **Phase 10 hypothesis registry**: `hypotheses` table + API live. Results
  require method+metrics (400 without). No automated evaluation worker yet —
  hypotheses are evaluated manually/via screener CLI for now.
- **Phase 8 common signal interface**: `signals` table +
  `apex/integrations/screener_bridge.py` + `GET/POST /api/signals`
  (`/api/v1/signals` alias). Screener screens now emit normalized `Signal`
  rows (security_id, direction, value, observed_at vs available_at, evidence,
  risk_flags) instead of CLI-only output. Verified against a real
  `screener screen -m us -c ema --csv` run (NASDAQ:/NYSE: prefixed tickers,
  BRK.B→BRK-B mapping, same-day dedupe). Caveats: screener emits ranks not
  calibrated confidence (`confidence=None`); a full-universe screen takes
  ~10+ min so ingest is on-demand/small-limit; India screens need the
  `--universe` path for exactness.
- **Strategy registry** (`apex/strategies/registry.py` + `GET /api/strategies`,
  `/api/v1/strategies`): 23 entries — 16 screener criteria + 7 APEX-native
  analyzers — each with family, markets, required data, params, limitations,
  benchmark, validation status. All currently `unvalidated` (honest: no
  out-of-sample evidence yet).
- **APEX-native signals**: `signal_synthesis` worker (hourly, registered as
  worker #22) converts strong SignalScore pillars (>=70) into `Signal` rows
  (`apex:technical_setup`, `apex:momentum`, `apex:event_quality`,
  `apex:opportunity_score`, ...). Verified live: 13 signals emitted from 300
  real scores (ABNB/ADP/AAPL/ABBV). Confidence = pillar/100 — a ranking,
  not a calibrated probability (stated in each row). Same-day dedupe.
- **Phase 13 logrotate**: `apex/deploy/apex-logrotate.conf` added.
- **India prices**: verified — RELIANCE.NS ingested (271 bars, fresh).
  `market_data_in` worker covers the rest incrementally (400/run).

## Newer modules (this revision)

- **Growth inflection** (`apex/analysis/growth.py`): uses yfinance *current*
  quarterly statements — explicitly `pit=False`. True point-in-time
  fundamentals still come from the screener/GMS PIT engines. Verified live:
  returns real acceleration metrics (e.g. 20MICRONS +25pp revenue accel).
- **Unusual activity** (`apex/analysis/anomaly.py`): RVOL/price-shock/
  52w-high/volume-z/OBV-divergence flags over the parquet store. Verified:
  44 flagged US symbols on first scan. On-demand endpoint — full-universe
  scan takes ~1-2 min; should become a scheduled worker writing results.
- **Watchlists**: table + CRUD API live. No UI page yet.
- **People/government contracts/policy exposures/research reports/
  document chunks**: schema added (spec §11, §18, §21). No collectors yet —
  political-business intelligence (TN/TVK seed) is schema-ready but has no
  data source wired; do not treat empty tables as coverage.
- **`/api/v1` aliases**: spec §22 routes mapped to existing logic. Missing
  spec routes: `/backtests` (use screener CLI), `/technical` chart endpoint
  (needs Lightweight Charts frontend), broker routes (intentionally absent).
- **Tests**: `tests/apex/test_units.py` — 18 tests covering indicators,
  classifier, entities, anomaly, growth, fundamentals, DB roundtrip.
  `pytest tests/apex -q` → all pass. Provider/integration tests still absent.

## Quant rigor additions (latest revision)

- **Factors** (`apex/analysis/factors.py`): Piotroski F-score (9 tests,
  missing→None never fabricated) + Greenblatt ROC/EY. Verified live on
  AAPL (8/9 evaluable). CLI `python -m apex factors AAPL`; API
  `/api/securities/{id}/factors`. yfinance annual statements only — not
  point-in-time; India coverage thinner.
- **PIT backtest engine** (`apex/analysis/backtest.py`): trailing-data
  signal rules, next-bar-open entry, horizon exit, round-trip costs,
  date-matched benchmark, full metric suite. CLI `python -m apex backtest`.
  Verified live: sma200 on 30 US symbols → 3 trades (small sample, honest).
  Limitation: ~1y stored bars → 12-1 momentum unevaluable (n=0, reported
  not fabricated); no regime/sector splits yet; delisted names absent
  (survivorship caveat).
- **Model eval** (`apex/ai/evaluate.py` + `apex/eval/news_classification.jsonl`):
  frozen 24-item hand-labeled dataset from real DB headlines. Measured:
  qwen2.5:1.5b → 100% schema / 75% etype / 100% rel / 12 tok/s;
  ornith-1.5:9b → 100% schema / 66.7% / 66.7% / 2.1 tok/s. ornith is NOT
  better on routine classification — routing keeps it for deep_extract.
  Sample sizes are small (8 and 3) — directional evidence only.
- **Model router** (`apex/ai/router.py`): task→model via env-configured
  routes; registry carries measured bench notes.
- **Tests**: 31 pass + 1 conditional skip. New coverage: Piotroski/Greenblatt
  math + missing-data handling, PIT no-lookahead + cost deduction, metric
  edge cases, adversarial (missing symbol→None, tiny-frame anomaly, schema
  rejection).

## Security

17. **No auth on the API.** `apex.api.main` binds 127.0.0.1 by default;
    do not expose it beyond localhost without adding auth.

18. **EDGAR UA is a placeholder** (`admin@example.com`). Set
    `APEX_SEC_USER_AGENT` in `.env` to a real contact before heavy use —
    SEC may throttle poorly-identified clients.

## Quantitative layer (this cycle)

20. **sklearn/scipy declared but not installed.** `apex.ml.evaluate` is
    dependency-free; tree/GBM models cannot run until deps are installed.

21. **Factor research PIT gap.** `build_factor_series` consumes whatever
    metrics the caller passes — there is no PIT fundamentals panel yet,
    so multi-date factor ICs are only as honest as snapshot vintage.

22. **Event-study dependence.** CARs across events of the same type are
    cross-correlated; significance testing would need clustering/PCR —
    currently only mean/std/SE reported.

23. **Min-variance is approximate.** Long-only GMV via clip+renormalise,
    not the true constrained QP (no scipy). Shrinkage helps but
    estimation error dominates at ~1y windows.

24. **yfinance D/E inconsistency.** `debtToEquity` arrives as ratio or
    percent depending on ticker; screens normalise >10 → /100 heuristic.

25. **Deflated Sharpe is approximate.** Assumes ~iid returns; fat tails
    and autocorrelation degrade it. DSR is a necessary screen, not a
    proof of edge.

26. **Pairs diagnostics are not a backtest.** Hedge ratio, z-score and
    half-life are in-sample diagnostics; there is no two-leg execution
    engine, borrow model, or cointegration-persistence test.

27. **Monte Carlo bootstrap resamples history.** Regime breaks and tail
    events outside the sample are invisible by construction.

28. **New portfolio schemes are unvalidated.** Risk parity / vol
    targeting / max-div use sample covariance — estimation error is the
    binding constraint; compare vs equal_weight before trusting.
