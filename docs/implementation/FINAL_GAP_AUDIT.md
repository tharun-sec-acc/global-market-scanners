# FINAL GAP AUDIT — global-market-scanners / APEX

Audit of the repository against the master directive (daily stock
discovery & decision engine). Method: full-tree inspection, test suite
(324 passed / 2 skipped), live CLI verification, DB inspection.

## 1. Fake / placeholder / mock-only code

- **Model zoo stubs are honest**: every non-runnable zoo entry returns
  `{"error"/"note"}` rather than a pretend factory. Runnable count
  (~28) is a truth metric — do not game it.
- **Key-gated sources** (FRED, EODHD, TwelveData): adapters exist but
  return stub errors until `*_API_KEY` env vars are set. Not fake —
  correctly gated.
- **`evidence.quantitative=True` legacy rows**: `direction_predictions`
  written before §A persistence store a bool flag, not the field dict.
  `briefing.load_latest_decisions` normalizes these to `{}` and the
  gates then fail closed (missing confidence/vol/downside →
  NO_RECOMMENDATION). Correct behaviour; resolves itself on next
  `decide` run.
- **Test pollution found**: `TESTSYM1` fixture rows exist in the real
  `data/apex.db` `direction_predictions` table (leaked from a test run
  before sqlite isolation). Gates now exclude it (missing §A fields),
  but the rows should be deleted manually — flagged, not auto-deleted.

## 2. Broken / partially broken

- **IN price backfill stalled** at ~2,729 parquet files; background job
  ended. Universe coverage ~2.7k of ~5.5k+ eligible symbols.
- **`decide` on small universes** (<~40 symbols): single-class OOF →
  meta-fit honestly refuses. Expected, not a bug.
- **Market-cap ranking board**: US-only (needs `sec_xbrl_fy` shares);
  no India shares-outstanding source.
- **`portfolio-build` sector cap**: selection-time proxy; post-weight
  breaches reported, not re-solved.
- **hmmlearn**: no cp311/cp314 wheel → HMM runner dep-gated; `gmm`
  regime runner is the shipped alternative.

## 3. Missing (directive → repo mapping)

| Directive area | Gap |
|---|---|
| §3 historical universe | No delisted/suspended/merged securities, no symbol-change history, no historical index membership. Today's constituents only → **survivorship bias in all backtests** |
| §4 intraday/F&O India | No licensed source; options module is US/yfinance only |
| §4 governance data | No promoter pledge/insider/RPT/auditor-qualification feeds |
| §4 India financials | No PIT XBRL (MCA/BSE) — data.gov.in needs OGD key |
| §5 growth-inflection labels | Ranking board only; no dedicated acceleration label builders |
| §6 DL seq-native archs | MLP/LSTM runnable; TCN/transformer/PatchTST/N-BEATS stubs |
| §6 foundation models | Chronos verified; TimesFM/Moirai unverified |
| §6 graph / NLP claims | No relationship graph; no claim-provenance store for AI research |
| §9 dashboard publish | Briefing persists to DB; no dashboard page or notification push yet |
| §11 policy-level eval | `direction_evals` + `drift` exist; no dedicated "recommendation-day vs no-rec-day" policy backtest |
| §12 notification/alerting | None |

## 4. Duplicated / competing sources of truth

- `apex/research/recommender.py` (ranked picks, fixed DEFAULT_MODELS)
  vs `apex/research/decisions.py` + `briefing.py` (unified engine +
  gates). **Decision**: briefing/decisions is the product path;
  recommender remains a research view. Recommend wiring `recommend` to
  consume meta probabilities or deprecating it — open item.
- `screener/` vendored copy vs `apex/analysis/*` ports (sizing ported;
  upstream fixes belong in screener repo).

## 5. Migration / test gaps

- Alembic present; `create_all` bootstrap also exists — new tables
  (`portfolio_simulations`, `direction_predictions`) rely on bootstrap;
  verify alembic covers them before prod deploy.
- E2E test for the scheduled worker path absent (worker `run()` is a
  thin wrapper; briefing logic itself is unit-tested).
- No test exercising `briefing` → `snapshot_recommendation` persistence
  round-trip.
