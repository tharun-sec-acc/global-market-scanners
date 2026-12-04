# Methodology Audit — Research & Decision Corrections

Response to the architecture-correction directive. Each item maps to
status, evidence, and what remains. "Fixed" means implemented and
covered by tests; "partial" means infrastructure exists but the full
requirement is not yet met.

## 1. Chronological OOF — FIXED

**Was**: `member_oof_predictions(splitter="purged_cv")` — k-fold over
the whole history; a fold predicting 2019 could train on 2024. Correct
for label-overlap leakage, wrong for chronological simulation. The
earlier `walk_forward[:n_splits]` truncation had the opposite bug
(only earliest folds).

**Now**: `splitter="chrono_wf"` (default in `decide_market`) — anchored
expanding walk-forward tiling the entire post-warmup timeline into
`n_splits` test blocks. Every row after warmup gets exactly one OOF
prediction; each fold's train ends before its test block, with the
train tail purged in **date space** by `label_span + embargo` trading
days (~1.45 calendar days/bar). Row-index purging was rejected — on a
(date × symbol) panel it purges the wrong rows.

**Evidence**: `tests/apex/test_chrono_oof.py` — fold tiling covers
`[min_train, n)` exactly once; train max < test min; OOF reaches the
latest dates (regression vs the old early-folds-only bug);
train-before-test date invariant asserted.

`purged_cv`/`walk_forward`/`rolling` remain selectable for comparison
runs — they are evaluation tools, not the production path.

## 2. Research vs tradable universe — PARTIAL

**Was**: `decide_market(limit=40)` — top-40 by dollar volume was both
the research and tradable universe.

**Now**: `limit` default raised 40 → **100** (`decide_market`,
`run_morning`). The liquidity gate in `briefing.qualify_row`
(`min_dollar_vol`) remains the tradable filter — discovery scans
wider, only executable names compete for the pick.

**Remaining**: 100 is still a processing limit, not "all eligible
securities". True two-stage design needs batched panel builds +
cached features (IN has ~3k stored symbols; loading/ranking already
scans all of them — the cost is feature/label construction per
symbol). Sector-stratified batching is the next increment. Documented
in `docs/intelligence/SOURCE_CATALOG.md` gaps and here as open.

## 3. Ensemble diversity — FIXED (measurement), PARTIAL (composition)

**Added**: `meta.member_diversity()` — pairwise Pearson correlation of
member OOF probas, per-member OOF AUC/logloss, mean pairwise corr.
Surfaced in `decide_market` output under `meta.diversity`. The
directive's hypothesis is now *measurable*: if mean pairwise corr ≈ 1,
the "six models" are one view.

`ablation_stats` (leave-one-member-out refits) already existed and is
still wired via `decide_market(ablation=True)`.

**Remaining**: members are still 5/6 tree-family learners. True
diversity needs different *evidence* (statistical/fundamental/NLP/
graph families) — that is the independent-research-modules work,
tracked as open. Until then `diversity.mean_pairwise_corr` is the
honest evidence of how independent the ensemble actually is.

## 4. Prediction targets — ALREADY PRECISE

`tasks.TASKS` defines each target exactly: `C_outperform` =
P(fwd_ret > benchmark fwd_ret) over the horizon; `B_return` = forward
simple return; `D_downside` = P(neg) + expected shortfall (never
merged); `A_rank` = cross-sectional excess-return percentile; `E` =
momentum persistence; `F` = event abnormal return. Labels start the
session *after* the signal bar (`shift(-h)`). No undefined
"P(outperform)".

**Caveat kept honest**: outperform = beat `^NSEI`/`SPY` by *any*
amount — no cost or magnitude margin inside the label. Net-of-cost
qualification happens downstream in `qualify_row` gates
(`min_expected_net`), which is the right place for it.

## 5. Calibration — FIXED (honest measurement)

**Was**: `fit_meta` reported AUC/brier/logloss computed on the same
OOF rows the meta was fit on — in-sample for the combiner.

**Now**: `fit_meta(honest_eval=True)` (used by `decide_market`) fits
the evaluation meta on the earlier ~75% of OOF rows **chronologically**
and reports metrics on the last ~25% tail (`metrics_note:
"holdout_tail"`, `eval_window` dates included). The deployed meta is
still refit on all OOF; `train_metrics_on_oof` is kept alongside for
comparison — the gap between them *is* the overfitting evidence.

**Remaining**: calibration *by regime/sector/liquidity bucket* and
reliability diagrams are not yet computed — `member_diversity` +
holdout metrics are the foundation; bucketed calibration is open.
The `0.62` gate threshold remains a config value, now auditable
against `meta.oof_metrics` — formal threshold derivation from
calibration curves is open.

## 6-9. Independent research modules — OPEN (architecture exists)

Fundamental/technical/statistical/ML/NLP/graph/regime/risk engines
are partially present as *features and workers* (fundamentals
snapshots, technical features, news→event pipeline, regime history,
downside task) but are not independent research modules producing
evidence packages. Growth-inflection research, governance/financial-
quality checks from filings, and the alpha-discovery layer that finds
candidates *without* the final score are the largest remaining gap.
The intelligence platform (`docs/intelligence/`) is the substrate;
wiring it as evidence into qualification is next-phase work.

## 10. Independent risk qualification — MOSTLY PRESENT

`qualify_row` gates already fail-closed: missing risk fields fail,
liquidity floor, vol/tail caps, regime blocks, data-freshness.
Intelligence events do **not** override gates — by design.

## 11. Policy evaluation — EXISTS

`research/policy_eval.py` replays persisted decide snapshots through
gate configurations vs baselines (abstention behavior measurable).
Needs a scheduled run + results doc to be "reproducible evidence" —
open.

## 12. Pre-market vs post-open — FIXED (labeling)

`build_briefing` now emits `session: "premarket" | "post_open" |
"unknown"` from market-local time vs the open (09:15 IST / 09:30 ET).
All inputs are prior-close daily bars, so a premarket label honestly
means "yesterday's close + overnight intelligence" — never post-open
prices. Workers run 09:20/09:35 (post-open); an earlier premarket run
is now distinguishable in persisted snapshots.

## 13. Provenance — PRESENT

Immutable `direction_predictions`/`recommendation_snapshots`,
`model_version` on events, `source`/`retrieved_at` on ownership
snapshots, `published_at` vs `event_date` on events, OOF fold
provenance in `member_oof_predictions` output.

## 14. End-to-end verification — PARTIAL

Unit tests cover folds, purge invariant, dedupe, API smoke. A full
`decide → briefing` run was verified live (US/IN, NO_RECOMMENDATION
with funnel). What is NOT yet done: a reproducible script that runs
the whole pipeline and emits the evidence pack (metrics, diversity,
holdout calibration, policy eval) — that is the next deliverable.

## Live evidence (US, 20d, limit=12, chrono_wf, 2026-12-04)

First honest-metric run after the correction:

- `oof_metrics` (holdout tail 2026-03-13 → 2026-12-03, n=2204):
  **AUC 0.522, brier 0.2507, log_loss 0.6947** — the ensemble's
  out-of-sample edge is currently marginal, not the strong result
  in-sample metrics implied.
- `diversity.mean_pairwise_corr` = **0.547** — members share real but
  not total signal; not six independent opinions.
- `metrics_note: "holdout_tail"` confirms evaluation was genuinely
  out-of-sample for the combiner.

This is the system working as intended: the gates will (correctly)
produce NO_RECOMMENDATION while calibrated edge is this thin. Adding
models now would be noise — the priority is better *evidence*
(fundamentals PIT, events, regime conditioning), not more learners.

## The three questions — honest status

1. *Can it reconstruct what it knew each day?* — **Mostly yes**:
   chrono_wf OOF is now PIT-valid; features/labels were already
   causal. Remaining: fundamentals PIT availability audit.
2. *Does it beat baselines after costs on unseen periods?* —
   **Not yet proven.** Holdout-tail meta metrics + `policy_eval`
   exist; a published baseline-vs-policy comparison does not.
3. *Do NO_RECOMMENDATION days help?* — **Measurable, not yet
   measured.** `policy_eval` supports it; needs a run + writeup.
