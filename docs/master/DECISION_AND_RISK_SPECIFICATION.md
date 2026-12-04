# Decision & Risk Specification

The authoritative description of how a recommendation is produced.

## Prediction layer (`decisions.decide_market`)

- **Universe**: research limit (default 100, dollar-volume ranked).
- **Task**: `C_outperform` — P(fwd_ret > benchmark) over horizon
  (5/10/20/60/90/126/252d); return bands from `quantile.predict_bands`
  give p_pos/p_neg/p_neutral + expected return/vol/shortfall.
- **Members**: 6 CPU models (logistic, HGB, LightGBM, XGBoost, RF,
  CatBoost) — diversity *measured* via `meta.diversity`, not assumed.
- **OOF**: `chrono_wf` — anchored expanding walk-forward, full
  timeline, date-space purge (label_span+embargo trading days).
- **Meta**: logistic on member probas; `honest_eval` metrics on the
  chronological OOF tail (last 25%) — `metrics_note` says which.
- **Output per symbol**: direction UP/DOWN/NEUTRAL/ABSTAIN,
  probabilities, expected returns, predictive distribution, confidence,
  uncertainty split (aleatoric/epistemic/data), member spread,
  supporting/contradicting families, regime, freshness, evidence.

## Qualification layer (`briefing.qualify_row` — 10 gates)

Configurable thresholds (`BriefingConfig`): direction=UP, data fresh,
member agreement, calibrated p ≥ min_p_up (0.62 default — audit against
`meta.oof_metrics`; not yet derived from calibration curves), expected
net return > costs, vol cap, ES-q05 cap, confidence floor, uncertainty
cap, liquidity floor (median $ vol), regime not blocked. Missing risk
fields **fail** — unverifiable ≠ pass.

## Output contract

- `RECOMMENDATION`: exactly one pick — highest risk-adjusted
  qualifier — with full evidence, or `runner_ups`.
- `NO_RECOMMENDATION`: persisted like a real decision, with gate
  funnel, near-misses, dominant failure reasons.
- `what_changed`: independent intelligence digest (never a signal).
- `session`: premarket/post_open label.

## Risk invariants

- Intelligence/events **never override** risk/data-quality gates.
- Quantitative evidence and intelligence evidence stay in separate
  sections until event studies prove incremental value.
- Every persisted row carries model versions, timestamps, source.

## Known weaknesses (honest)

- Holdout AUC ~0.52 on first honest run — edge is thin; gates
  correctly abstain. Threshold 0.62 is config, not yet
  calibration-derived.
- IN has no fundamentals — IN picks rest on price+event evidence.
- yfinance-only prices; no PIT index membership (survivorship).
