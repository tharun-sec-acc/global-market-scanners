# Feature Registry

Every feature family: definition, source, availability, status.
Canonical list lives in `apex/ml/features.py::ALL_FEATURES` (54 price/
volume/technical features) + `fund_by_symbol` fundamentals +
`external.py` macro/COT/news externals (opt-in).

## Status legend

- **live**: computed daily in `build_panel`, causal (≤ signal bar)
- **partial**: computed but sparse/market-limited
- **planned**: designed, not implemented

## Price/volume/technical (live)

Returns/momentum windows, volatility, drawdown, RSI-style
oscillators, volume ratios, turnover proxies, gap features, rolling
correlations — all from stored OHLCV. Causality verified by
`tests/apex/test_features_v2.py`.

## Fundamentals (partial)

- US: SEC XBRL → `FundamentalSnapshot` (real filing dates, PIT-safe).
- IN: **none** — price+event evidence only until Phase-1 item 6.
  Features that consume fundamentals are NaN→median-imputed for IN;
  this is a known quality gap, not hidden.

## External/macro (opt-in, partial)

`external.py`: GDELT-derived + macro/COT series attached per
(date,symbol); enabled via `decide_market(external=True)`. Coverage
depth varies; treat as experimental until event-study validated.

## Event/intelligence features (planned → Phase 2)

Ownership-change flags, deal-flow aggregates, event-type counts,
news sentiment/novelty, pledge status — schema exists
(`Event`/`OwnershipSnapshot`), feature extraction not yet wired.
Gated on event-study proof before touching `decide()`.

## Graph features (planned)

Relationship-derived exposures (customer/supplier/competitor
propagation) — needs `Relationship` population first.

## Registry mechanism

New feature families must declare: version, definition, source
dependencies, availability timestamp, missing-data policy, unit +
leakage tests, historical coverage — per blueprint §13. Enforced via
`FeatureDefinition` table + `apex/ml/features.py` conventions.
