# FINAL TARGET ARCHITECTURE — global-market-scanners / APEX

Target state for the daily stock discovery & decision engine.
**This describes the destination, not current state** — see
`../implementation/IMPLEMENTATION_STATUS.md` for the honest gap map.
Existing components are preserved and extended through the interfaces
below; nothing here requires rewriting working code.

## 1. Layered view

```
┌─────────────────────────────────────────────────────────┐
│ PRODUCT LAYER                                           │
│  morning briefing (pick | NO_RECOMMENDATION)            │
│  stock research page · opportunity scanner              │
│  model laboratory · recommendation tracker · data health│
├─────────────────────────────────────────────────────────┤
│ DECISION LAYER  (apex/research/decisions.py, briefing.py)│
│  unified engine → §A–§G fields → OOF meta-stack         │
│  → qualification gates → gate funnel + near-misses      │
│  → immutable daily snapshot (DirectionPrediction +      │
│    snapshot_recommendation)                             │
├─────────────────────────────────────────────────────────┤
│ MODEL LAYER      (apex/ml/)                             │
│  zoo registry · tasks · datasets · walkforward ·       │
│  meta (stack/DMA/BMA/regime/ablation) · quantile bands  │
│  · rankeval/LTR · statistical battery · foundation adapts│
├─────────────────────────────────────────────────────────┤
│ FEATURE LAYER    (apex/ml/features.py + analysis/)      │
│  54 causal features · screens · factors · forensics ·   │
│  regime · event study · portfolio build                 │
├─────────────────────────────────────────────────────────┤
│ DATA LAYER       (apex/connectors/, analysis/prices.py) │
│  price store (parquet) · fundamentals PIT snapshots ·   │
│  security master · news/events/documents · source       │
│  registry (licence/auth/status)                         │
├─────────────────────────────────────────────────────────┤
│ PLATFORM         (apex/scheduler.py, workers/, db, api) │
│  market-calendar gates · 23 workers · SQLite/Postgres   │
│  · REST API + dashboard · alembic                       │
└─────────────────────────────────────────────────────────┘
```

## 2. The daily loop (target)

```
market_open (trading calendar, per market)
  → ingestion freshness/completeness check   [data gate]
  → universe refresh (eligibility, liquidity)
  → fundamentals/filings/news incremental pull
  → feature computation (cached, causal)
  → regime detection (market + sector)
  → model inference (lazy-loaded, resource-profiled)
  → OOF meta-stack → calibrated probabilities
  → §A–§G decision fields per candidate
  → rank → qualification gates (10, configurable)
  → ONE pick or NO_RECOMMENDATION + funnel + near-misses
  → immutable snapshot → dashboard + notification
missed/partial runs → honest degradation, never silent publish
```

Current status: every box exists except dashboard/notification
publish and the freshness pre-gate is partial.

## 3. Non-negotiable invariants

1. **NO_RECOMMENDATION is a first-class outcome** — persisted,
   reported with gate funnel and near-miss analysis; never relaxed
   to manufacture a pick.
2. **No lookahead, ever** — truncation-verified features, embargoed
   labels, PIT financials, purge+embargo walk-forward.
3. **Meta learns from OOF only** — in-sample member predictions never
   train the stack.
4. **Missing ≠ pass** — unverifiable gates (confidence, vol, downside)
   fail closed.
5. **Immutability** — snapshots insert-if-absent; retraining never
   overwrites history.
6. **Honest stubs** — unrunnable models/sources report errors, not
   fabricated output.
7. **CPU-first** — lazy model loading, batched workers, parquet/duckdb;
   no model joins an ensemble without walk-forward evidence.
8. **Market-specific costs** — never a flat bps default.

## 4. Data architecture (target)

- **Security master**: permanent IDs + ISIN resolution + symbol
  history + listing/delisting status + historical index membership
  (survivorship-free — currently the biggest P0 gap).
- **Point-in-time everything**: every record carries source,
  publication ts, effective date, available-at ts, version,
  document ref, validation status, licence class.
- **Provenance**: adapters emit normalized records via the source
  registry; key-gated sources stay stubbed until keys exist.
- **Storage**: parquet columnar prices; SQLite now, Postgres-ready
  schema; DuckDB for research scans.

## 5. Interfaces (stable seams)

| Seam | Producer → Consumer |
|---|---|
| `decide_market()` payload | decisions → briefing, portfolio-build, snapshot |
| `DirectionPrediction` rows | decide → briefing `--from-db`, tracker, drift |
| `snapshot_recommendation` | briefing → dashboard/tracker |
| `zoo` registry + `model_registry` | training → inference → accountability |
| `features.build_dataset` | data layer → all model tasks |
| `source registry` | connectors → health/licence dashboard |

New capability plugs in at these seams — no parallel paths.

## 6. Deployment shape

- Single repo, `apex` CLI + `apex run` scheduler daemon.
- Morning briefing workers per market on `market_open` schedules
  aligned to exchange calendars (`market_holidays`).
- Heavy training = manual/CI-triggered `wf-eval`/`zoo-train`;
  daily inference stays lightweight.
- Optional GPU/cloud training later behind the same harness.
