# Architecture Gap Analysis

Prioritized against blueprint Parts B–H. "P0" = blocks correctness or
the daily product; "P1" = intelligence depth; "P2" = research
breadth; "P3" = scale/advanced.

## P0 — correctness & foundation

| Gap | Evidence | Fix |
|---|---|---|
| No plugin/capability contract | Connectors return `ProviderResult` but declare no schema/license/rate-limit/health metadata; models register in `zoo` ad hoc | `apex/core/contracts.py` + capability registry (blueprint §24) |
| No market-adapter abstraction | Schedules hardcode `at=`+`tz=` per worker; calendars/currency/exchange ids scattered | `apex/core/markets.py` — per-market calendar/tz/currency/session rules |
| IN fundamentals absent | `FundamentalSnapshot` populated for US XBRL only | Screener-bridge or manual fundamentals feed; until then IN decisions are price+event only — say so in briefing |
| Survivorship-free universe | Universe = currently-listed parquet stems; delisted names absent | Document limitation; index-membership history needed (NSE index CSV archives) |
| Calibration by bucket | holdout-tail metrics exist; no per-regime/sector/liquidity calibration | `meta` eval extension + reliability bins |
| Evidence pack not reproducible | metrics exist in decide output but no single command emits the full pack | `apex evidence` CLI → JSON/MD report (metrics, diversity, calibration, policy_eval, source health) |

## P1 — intelligence depth

| Gap | Fix |
|---|---|
| SAST/insider/pledge disclosures | nsepython insider-trade + shareholding-XBRL pledge fields → `insider_*`/`share_pledge` events, `promoter_pledged_pct` population |
| Person/investor entity registry | resolve bulk-deal `Client Name` + shareholding promoter names → `Person`; investor entities for recurring clients |
| Indian financial press feeds | Moneycontrol/ET/Livemint/BS permitted RSS or GDELT enrichment |
| Company IR/newsroom crawler | per-domain robots/terms review then HTML monitors → `Document` |
| Order-book/contract value extraction | structured ₹-value parsing from classified filings |
| Relationship population | supplier/customer edges only with reliable evidence; temporal valid_from/to |

## P2 — research breadth

| Gap | Fix |
|---|---|
| Strategy families | implement momentum/growth/value/quality/event-driven/ownership/sector-rotation/mean-reversion on existing factors + `strategies/registry` |
| Alpha discovery loop | `alphasearch.py` + `Hypothesis`/`AlphaExperiment` exist; needs scheduled generation→validation→promotion-gate pipeline |
| Event studies at scale | `analysis/event_study.py` exists; join Event.event_date → forward returns by type/sector/horizon, PIT-correct |
| Signal→gate wiring | intelligence signals as *evidence* in qualification (never overriding risk gates); requires event-study proof of incremental value first |
| Bucketed calibration | per regime/sector/liquidity reliability curves |

## P3 — scale & advanced (explicitly deferred)

- Graph DB (Postgres `Relationship` suffices now)
- DuckDB/Polars lakehouse (parquet+SQLite adequate at current size)
- Alternative data (paid/licensed)
- Foundation models (Chronos/TimesFM/Moirai) — `foundation.py` exists, unproven value
- Research agents — after evidence pipeline is trusted
- Global exchanges beyond IN/US — market-adapter abstraction first
- Intraday feeds

## What is NOT a gap (already correct)

- Immutable prediction/recommendation snapshots
- Causal features + forward-only labels
- chrono_wf OOF + date-space purge + embargo
- Honest holdout-tail meta metrics + member diversity audit
- 10 fail-closed qualification gates + NO_RECOMMENDATION
- Reporting-delay preservation (pattern_date vs retrieved_at)
- Dedup/corroboration on events and deals
