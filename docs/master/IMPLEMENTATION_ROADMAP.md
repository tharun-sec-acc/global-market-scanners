# Implementation Roadmap

Ordered by dependency and risk. Each phase ends with verification on
real data, not just tests.

## Phase 0 — Foundation contracts (this sprint)

1. **Plugin/capability contract** — `apex/core/contracts.py`:
   `PluginManifest` (id, type, version, coverage, access, license,
   refresh, health_check, schemas) + `CapabilityRegistry`. Backfill
   manifests for existing connectors/models/workers. *Extensibility is
   the blueprint's #1 architectural requirement — do this before more
   connectors.*
2. **Market adapter** — `apex/core/markets.py`: per-market
   calendar/tz/currency/open-time/session rules; refactor briefing
   `session` label + worker schedules onto it.
3. **Evidence pack CLI** — `apex evidence -m US|IN`: one command →
   JSON+MD with decide meta (chrono OOF metrics, holdout window,
   diversity, ablation), briefing funnel, policy_eval summary, source
   health, intelligence counts. *This is the "reproducible evidence"
   the methodology directive demanded.*

## Phase 1 — Intelligence completion (P0 items)

4. **SAST/insider/pledge connector** — nsepython insider-trade series
   + shareholding XBRL pledge fields → `insider_*`, `share_pledge`,
   `pledge_reduction` events; populate `promoter_pledged_pct`.
5. **Person/investor registry** — resolve deal `Client Name`s and
   promoter names → `Person`; recurring investors → entities.
6. **IN fundamentals** — pick one honest source (screener bridge
   fundamentals or Trendlyne/ACE-equity scrape with license review);
   until then briefing must state "price+event evidence only".
7. **Indian press feeds** — Moneycontrol/ET/Livemint RSS where
   permitted; GDELT enrichment for breadth.

## Phase 2 — Research & discovery

8. **Event studies at scale** — `Event.event_date` → forward returns
   by type/sector/horizon/regime, PIT-correct; publish per-type drift
   table. *Gate for any intelligence→score wiring.*
9. **Strategy families** — implement top families on existing factors:
   momentum, earnings-quality, event-driven, ownership/insider,
   sector-rotation; register in `strategies/registry` with hypothesis/
   universe/costs/benchmark/eval metadata.
10. **Alpha loop** — scheduled hypothesis generation → validation →
    promotion gate (no auto-production).
11. **Bucketed calibration** — reliability by regime/sector/liquidity.

## Phase 3 — Decision product hardening

12. **Intelligence signals → evidence (not score)** — wire verified
    event/ownership signals into `qualify_row` evidence + thesis
    section, gated on Phase-2 event-study proof.
13. **Policy eval scheduled runs** — weekly `policy_eval` vs baselines;
    abstention quality metrics (missed vs avoided).
14. **Pre-market briefing** — earlier schedule emitting
    `session=premarket`; post-open delta section.

## Phase 4 — Global & advanced (deferred until P0–P3 trustworthy)

15. Market adapters for UK/EU/JP/SG/etc. via yfinance+local filings.
16. Graph queries over `Relationship` (Postgres sufficient).
17. Alternative data evaluation (cost/license/incremental value first).
18. Research agents — only after evidence pipeline proven.

## Standing rules

- No capability reported without a live-data verification artifact.
- Every phase: implement → test → real-data check → doc limitations →
  update this roadmap.
- CPU-only: lazy model loads, parquet, incremental workers.
