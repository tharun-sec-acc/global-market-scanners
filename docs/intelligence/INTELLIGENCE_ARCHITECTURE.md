# Intelligence Architecture

The intelligence layer is an independent subsystem feeding — never
overriding — the quant decision engine. Three consumer surfaces:

1. **What changed?** — `apex/intelligence/briefing_intel.py`
   `intelligence_summary()` groups verified recent events (incl.
   insider/pledge groups).
2. **What should we do?** — `apex/research/briefing.py` gates → one pick
   or `NO_RECOMMENDATION`.
3. **Ask anything** — `apex/orchestrator/` runs budgeted multi-capability
   investigations (`python -m apex investigate "RELIANCE" -k company`,
   `/api/investigations`).

## Pipeline

```
source adapters (connectors/*)
  -> raw evidence (ProviderResult, Document, NewsItem)
  -> intelligence processing (entities.py, classifier.py, events.py,
     ownership.py, insider.py, ir.py, event_stats.py)
  -> canonical store (Event, EventSecurity, Relationship,
     OwnershipSnapshot, PledgeSnapshot, IrSource, NewsItem,
     EventTypeStats, Investigation/InvestigationTask)
  -> consumers: briefing_intel, orchestrator capabilities,
     decide() event_context, /api/intelligence/*, /api/investigations,
     AlertWorker, dashboard, `apex evidence` / `apex ir` /
     `apex event-stats` CLI
```

## Key modules

| Module | Role |
|---|---|
| `connectors/india_filings.py` | nsepython-backed shareholding, bulk/block deals, FII/DII, PIT Reg-7 insider filings (XBRL), pledge monitor, company info |
| `intelligence/ownership.py` | snapshots → `OwnershipSnapshot`; QoQ deltas → `OWNERSHIP_CHANGE`; deals → `BULK_DEAL`/`BLOCK_DEAL` events |
| `intelligence/insider.py` | PIT Reg-7 XBRL transaction legs → `INSIDER_*`/`PROMOTER_*`/`SHARE_PLEDGE` events; pledge snapshots → `PLEDGE_REDUCTION` change events |
| `intelligence/ir.py` | IR/newsroom source registry + RSS/HTML crawler → `NewsItem`s |
| `intelligence/event_stats.py` | per-EventType market-adjusted post-event returns → `EventTypeStats` (usable-flagged, min-n gated) |
| `intelligence/entities.py` | symbol/name → `Security` resolution (`resolve_symbol`, `resolve_name`) |
| `intelligence/briefing_intel.py` | event grouping for the "what changed" section |
| `intelligence/tenders.py` | World Bank procurement awards → `GovernmentContract` + `GOVERNMENT_TENDER` events |
| `intelligence/deal_parties.py` | bulk/block deal client names → `client_class` + security/person links in event evidence |
| `connectors/shareholding_detail.py` | screener.in SHP → FII/DII/govt/public % + shareholder count enrichment |
| `research/verdict.py` | **collective verdict engine** — 7 independent evidence domains → STRONG_BUY_CANDIDATE…NO_RECOMMENDATION with vetoes, conflict detection, abstention; persisted to `InvestmentVerdict` |
| `research/ablation.py` | P2e — does attached `event_context` correlate with better resolved outcomes (evidence-only gate) |
| `orchestrator/capabilities.py` | executable `Capability` registry (entity/events/ownership/insider/news/prices/fundamentals/regime/events.measured/verdict.assess) |
| `orchestrator/orchestrator.py` | rule-based planner, `InvestigationBudget`, adaptive follow-ups, persisted task DAG |
| `workers/ownership.py` | daily: deals + FII/DII + rotating shareholding + insider XBRL + pledges |
| `workers/ir.py` | IR/newsroom crawl on schedule |
| `workers/event_stats.py` | weekly per-type event-outcome stats |
| `api/main.py` | `/api/intelligence/*`, `/api/investigations*`, `/api/capabilities` |

## Honesty contract

- Quarterly shareholding ≠ live holdings (`as_of_note` on every payload).
- Deal events stay `direction="neutral"` — disclosed aggressor side is
  evidence, not conviction.
- `VerificationStatus` distinguishes official disclosures from
  single-source reports; briefing counts verified events separately.
- Every event carries `evidence` with the raw source payload.
- `EventTypeStats.usable=false` means insufficient sample — consumers
  (decide(), orchestrator, API) must treat as "no measured effect",
  never as evidence for or against.
- `decide()` attaches event context as *evidence only* — type-level
  averages are cross-sectional, not symbol predictions; directional use
  awaits ablation evidence.
- `corporates-pit` (legacy JSON endpoint) is frozen by NSE; the live
  path is `corporates-pit-gg` filing list → per-filing XBRL facts.
- Verdicts (`research/verdict.py`) are research classifications, not
  trading instructions. Domains are the independence unit — all ML
  members collapse into one `quantitative` domain so correlated models
  cannot manufacture consensus. Vetoes (pledge ≥50% of promoter,
  severe governance flags, compounding risk) fire before consensus;
  cross-domain conflicts cap at HOLD_WATCH; fewer than 2 evidence
  domains yields INSUFFICIENT_EVIDENCE.

## Reporting-delay preservation

| Data | Cadence | Stored as |
|---|---|---|
| Shareholding pattern | quarterly | `OwnershipSnapshot.pattern_date` |
| Promoter pledge level | quarterly pattern date | `PledgeSnapshot.as_of` |
| Insider/pledge transactions | as filed (PIT Reg-7 XBRL) | `Event.published_at` |
| Bulk/block deals | same-day | `Event.event_date` |
| FII/DII flows | daily, market-level | worker checkpoint (not per-symbol) |
| IR/newsroom items | as published | `NewsItem.published_at` |
| Post-event returns | computed weekly | `EventTypeStats.computed_at` |
