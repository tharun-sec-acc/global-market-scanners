# Intelligence Architecture

The intelligence layer is an independent subsystem feeding — never
overriding — the quant decision engine. Two halves of every morning
briefing:

1. **What changed?** — `apex/intelligence/briefing_intel.py`
   `intelligence_summary()` groups verified recent events.
2. **What should we do?** — `apex/research/briefing.py` gates → one pick
   or `NO_RECOMMENDATION`.

## Pipeline

```
source adapters (connectors/*)
  -> raw evidence (ProviderResult, Document, NewsItem)
  -> intelligence processing (entities.py, classifier.py, events.py,
     ownership.py, ollama_worker.py)
  -> canonical store (Event, EventSecurity, Relationship,
     OwnershipSnapshot, NewsItem)
  -> consumers: briefing_intel, /api/intelligence/*, AlertWorker,
     scoring/decisions (future signal wiring)
```

## Key modules

| Module | Role |
|---|---|
| `connectors/india_filings.py` | nsepython-backed shareholding, bulk/block deals, FII/DII, company info |
| `intelligence/ownership.py` | snapshots → `OwnershipSnapshot`; QoQ deltas → `OWNERSHIP_CHANGE`; deals → `BULK_DEAL`/`BLOCK_DEAL` events |
| `intelligence/entities.py` | symbol/name → `Security` resolution (`resolve_symbol`, `resolve_name`) |
| `intelligence/briefing_intel.py` | event grouping for the "what changed" section |
| `workers/ownership.py` | daily worker: deals + FII/DII + rotating shareholding slice |
| `api/main.py` `/api/intelligence/*` | summary, events, ownership, transactions, relationships, source-health |

## Honesty contract

- Quarterly shareholding ≠ live holdings (`as_of_note` on every payload).
- Deal events stay `direction="neutral"` — disclosed aggressor side is
  evidence, not conviction.
- `VerificationStatus` distinguishes official disclosures from
  single-source reports; briefing counts verified events separately.
- Every event carries `evidence` with the raw source payload.

## Reporting-delay preservation

| Data | Cadence | Stored as |
|---|---|---|
| Shareholding pattern | quarterly | `OwnershipSnapshot.pattern_date` |
| Bulk/block deals | same-day | `Event.event_date` |
| FII/DII flows | daily, market-level | worker checkpoint (not per-symbol) |
| Announcements/news | as published | `NewsItem`/`Event.published_at` |
