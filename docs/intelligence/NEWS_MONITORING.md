# News Monitoring

## Implemented pipeline

| Stage | Module |
|---|---|
| Collection | `workers/news.py` — RSS feeds, GDELT worker, per-symbol Google News |
| Raw store | `NewsItem`, `Document`, `DocumentChunk` |
| Classification | `intelligence/classifier.py`, `workers/ollama_worker.py` (LLM extraction) |
| Event creation | `create_event_from_classification`, `corroborate_events` |
| Entity linking | `intelligence/entities.py` → `EventSecurity` |

## Per-article fields (NewsItem/Event)

headline, url, publisher, published_at, retrieved_at, content hash,
entities (companies/securities), event_type, sentiment, materiality,
confidence, source_tier, verification status, evidence payload.

## Story dedup

- Content hashing at ingest; `corroborate_events` merges duplicate
  coverage of the same underlying event rather than counting N
  copies as N signals.
- Ownership/deal events dedupe on deterministic headline
  (`kind:symbol:date:client:side`) — re-polls are no-ops.

## What changed (briefing)

`intelligence_summary()` groups last-48h events into
orders_contracts / ownership_insider / governance_management /
results / corporate / macro_policy, caps 3 per group, and lists
events touching screened symbols. `n_verified` counts only
multi_source/officially_confirmed — unverified items are shown but
counted separately.

## Gaps

- Indian financial press RSS coverage is thin; GDELT fills breadth but
  not depth. Moneycontrol/ET/Livemint permitted-feed expansion is a
  P0 follow-up.
- Full-text extraction quality depends on publisher pages; PDFs go
  through `DocumentWorker`.
