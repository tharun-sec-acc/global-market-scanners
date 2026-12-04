# Intelligence Evaluation

## What is measured today

| Check | Where |
|---|---|
| Event counts by type/group | `/api/intelligence/summary`, `/api/intelligence/events` |
| Verified vs unverified split | `n_verified` in summary |
| Source failures | `/api/intelligence/source-health` (worker heartbeats + `WorkerFailure`) |
| Dedup correctness | unit tests: re-poll produces 0 new events |
| Date correctness | `pattern_date`/`event_date`/`published_at` asserted in tests |

## Tests (tests/apex/test_ownership_intel.py)

- quarter-end parsing, snapshot upsert + dedupe
- ownership-change event emission + materiality floor + dedupe
- deal ingest + dedupe
- briefing summary grouping
- API endpoint smoke (5 endpoints)

## Planned (not yet built)

- **Event studies**: join `Event.event_date` to forward returns from
  price store; measure drift by event_type × horizon × sector. Must
  use point-in-time availability (`published_at`), not `event_date`
  alone.
- **Signal ablation**: add intelligence signals as features to
  `decide()`; measure incremental OOF AUC vs price-only baseline.
  Until this passes, intelligence stays advisory — it does not feed
  `qualify_row` gates.
- **Alert precision**: track alert→user-action; dedupe windows and
  materiality thresholds tuned on false-positive rate.

## Rules

- Never claim a connector works because docs exist — verified by live
  calls (`ProviderResult.ok`) and surfaced in source-health.
- A positive headline is not assumed to cause a positive return;
  event studies must confirm per type before any scoring weight.
