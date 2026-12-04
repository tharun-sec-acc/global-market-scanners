# Investor Monitoring

## What is tracked today

| Data | Source | Cadence | Storage |
|---|---|---|---|
| Bulk deals (all NSE scrips) | `nsepython.get_bulkdeals` | daily | `Event` (`bulk_deal`) |
| Block deals | `nsepython.get_blockdeals` | daily | `Event` (`block_deal`) |
| FII/DII daily net flows | `nsepython.nse_fiidii` | daily | worker checkpoint |
| Quarterly FII/DII/PID/public % | `nsepython.share_holding` | quarterly data, rotating poll | `OwnershipSnapshot` |

## Semantics — do not overclaim

- Shareholding-pattern rows are **reported holdings at pattern_date**,
  stored with that date; `latest_ownership()` returns
  `as_of_note: "quarterly reported holding, not live"`.
- Bulk/block deals are **disclosed transactions**, not a complete
  trading record. `Client Name` is preserved verbatim in evidence —
  not yet resolved to an investor entity.
- FII/DII flows are **market-level aggregates** — they cannot attribute
  flow to a symbol.
- A bulk BUY is recorded `direction="neutral"`: institutional
  accumulation is evidence, not a buy signal.

## Investor entity registry — status

`Person` model exists; no FII/DII/MF entity registry yet. Planned
(P1): resolve recurring `Client Name`s across deals → investor
entities → per-investor holding-change series.

## Correct-date guarantees

- `Event.event_date` = exchange trade date; `published_at` = same for
  deals (disclosure is same-day on NSE).
- `OwnershipSnapshot.pattern_date` = quarter end from the filing;
  `retrieved_at` = fetch time — both preserved for PIT correctness.
