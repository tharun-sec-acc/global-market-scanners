# Event Outcome Statistics

`apex/intelligence/event_stats.py` answers one question honestly:
**when a given kind of disclosure lands, what did the stock actually
do afterward?**

## Method

- Universe: stored `Event`s of tracked `EventType`s (29 company-level
  catalysts — insider/promoter trades, pledges, deals, order wins,
  tenders, earnings, M&A, etc.). Market-wide noise types (policy,
  sector, geopolitical, commodity, OTHER) are excluded.
- For each (event, linked security): take the security's trading
  calendar, find the first trading day ≥ `published_at`, then measure
  **abnormal returns for the next `horizon_days` trading days**
  (strictly post-event; the event day's own close-to-close return is
  excluded because intraday publication timing is unknown).
- AR per day = security return − benchmark return (`^NSEI` for IN,
  `SPY` for US), same dates — the market-adjusted model, matching
  `analysis/event_study.py`.
- Per event: `CAR_post` = sum of daily ARs. Per type: mean/median CAR,
  cross-event std, t-stat (descriptive — cross-sectional dependence
  NOT corrected), hit rate, and a high-materiality (≥0.5) subset.

## Honesty gates

A stat row is persisted regardless, but `usable=false` unless:

- `n_evaluated >= min_n` (default 15), **and**
- ≥ `min_window_coverage` (50%) of seen events had a full post window.

Events too recent to have `horizon` post days, or lacking price
coverage, are counted as skipped — never silently dropped. Thin
samples are visible in the API/CLI with `usable=false`.

## Consumers

| Surface | Use |
|---|---|
| `decide()` | `event_context` on every decision row — recent events by type + measured type-level effects. **Evidence context only**; never moves UP/DOWN/NEUTRAL until ablation proves incremental value |
| Orchestrator | `events.measured` capability (company/anomaly/user plans) — reports usable types + per-symbol measured effects, with explicit "do not cite usable=false" limitation |
| API | `GET /api/intelligence/event-stats`, `/event-stats/{symbol}`, `POST .../recompute` |
| CLI | `apex event-stats [-m IN] [--recompute]` |
| Worker | `event_stats` — weekly (Mon 19:00 IST), both markets |

## Known limits

- Benchmark must exist in the price store; first run fetches
  `^NSEI`/`SPY` via yfinance and persists it.
- Events cluster in time (e.g. bulk-deal windows) → effective sample
  size < n_events; t-stats are descriptive, not hypothesis tests.
- Type-level averages are cross-sectional — they describe "what
  insider sells did on average", not "what THIS sell will do".
- US coverage is thin until US event emission grows; IN is the live
  market today.
