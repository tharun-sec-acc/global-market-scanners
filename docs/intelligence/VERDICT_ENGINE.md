# Collective Verdict Engine

`apex/research/verdict.py` is the platform's central research
classification layer — the answer to "what do ALL our independent
evidence families collectively say about this security?"

## Output

Seven research classifications (never trading instructions):

`STRONG_BUY_CANDIDATE` · `BUY_CANDIDATE` · `HOLD_WATCH` · `AVOID` ·
`HIGH_RISK` · `INSUFFICIENT_EVIDENCE` · `NO_RECOMMENDATION`

Horizon-labelled: `swing` (20d), `medium` (60d), `long` (126d) — a
great business and a great trade are different questions, and the
quantitative domain reads the matching `DirectionPrediction` horizon.

## Evidence domains (the independence unit)

| Domain | Sources |
|---|---|
| `fundamental` | `FundamentalSnapshot` → quality/growth/governance pillar scores + red flags |
| `valuation` | valuation pillar (P/E, P/B heuristics) |
| `technical` | `technical.latest_signal` → trend/momentum pillar scores |
| `quantitative` | latest `DirectionPrediction` (ensemble direction, p_up, member spread, abstain reasons) |
| `events` | 30d classified `Event`s + usable `EventTypeStats` measured effects |
| `ownership` | `OwnershipSnapshot` QoQ deltas, `PledgeSnapshot`, 90d insider buy/sell events |
| `risk` | 60d realized vol, 120d max drawdown, leverage/beta from fundamentals |

**Correlated models collapse into `quantitative`** — the ML ensemble's
internal agreement is not independent evidence. News flows through
classified events, so events+catalysts is one domain.

## Rules (ordered, documented — `verdict_v1`)

1. **Evidence gate** — fewer than 2 domains with data →
   `INSUFFICIENT_EVIDENCE`.
2. **Vetoes** — promoter pledge ≥50% of holdings → `HIGH_RISK`;
   severe governance red flags (fraud/auditor/regulatory/pledge/
   default) → `HIGH_RISK`; compounding fundamental+market risk →
   `HIGH_RISK`.
3. **Consensus** — direction votes weighted by per-domain confidence;
   thresholds on weighted score + positive-domain count.
4. **Conflict cap** — `quantitative_vs_fundamental` or
   `quantitative_vs_valuation` contradictions cap at `HOLD_WATCH`.
   All conflicts are recorded in the payload, never averaged away.
5. **Abstention** — all-neutral evidence → `NO_RECOMMENDATION`.

No fitted weights, no arbitrary 30/30/40 blends — thresholds are
documented constants in `verdict.py`.

## Persistence & consumers

- `InvestmentVerdict` — append-only, unique on
  `(as_of_date, market, symbol, horizon_label)`. Frozen history:
  later evidence cannot rewrite past verdicts.
- CLI: `apex verdict SYMBOL -m IN [--horizon swing|medium|long]
  [--latest]`; `apex verdict --summary -m IN`
- API: `GET /api/intelligence/verdict/{symbol}?assess=true`,
  `POST /api/intelligence/verdict/assess`,
  `GET /api/intelligence/verdicts`
- Orchestrator: `verdict.assess` capability (company/anomaly/user
  plans, optional) — investigations end with a verdict.

## Honesty contract

- `confidence` reflects evidence coverage × agreement, capped at 0.65
  when conflicts exist.
- `missing_info` lists absent domains — a verdict on 3 domains is not
  the same as one on 7.
- `INSUFFICIENT_EVIDENCE` and `NO_RECOMMENDATION` are valid outputs,
  not failures.
- IN fundamentals are currently unsourced (US XBRL only) — IN verdicts
  lean on technical/quantitative/ownership/events until the IN
  fundamentals connector lands.
