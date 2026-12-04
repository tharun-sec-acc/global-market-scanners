# REMAINING WORK — global-market-scanners / APEX

Ordered by the directive's P0→P4 priorities. Status markers match
`IMPLEMENTATION_STATUS.md`.

## P0 — Correctness (blocking "production" claims)

1. **Survivorship-free universe** ⛔ — needs a delisted-securities +
   symbol-history data source. Until then every backtest is biased;
   state this wherever results are quoted. Candidate: enrich security
   master manually for top-liquidity names, or licence a vendor feed.
2. **India PIT financials** ⛔ — MCA/BSE XBRL blocked on data.gov.in OGD
   key; BSE corporate-filings scrape is the fallback (ToS check first).
3. **Corporate-action table** 🟡 — formal CA events (splits/dividends/
   bonuses) with ex-dates; price store adjusts but events aren't
   queryable for event studies.
4. **Data-quality gate in decide()** 🟡 — `data_quality.py` exists but
   its checks aren't wired as a mandatory gate before predictions.
5. **Clean TESTSYM1 rows** from `data/apex.db` (test pollution).

## P1 — Research quality

6. **IN price backfill resume** — `apex prices-backfill -m IN
   --from-universe`; ~5.5k symbols still uncovered. Binding constraint
   on every IN metric.
7. **Growth-inflection label builders** — revenue/profit/margin
   acceleration features → Task labels (directive §5).
8. **Governance feature family** — blocked on data source (pledge,
   insider, RPT). Lowest priority until source exists.
9. **Seq-native DL archs** — TCN/PatchTST/N-BEATS behind the existing
   harness; torch-cpu already installed.
10. **Foundation models** — verify TimesFM adapter; benchmark vs
    statistical baselines before adoption (directive: no forced fits).

## P2 — Decision engine

11. **Per-market/horizon auto model selection** — `zoo-compare`/`wf-eval`
    → persist choice in `model_registry` → `recommend` consumes it.
12. ~~**Policy-level backtest**~~ **DONE (v1)** — `research/policy_eval.py`
    + `apex policy-eval`: replays persisted decide snapshots through the
    gates, scores gated pick vs ungated top-p_up vs UP-mean/all-mean
    baselines on realized forward returns; unresolved windows skipped.
    Still open: benchmark-index baseline + multi-seed significance.
13. **MAE / expected-drawdown fields** — §7 lists max-adverse-excursion
    and expected drawdown; currently proxied by ES-q05 only.
14. **DLQ + WebSocket ingestion** — real-time refresh path; batch
    `decide` is current.

## P3 — Daily product

15. ~~**Briefing dashboard page**~~ **PARTIAL** — `/api/briefing`
    endpoint serves the latest persisted snapshot (verdict, funnel,
    near-misses); HTML dashboard card still open.
16. **Notification channel** — at minimum a persisted briefing record
    consumed by dashboard; email/webhook optional.
17. **§10 report completeness** — entry zone, invalidation, S/R,
    catalysts, governance risks: partially in `explain.py`; audit the
    20-field list against output and fill honest gaps (no fabricated
    targets).
18. **Historical recommendation tracker view** — all recs +
    no-rec days + resolved outcomes (`direction_evals` join).
19. **E2E worker test** — scheduler → briefing worker → persisted
    snapshot round-trip.

## P4 — Advanced

20. **NLP claim-provenance store** — source URL/doc ID/passage/
    confidence/verified-vs-inferred per extracted claim (§13).
21. **Graph relationships** — needs relationship data first.
22. **Key-gated sources activation** — set `FRED_API_KEY`,
    `EODHD_API_KEY`, `TWELVE_DATA_API_KEY` to unlock adapters.
23. **Ollama live verification** — `decide --explain` narrative path
    tested only structurally; needs Ollama running.
24. **Reconcile `recommend` vs `decisions`+`briefing`** — one product
    path (see FINAL_GAP_AUDIT §4).

## External blockers (cannot be coded around)

- Delisted Indian equity history (survivorship)
- India XBRL / MCA filings access
- Licensed intraday & F&O data
- API keys for FRED/EODHD/TwelveData
- Ollama runtime for LLM narratives
