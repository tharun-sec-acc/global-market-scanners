# Promoter & Governance Monitoring

## Implemented

- **Shareholding patterns** → `OwnershipSnapshot` per
  (market, symbol, quarter_end): promoter %, public %, others %.
  FII/DII/pledge columns stay `NULL` — nsepython's summary endpoint
  doesn't expose them; the XBRL filing does (future work).
- **Ownership-change events** → `ownership_change_events()` compares
  the two latest snapshots; |Δ| ≥ 1pp promoter or public →
  `OWNERSHIP_CHANGE` event with QoQ deltas in evidence, deduped on
  headline+type.
- **Promoter/insider deal types** — `promoter_buy`, `promoter_sell`,
  `insider_buy`, `insider_sell`, `share_pledge`, `pledge_reduction`
  exist in `EventType`; producers pending (SAST/insider-trade
  disclosures connector).

## Explicitly not done (honest gaps)

- Pledge creation/release/invocation — requires parsing shareholding
  XBRL or SEBI SAST filings; not yet implemented.
- Insider-trade (Regulation 7) disclosures — NSE endpoint exists
  (`nsepython` insider-trade series); connector pending.
- Director dealings, mgmt changes, auditor changes — arrive via
  announcements/news classification today.
- Promoter person-level identity — no person registry yet.

## Interpretation rules

- Promoter accumulation is `positive`, distribution `negative` in
  `direction`, but always with `materiality` scaled by |Δpp|/5 and
  `confidence` reflecting that quarterly data is stale by nature.
- Never treat one QoQ change as a trend — the event stores both
  `pattern_date`s so consumers can see the comparison window.
