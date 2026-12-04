# Event Taxonomy

`EventType` enum (`apex/models.py`) is the canonical taxonomy. Events
are stored once, immutably; corrections arrive as new events/versions,
never rewrites.

## Corporate / commercial

`order_win`, `contract_award`, `new_customer`, `capacity_expansion`,
`new_facility`, `product_launch`, `ma_activity`, `fundraising`,
`debt_reduction`, `regulatory_approval`

## Results / financial

`earnings_surprise`, `margin_expansion`, `margin_contraction`,
`cashflow_deterioration`

## Ownership / insider / promoter

`promoter_buy`, `promoter_sell`, `insider_buy`, `insider_sell`,
`bulk_deal`, `block_deal`, `ownership_change`, `share_pledge`,
`pledge_reduction`

## Governance / regulatory

`mgmt_change`, `auditor_resignation`, `regulatory_action`, `litigation`

## Macro / policy / geopolitics

`policy_change`, `sector_development`, `geopolitical`,
`commodity_move`, `supply_chain`, `government_tender`

## Classification flow

1. Source adapters emit raw items (`NewsItem`, `Document`, deal rows).
2. `classifier.py` + Ollama worker assign `EventType` + entities.
3. `events.py`/`create_event_from_classification` persists `Event` +
   `EventSecurity` links.
4. `corroborate_events` upgrades `VerificationStatus`
   (single_source → multi_source → officially_confirmed).

## Direction & materiality semantics

- `direction`: positive/negative/neutral — the *event's* likely price
  implication, set conservatively. Deal events are always neutral.
- `materiality` 0..1 — sized by disclosed value (deals: ₹ Cr scaled),
  not by predicted impact.
- `sentiment` -1..+1 — source tone; kept separate from `direction`.
