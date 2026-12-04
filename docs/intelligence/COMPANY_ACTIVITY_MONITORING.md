# Company Activity Monitoring

## Implemented

- **Exchange filings**: `nsepython` circulars, annual reports, past
  results, shareholding — via `IndiaFilingsWorker` → `Document`/
  `NewsItem` → classification → `Event`.
- **BSE corporate actions**: `connectors/india.py`
  `bse_corporate_actions`.
- **NSE company identity**: `company_info()` → ISIN, industry, series
  (not yet persisted to `Security.provider_refs` — TODO).
- **US**: SEC EDGAR filings via `USFilingsWorker` + XBRL fundamentals.

## Event types produced

`order_win`, `contract_award`, `new_customer`, `capacity_expansion`,
`new_facility`, `product_launch`, `ma_activity`, `fundraising`,
`debt_reduction`, `regulatory_approval`, `earnings_surprise`,
`mgmt_change`, `auditor_resignation`, `regulatory_action`,
`litigation`, `government_tender`.

## Relationship graph

`Relationship` model supports supplier/customer/competitor/ownership/
policy edges with valid_from/to, confidence, source, evidence.
`PolicyExposure` and `GovernmentContract` models exist for
government/policy mapping. Edge population is currently sparse —
extraction is the bottleneck, not the schema.

## Gaps

- Company IR/newsroom crawling: not implemented (robots/terms
  review needed per domain).
- Order-book value extraction from filings: events capture the
  announcement; structured ₹-value parsing pending.
- Supply-chain edges: require reliable co-mention + evidence rules —
  deliberately conservative to avoid false links.
