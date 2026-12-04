# Entity Resolution

`apex/intelligence/entities.py` resolves mentions → `Security` rows.

## Resolution ladder

1. `resolve_symbol` — exact `Security.symbol`, then
   `provider_refs.yfinance`, then `SecurityAlias` (confidence 1.0 / 0.95 /
   0.9).
2. `resolve_name` — issuer-name ILIKE → security-name ILIKE
   (0.85 / 0.8).
3. `resolve_mention` / `resolve_all` — classifier output mentions.

## Rules

- Exact symbol match only; **never merge on name similarity alone**.
- Deal ingestion tries `SYM`, `SYM.NS`, `SYM.BO` because NSE bulk-deal
  symbols are bare while stored symbols carry exchange suffixes.
- Every `EventSecurity` link records `role` (`affected`, etc.) — a
  mention is not automatically "affected"; role assignment happens at
  extraction time with evidence.

## Canonical IDs

- `securities.security_id` — canonical for listed instruments.
- `issuers.issuer_id` — legal entity behind securities.
- `persons` — directors/promoters/execs (`Person` model exists;
  population pending SAST/insider connectors).
- `relationships` — typed edges with `valid_from`/`valid_to`,
  `confidence`, `source`, `evidence` (supplier/customer/ownership/…).

## Gaps (honest)

- No promoter/person registry yet — bulk-deal `Client Name` strings are
  stored as evidence text, not resolved persons.
- ISIN crosswalk exists in `company_info` but isn't persisted yet.
- Temporal graph queries: schema supports `valid_from/to`; query layer
  pending.
