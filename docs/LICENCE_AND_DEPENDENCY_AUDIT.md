# APEX — Licence & Dependency Audit

## Repository licences

| Repo | Licence | Action taken |
|---|---|---|
| herrrickshaw/global-market-scanners | Verify in repo `LICENSE` | Host repo — no copying needed |
| KarneeshkarV/screener | Verify in repo `LICENSE` | Vendored into `screener/` — **confirm licence permits redistribution before publishing** |
| rejinreeza/trading_tool | Not verified | Reference only; no code copied |
| puneetdixit200/stockmarket | Not verified | Reference only; no code copied |

> Action required: check `screener/LICENSE` before any public release of
> GMS+APEX. If it is not permissive (MIT/Apache/BSD), the vendored copy must
> be replaced by a dependency or the repo kept private.

## Python dependencies (added for APEX)

Pinned in `requirements.txt` (see file for exact versions). Categories:

- **Web/API:** fastapi, uvicorn, requests, feedparser
- **Data:** pandas, numpy, pyarrow (parquet), duckdb, polars, scipy,
  scikit-learn, statsmodels, xgboost, lightgbm
- **DB:** sqlalchemy, alembic
- **AI:** ollama (python client), pydantic
- **Browser:** playwright (+ chromium install step)
- **Market data:** yfinance (already present), nsepython, bseindia,
  jugaad-data (optional)

## Notes

- `xgboost`/`lightgbm` are installed-capable but unused until justified —
  they add ~500 MB. Remove from a minimal install if disk-constrained.
- `playwright` requires `playwright install chromium` (~150 MB) — optional;
  `browser_collection` worker soft-fails without it.
- `nsepython`, `bseindia`, `jugaad-data` are unofficial/unofficial-adjacent
  wrappers around public endpoints. They may break without notice; APEX
  connectors all have HTTP fallbacks or soft-fail.
- No GPL/AGPL dependencies were knowingly introduced. Verify `jugaad-data`
  and `openscreener` licences before redistribution.
- Secrets: none committed. `FMP_API_KEY`, `TURSO_*` are env-only.
  `APEX_SEC_USER_AGENT` should be set to a real contact.
