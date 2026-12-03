# APEX — Repository Audit

Audit of the repositories APEX builds on, performed before implementation.
Scope: what each repo actually does (verified by reading source), what APEX
reuses, and what was deliberately not taken.

## 1. global-market-scanners (primary foundation)

**Source:** https://github.com/herrrickshaw/global-market-scanners
**Role in APEX:** host repository; broad market-research and scanning
foundation.

### Verified capabilities

| Area | Implementation | Status |
|---|---|---|
| Market scanners | 19 markets, news/sentiment/RSS-driven | Working |
| DVM/QMJ scoring | `scoring.py`, deterministic composite scores | Working |
| DuckDB warehouse | `warehouse.py` — parquet-backed analytics | Working |
| FastAPI service | `serve.py` | Working |
| India data | `nseindia`-style fetchers, `market_holidays.py` calendars | Working |
| US data | yfinance paths | Working |

### Gaps APEX fills

- No unified security master (tickers treated as identifiers).
- No persistent worker framework (no heartbeats/checkpoints/retry).
- No event/filing ingestion pipeline for India+US.
- No prediction ledger or walk-forward validation harness.
- No local-LLM layer.

APEX (`apex/`) is additive: it does not modify GMS scanner behaviour.

## 2. screener (strategy & screening library)

**Source:** https://github.com/KarneeshkarV/screener
**Role in APEX:** strategy and screening library; vendored into GMS as
`screener/` (253 files) during the merge phase.

### Verified capabilities (inspected + smoke-tested)

- Backtest engine: `backtest-rolling`, `backtest-historical`,
  `backtest-monte-carlo`; position sizing (`equal_slot`, `fixed_risk`,
  `atr_risk`, `inverse_vol`); Pine-like expressions; PIT universes
  (`sp500`, `nifty50/500`, `sensex`, dynamic); regime gating; earnings
  blackout.
- Screens: `screen`, `conviction`, `garp`, `rs-breakout`,
  `mark-minervini`, `unusual-volume`, `operator-scan`, `promoter-buys`,
  `seasonality`, `sector-rotation`.
- Options & events: `options` (NSE/CBOE/yfinance), `earnings-backtest`,
  `earnings-pead`, `index-inclusion`, `filings`, `institutional`.
- Research pipeline: `optimize grid|walk-forward|validate`,
  `factor-tearsheet`, `history`/`--from-run` replay.

### Verified limitations

- State under `~/.screener/` — outside the APEX data directory; APEX workers
  read APEX-owned stores, not screener state.
- `fcntl` POSIX file lock — patched locally for Windows (`msvcrt`);
  upstream remains POSIX-only.
- `tradingview-screener` had a PyPI resolution quirk on the build machine;
  wheel installed manually. Pin and verify on fresh installs.
- ~1,400-test suite not vendored; only package code was merged.
- yfinance-dependent paths share the same rate-limit exposure as APEX
  market-data workers.

### How APEX uses it

APEX does not call screener internals at runtime. The screener remains the
**backtest authority**: APEX predictions and signals are evaluated against
screener backtests (`optimize walk-forward`, `backtest-rolling`) rather than
duplicating a backtester. `apex.analysis.technical` implements a small causal
indicator set solely to produce scorer inputs.

## 3. rejinreeza/trading_tool (methodology reference)

**Role:** reference only. Inspected for ideas around trade journaling,
position sizing and review loops. No code ported — licensing and code
quality were not verified to a standard that justified vendoring, and APEX's
worker/prediction-ledger design already covers the useful concepts.

## 4. puneetdixit200/stockmarket (methodology reference)

**Role:** reference only. Educational-style repository; used to sanity-check
indicator choices (RSI/MACD/ATR conventions) against
`apex.analysis.technical`. No code ported.

## Reuse summary

| Repo | Reused as | How |
|---|---|---|
| global-market-scanners | Foundation + host | `apex/` package inside repo; reuses `market_holidays.py`, yfinance paths, DuckDB warehouse patterns |
| screener | Backtest authority | Vendored package; invoked via `python -m screener` for strategy validation |
| trading_tool | Methodology reference | Design ideas only |
| stockmarket | Methodology reference | Indicator-convention sanity check only |

## Upstream pins

- `global-market-scanners`: local working tree (this repo).
- `screener`: vendored at merge time; upstream commit not pinned in-repo —
  record the vendored snapshot hash in `LICENCE_AND_DEPENDENCY_AUDIT.md`.
- `trading_tool`, `stockmarket`: cloned to a temp dir for inspection only;
  nothing copied.
