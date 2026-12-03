"""Workers 2-3 — India & US market-data ingestion.

Pulls daily OHLCV via yfinance into the parquet price store. Universe-aware:
iterates active securities for the market, refreshes each symbol's recent
window, checkpoints progress so an interrupted run resumes.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import select

from apex.analysis import prices as price_store
from apex.config import SETTINGS
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import Security, ListingStatus
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.market_data")

# How many symbols per run to bound runtime on a laptop (rest next run).
MAX_SYMBOLS_PER_RUN = 400


def _active_symbols(country: str, limit: int) -> list[Security]:
    with SessionLocal() as s:
        return list(
            s.execute(
                select(Security)
                .where(Security.country == country)
                .where(Security.status == ListingStatus.ACTIVE)
                .order_by(Security.symbol)
                .limit(limit)
            ).scalars().all()
        )


def _checkpoint_cursor(worker: str, key: str) -> int:
    from apex.db import SessionLocal as SL
    from apex.models import JobCheckpoint

    with SL() as s:
        row = s.execute(
            select(JobCheckpoint).where(
                JobCheckpoint.worker == worker, JobCheckpoint.key == key
            )
        ).scalar_one_or_none()
        return int((row.state or {}).get("cursor", 0)) if row else 0


def _set_cursor(worker: str, key: str, cursor: int, extra: dict | None = None) -> None:
    w = _WORKER_INSTANCES.get(worker)
    if w is not None:
        w.checkpoint(key, {"cursor": cursor, **(extra or {})})


_WORKER_INSTANCES: dict[str, Worker] = {}


class _MarketDataWorker(Worker):
    market: str = ""
    checkpoint_key = "price_cursor"

    def _symbols(self) -> list[Security]:
        return _active_symbols(self.market, MAX_SYMBOLS_PER_RUN)

    def run(self) -> None:
        _WORKER_INSTANCES[self.name] = self
        secs = self._symbols()
        if not secs:
            self.logger.warning("no_symbols", market=self.market,
                                hint="run security_universe worker first")
            return
        start = _checkpoint_cursor(self.name, self.checkpoint_key)
        batch = secs[start:start + MAX_SYMBOLS_PER_RUN]
        ok = fail = 0
        for i, sec in enumerate(batch):
            if self.stop_requested:
                break
            try:
                n = price_store.update_symbol(
                    sec.country, sec.yf_symbol, lookback_days=400
                )
                ok += 1 if n >= 0 else 0
            except Exception as exc:  # noqa: BLE001
                fail += 1
                self.logger.debug("price_update_failed",
                                  symbol=sec.symbol, error=str(exc))
            if (i + 1) % 25 == 0:
                _set_cursor(self.name, self.checkpoint_key,
                            start + i + 1, {"ok": ok, "fail": fail})
        new_cursor = start + len(batch)
        if new_cursor >= len(secs) or new_cursor >= MAX_SYMBOLS_PER_RUN:
            new_cursor = 0  # wrapped — next run starts over (incremental anyway)
        _set_cursor(self.name, self.checkpoint_key, new_cursor,
                    {"ok": ok, "fail": fail, "as_of": str(date.today())})
        self.logger.info("market_data_run", market=self.market,
                         processed=len(batch), ok=ok, fail=fail)


class IndiaMarketDataWorker(_MarketDataWorker):
    name = "market_data_in"
    description = "India daily OHLCV (NSE/BSE/SME) -> parquet"
    market = "IN"
    schedule = Schedule(kind="interval", seconds=3600)


class USMarketDataWorker(_MarketDataWorker):
    name = "market_data_us"
    description = "US daily OHLCV (NYSE/NASDAQ) -> parquet"
    market = "US"
    schedule = Schedule(kind="interval", seconds=3600)
