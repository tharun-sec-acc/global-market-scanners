"""APEX scheduler — drives registered workers on their declared schedules.

Tick loop (default 60s). For each worker:
- ``interval``: run when ``seconds`` elapsed since last success.
- ``daily``/``weekly``/``market_*``: clock gate + dedupe via heartbeat
  ``last_run_at`` (local date / ISO week) + exchange-calendar check for
  market-aware kinds (uses ``market_holidays`` from the parent repo).
- ``manual``: never auto-run.

Workers run in-process threads spawned per due worker; a worker that is
already running is skipped (no overlapping runs of the same worker).
"""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from apex.logging import get_logger
from apex.models import WorkerHeartbeat
from apex.workers.base import Schedule, Worker

log = get_logger("apex.scheduler")

try:  # parent-repo trading calendar
    from market_holidays import is_trading_day  # type: ignore
except Exception:  # pragma: no cover - calendar optional
    def is_trading_day(market: str, d) -> bool:  # type: ignore
        return True


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _local_now(tz: str) -> datetime:
    import zoneinfo

    return _utcnow().replace(tzinfo=timezone.utc).astimezone(zoneinfo.ZoneInfo(tz))


def _already_ran_today(hb: WorkerHeartbeat | None, schedule: Schedule) -> bool:
    if hb is None or hb.last_run_at is None:
        return False
    local_last = hb.last_run_at.replace(tzinfo=timezone.utc).astimezone(
        _tz(schedule.tz)
    )
    local_now = _local_now(schedule.tz)
    if schedule.kind == "weekly":
        return (
            local_last.isocalendar()[:2] == local_now.isocalendar()[:2]
        )
    return local_last.date() == local_now.date()


def _tz(name: str):
    import zoneinfo

    return zoneinfo.ZoneInfo(name)


def _market_open_today(schedule: Schedule) -> bool:
    """Exchange-calendar gate for market_open/market_close kinds."""
    if not schedule.market:
        return True
    return is_trading_day(schedule.market, _utcnow().date())


class Scheduler:
    def __init__(self, workers: list[Worker], tick_seconds: int = 60) -> None:
        self.workers = {w.name: w for w in workers}
        self.tick_seconds = tick_seconds
        self._running: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def run_forever(self) -> None:
        log.info("scheduler_started", workers=sorted(self.workers),
                 tick=self.tick_seconds)
        while not self._stop.is_set():
            self.tick()
            self._stop.wait(self.tick_seconds)

    def stop(self) -> None:
        self._stop.set()
        for w in self.workers.values():
            w.stop()

    def tick(self) -> list[str]:
        """One scheduling pass; returns names of workers invoked."""
        invoked: list[str] = []
        now = _utcnow()
        for name, worker in self.workers.items():
            sched = worker.schedule
            if sched.kind == "manual":
                continue
            if name in self._running:
                continue
            if sched.kind == "interval":
                if not self._interval_due(worker, now):
                    continue
            else:
                if not self._calendar_due(worker, now):
                    continue
            self._invoke(worker)
            invoked.append(name)
        return invoked

    # -- due checks ---------------------------------------------------------

    def _interval_due(self, worker: Worker, now: datetime) -> bool:
        sched: Schedule = worker.schedule
        with SessionLocal_read() as s:
            hb = s.get(WorkerHeartbeat, worker.name)
            last = hb.last_success_at or hb.last_run_at if hb else None
        if last is None:
            return True
        return now - last >= timedelta(seconds=sched.seconds)

    def _calendar_due(self, worker: Worker, now: datetime) -> bool:
        sched: Schedule = worker.schedule
        import zoneinfo

        local = now.replace(tzinfo=timezone.utc).astimezone(
            zoneinfo.ZoneInfo(sched.tz)
        )
        hh, mm = (int(x) for x in sched.at.split(":"))
        if (local.hour, local.minute) < (hh, mm):
            return False
        if sched.kind in {"market_open", "market_close"} and not _market_open_today(
            sched
        ):
            return False
        if _already_ran(worker, sched):
            return False
        return True

    def _invoke(self, worker: Worker) -> None:
        def _target() -> None:
            try:
                worker.run_once()
            except Exception:  # noqa: BLE001 - already recorded by run_once
                pass
            finally:
                with self._lock:
                    self._running.discard(worker.name)

        with self._lock:
            self._running.add(worker.name)
        threading.Thread(
            target=_target, name=f"run-{worker.name}", daemon=True
        ).start()


def _already_ran(worker: Worker, sched: Schedule) -> bool:
    from apex.db import SessionLocal

    with SessionLocal() as s:
        hb = s.get(WorkerHeartbeat, worker.name)
    return _already_ran_today(hb, sched)


# read-only session helper kept separate so tick() stays simple
def SessionLocal_read():  # noqa: N802 - mirrors SessionLocal usage
    from apex.db import SessionLocal

    return SessionLocal()


def build_default_workers() -> list[Worker]:
    """Instantiate every registered worker with its declared schedule."""
    from apex.workers.registry import WORKERS

    return [cls() for cls in WORKERS.values()]


def main() -> None:
    from apex.config import SETTINGS
    from apex.logging import configure_logging

    configure_logging()
    workers = build_default_workers()
    sched = Scheduler(workers, tick_seconds=SETTINGS.worker_tick_seconds)
    try:
        sched.run_forever()
    except KeyboardInterrupt:
        sched.stop()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
