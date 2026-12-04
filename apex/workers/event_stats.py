"""Event-outcome statistics worker — weekly per market.

Measures market-adjusted post-event returns per EventType from the
stored event ledger + price history, persisting to
``event_type_stats``. ``decide()`` consumes these as evidence context;
the stats only become directional inputs after ablation shows value.
"""
from __future__ import annotations

from apex.workers.base import Schedule, Worker


class EventStatsWorker(Worker):
    name = "event_stats"
    description = ("Per-event-type post-event abnormal returns "
                   "(market-adjusted) -> event_type_stats")
    schedule = Schedule(kind="weekly", weekday=0, at="19:00",
                        tz="Asia/Kolkata")

    def run(self) -> None:
        from apex.intelligence import event_stats as es

        stats: dict = {}
        for market in ("IN", "US"):
            try:
                stats[market] = es.compute_market_stats(market)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("event_stats_failed",
                                    market=market,
                                    error=str(exc)[:200])
                stats[market] = {"error": str(exc)[:200]}
        self.checkpoint("last", stats)
        self.logger.info("event_stats_run", **stats)
