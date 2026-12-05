"""Government tender worker — World Bank procurement awards ->
GovernmentContract rows + GOVERNMENT_TENDER events for resolved
listed bidders. Daily cadence; WB posts award notices continuously.
"""
from __future__ import annotations

from apex.workers.base import Schedule, Worker


class TendersWorker(Worker):
    name = "govt_tenders"
    description = ("World Bank procurement awards (IN) -> "
                   "government_contracts + tender events")
    schedule = Schedule(kind="daily", at="20:00", tz="Asia/Kolkata",
                        market="IN")

    def run(self) -> None:
        from apex.intelligence.tenders import ingest_worldbank_tenders
        stats = ingest_worldbank_tenders(country="India", market="IN",
                                         days=30, rows=100)
        self.checkpoint("last", stats)
        self.logger.info("tenders_run", **stats)
