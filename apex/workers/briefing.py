"""Morning briefing worker — the daily product (§9).

Runs the unified decision engine and the qualification gates once per
trading morning per market, persisting an immutable briefing snapshot
(pick or NO_RECOMMENDATION). Heavy path: full decide() retrain — kept
to once-daily market_open schedules, never interval-driven.
"""
from __future__ import annotations

import os

from apex.workers.base import Schedule, Worker


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


class MorningBriefingWorker(Worker):
    """One market's daily briefing. ``market`` is set by subclass."""

    market = "IN"
    horizon = "20d"
    name = "morning_briefing_in"
    description = ("Daily UP/DOWN decision + qualification gates -> "
                   "one pick or NO_RECOMMENDATION")
    schedule = Schedule(kind="market_open", at="09:20",
                        tz="Asia/Kolkata", market="IN")

    def run(self) -> None:
        from apex.research import briefing

        cfg = briefing.BriefingConfig(horizon=self.horizon)
        out = briefing.run_morning(
            self.market, horizon=self.horizon,
            limit=_env_int("APEX_BRIEFING_LIMIT", 40),
            persist=True, cfg=cfg)
        verdict = out.get("verdict", out.get("error", "error"))
        self.logger.info("briefing_done", market=self.market,
                         verdict=verdict,
                         screened=out.get("screened"),
                         n_qualified=out.get("n_qualified"))


class USMorningBriefingWorker(MorningBriefingWorker):
    market = "US"
    name = "morning_briefing_us"
    schedule = Schedule(kind="market_open", at="09:35",
                        tz="America/New_York", market="US")


__all__ = ["MorningBriefingWorker", "USMorningBriefingWorker"]
