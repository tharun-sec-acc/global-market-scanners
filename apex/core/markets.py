"""Market adapters — per-market calendar, timezone, currency, session.

Blueprint §4/B4: one global scheduler cannot serve all markets. Each
adapter declares the facts workers and the briefing need; session
labels and schedules derive from it rather than hardcoded strings.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import Any
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class MarketAdapter:
    code: str                    # "IN" | "US" | ...
    name: str
    timezone: str                # IANA tz
    currency: str
    exchange_ids: tuple[str, ...]
    open_time: time              # local regular-session open
    close_time: time
    benchmark_symbol: str        # price-store symbol for index proxy
    benchmark_name: str
    yfinance_suffixes: tuple[str, ...] = ()
    disclosure_notes: str = ""
    license_notes: str = ""

    def now_local(self) -> datetime:
        return datetime.now(ZoneInfo(self.timezone))

    def session_label(self, now: datetime | None = None) -> str:
        """premarket | open | post_open | closed — vs local wall clock.

        Weekends label by clock anyway; the consumer cares which
        session's *data* a run may contain, and daily-bar pipelines are
        always prior-close regardless.
        """
        now = now or self.now_local()
        if now.tzinfo is None:
            now = now.replace(tzinfo=ZoneInfo(self.timezone))
        cur = now.timetz().replace(tzinfo=None)
        if cur < self.open_time:
            return "premarket"
        if cur < self.close_time:
            return "open"
        return "post_open"

    def minutes_to_open(self, now: datetime | None = None) -> float:
        now = now or self.now_local()
        open_dt = now.replace(hour=self.open_time.hour,
                              minute=self.open_time.minute,
                              second=0, microsecond=0)
        return (open_dt - now).total_seconds() / 60.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code, "name": self.name,
            "timezone": self.timezone, "currency": self.currency,
            "exchange_ids": list(self.exchange_ids),
            "open": self.open_time.isoformat(),
            "close": self.close_time.isoformat(),
            "benchmark": self.benchmark_symbol,
            "benchmark_name": self.benchmark_name,
            "yfinance_suffixes": list(self.yfinance_suffixes),
            "disclosure_notes": self.disclosure_notes,
        }


MARKETS: dict[str, MarketAdapter] = {
    "IN": MarketAdapter(
        code="IN", name="India", timezone="Asia/Kolkata",
        currency="INR", exchange_ids=("NSE", "BSE"),
        open_time=time(9, 15), close_time=time(15, 30),
        benchmark_symbol="^NSEI", benchmark_name="NIFTY 50",
        yfinance_suffixes=(".NS", ".BO"),
        disclosure_notes=("quarterly shareholding PATTERN, daily "
                          "bulk/block deals, Reg-7 insider trades, "
                          "SAST promoter disclosures — reporting "
                          "delays must be preserved"),
        license_notes="public exchange disclosures; nsepython handshake",
    ),
    "US": MarketAdapter(
        code="US", name="United States", timezone="America/New_York",
        currency="USD", exchange_ids=("NYSE", "NASDAQ"),
        open_time=time(9, 30), close_time=time(16, 0),
        benchmark_symbol="SPY", benchmark_name="S&P 500 ETF",
        yfinance_suffixes=(),
        disclosure_notes=("SEC EDGAR filings (10-Q/10-K/8-K/Form 4/"
                          "13F) — structured XBRL + filing timestamps"),
        license_notes="SEC fair-access API; yfinance unofficial",
    ),
}


def get(code: str) -> MarketAdapter | None:
    return MARKETS.get(code.upper())


def list_markets() -> list[MarketAdapter]:
    return list(MARKETS.values())


__all__ = ["MarketAdapter", "MARKETS", "get", "list_markets"]
