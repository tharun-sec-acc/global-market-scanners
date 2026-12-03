"""Worker 1 — global security-universe sync.

Builds/maintains the security master (issuers + securities + aliases +
listings) from provider connectors. Idempotent: re-running upserts by
(country, exchange, symbol) and never deletes securities (delistings are
recorded via status, preserving history for unbiased backtests).
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import select

from apex.connectors import india as india_conn
from apex.connectors import us as us_conn
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import (
    AssetType,
    Issuer,
    Listing,
    ListingStatus,
    Security,
    Segment,
)
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.universe")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _segment(exchange: str, name: str = "") -> Segment:
    ex = exchange.upper()
    if "SME" in ex:
        return Segment.SME
    if ex in {"NSE", "BSE"}:
        return Segment.MAINBOARD
    return Segment.UNKNOWN


def _asset_type(row: dict[str, Any]) -> AssetType:
    sym = str(row.get("symbol", "")).upper()
    # heuristic; refined later by provider metadata
    if sym.startswith("^") or sym in {"SPY", "QQQ", "IWM", "DIA", "VTI", "VOO"}:
        return AssetType.INDEX if sym.startswith("^") else AssetType.ETF
    return AssetType.EQUITY


def upsert_security(row: dict[str, Any], country: str, source: str) -> Security:
    """Idempotent upsert keyed on (country, exchange, symbol)."""
    exchange = str(row.get("exchange") or "UNKNOWN").upper()[:20]
    symbol = str(row.get("symbol") or "").strip().upper()[:40]
    if not symbol:
        raise ValueError("empty symbol")
    with SessionLocal() as s:
        sec = s.execute(
            select(Security).where(
                Security.country == country,
                Security.exchange == exchange,
                Security.symbol == symbol,
            )
        ).scalar_one_or_none()
        name = str(row.get("name") or symbol)[:300]
        if sec is None:
            sec = Security(
                country=country, exchange=exchange, symbol=symbol, name=name
            )
            s.add(sec)
        else:
            if name and name != symbol:
                sec.name = name
        sec.asset_type = _asset_type(row)
        sec.segment = _segment(exchange, name)
        if row.get("industry"):
            sec.industry = str(row["industry"])[:160]
        refs = dict(sec.provider_refs or {})
        if row.get("yfinance"):
            refs["yfinance"] = row["yfinance"]
        if row.get("cik"):
            refs["cik"] = row["cik"]
        sec.provider_refs = refs
        # ISIN dedup: same ISIN on another listing -> share that issuer.
        isin = str(row.get("isin") or "").strip().upper()[:12]
        if isin:
            sec.isin = isin if len(isin) == 12 else sec.isin
            twin = s.execute(
                select(Security).where(
                    Security.isin == isin,
                    Security.security_id != sec.security_id,
                ).limit(1)
            ).scalar_one_or_none()
            if twin is not None and twin.issuer_id:
                sec.issuer_id = twin.issuer_id
        prov = dict(sec.provenance or {})
        prov[source] = {"last_seen": _utcnow().isoformat()}
        sec.provenance = prov
        # issuer: reuse by name within country
        issuer = None
        if sec.issuer_id:
            issuer = s.get(Issuer, sec.issuer_id)
        if issuer is None and name:
            issuer = s.execute(
                select(Issuer).where(
                    Issuer.country == country, Issuer.name == name
                )
            ).scalar_one_or_none()
            if issuer is None:
                issuer = Issuer(country=country, name=name,
                                industry=sec.industry)
                s.add(issuer)
                s.flush()
            sec.issuer_id = issuer.issuer_id
        s.flush()  # populate security_id for FK use below
        # listing row
        listing = s.execute(
            select(Listing).where(
                Listing.security_id == sec.security_id,
                Listing.exchange == exchange,
                Listing.symbol == symbol,
                Listing.valid_to.is_(None),
            )
        ).scalar_one_or_none() if sec.security_id else None
        if listing is None and sec.security_id:
            s.add(Listing(security_id=sec.security_id, exchange=exchange,
                          symbol=symbol, valid_from=date.today(),
                          status=ListingStatus.ACTIVE))
        s.commit()
        return sec


class UniverseWorker(Worker):
    name = "security_universe"
    description = "Sync listed universe (India NSE/BSE/SME + US SEC EDGAR)"
    schedule = Schedule(kind="daily", at="07:00", tz="Asia/Kolkata")

    def run(self) -> None:
        counts: dict[str, int] = {}
        # India
        for label, fn in [
            ("nse", india_conn.nse_equity_universe),
            ("bse", india_conn.bse_equity_universe),
            ("nse_sme", india_conn.sme_universe),
        ]:
            res = fn()
            if not res.ok or not res.data:
                self.logger.warning("universe_source_failed",
                                    source=label, error=res.error)
                continue
            n = 0
            for row in res.data:
                try:
                    upsert_security(row, "IN", label)
                    n += 1
                except Exception as exc:  # noqa: BLE001
                    self.logger.debug("upsert_skip", row=row, error=str(exc))
            counts[label] = n
            self.logger.info("universe_synced", market="IN", source=label, count=n)

        # US — EDGAR full filer universe
        res = us_conn.edgar_company_tickers()
        if res.ok and res.data:
            n = 0
            for row in res.data:
                try:
                    upsert_security(
                        {
                            "exchange": row.get("exchange") or "US",
                            "symbol": row["ticker"],
                            "name": row.get("name") or row["ticker"],
                            "yfinance": row.get("yfinance"),
                            "cik": row.get("cik"),
                        },
                        "US", "sec_edgar",
                    )
                    n += 1
                except Exception:  # noqa: BLE001
                    continue
            counts["us_edgar"] = n
            self.logger.info("universe_synced", market="US", source="edgar",
                             count=n)
        else:
            self.logger.warning("universe_source_failed", source="edgar",
                                error=res.error)

        self.checkpoint("last_counts", counts)
        self.logger.info("universe_run_complete", counts=counts)
