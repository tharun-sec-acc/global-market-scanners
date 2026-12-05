"""Ownership & dealing worker — NSE shareholding patterns, bulk/block
deals, FII/DII flows.

Daily cadence: market-wide deals every run; shareholding patterns on a
rotating slice of the IN universe (quarterly data — weekly coverage is
plenty, checkpoint cursor spreads the load).
"""
from __future__ import annotations

from apex.workers.base import Schedule, Worker

SHAREHOLDING_SLICE = 150  # symbols per run


class OwnershipWorker(Worker):
    name = "ownership_in"
    description = ("NSE shareholding patterns + bulk/block deals + "
                   "FII/DII flows -> ownership snapshots & events")
    schedule = Schedule(kind="daily", at="18:30", tz="Asia/Kolkata",
                        market="IN")

    def run(self) -> None:
        from apex.intelligence import ownership as ow

        stats: dict = {}

        # 1. market-wide deals (same-day disclosures)
        try:
            stats["deals"] = ow.ingest_deals(market="IN")
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("deals_failed", error=str(exc)[:200])
            stats["deals"] = {"error": str(exc)[:200]}

        # 2. FII/DII daily flow (market-level)
        try:
            fiidii = ow.fiidii_latest()
            stats["fiidii"] = fiidii
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("fiidii_failed", error=str(exc)[:200])

        # 3. rotating shareholding slice over stored IN symbols
        try:
            from apex.analysis import prices as price_store
            syms = sorted(price_store.stored_symbols("IN"))
            if syms:
                cursor = int((self.get_checkpoint("shp_cursor") or {})
                             .get("i", 0))
                batch = syms[cursor:cursor + SHAREHOLDING_SLICE]
                if not batch:  # wrapped
                    cursor, batch = 0, syms[:SHAREHOLDING_SLICE]
                ok = err = 0
                for sym in batch:
                    if self.stop_requested:
                        break
                    base = sym.split(".")[0]
                    try:
                        r = ow.record_shareholding(base, market="IN")
                        if "error" in r:
                            err += 1
                        else:
                            ok += 1
                            ow.ownership_change_events(base, market="IN")
                            # FII/DII detail via screener.in — only when
                            # the latest snapshot still lacks it (one
                            # page fetch covers the whole history).
                            if ow.needs_shp_detail(base, market="IN"):
                                ow.record_shareholding_detail(
                                    base, market="IN")
                    except Exception:  # noqa: BLE001
                        err += 1
                nxt = (cursor + len(batch)) % max(len(syms), 1)
                self.checkpoint("shp_cursor", {"i": nxt})
                stats["shareholding"] = {"ok": ok, "err": err,
                                         "cursor": nxt,
                                         "universe": len(syms)}
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("shareholding_failed",
                                error=str(exc)[:200])
            stats["shareholding"] = {"error": str(exc)[:200]}

        # 4. insider-trading (PIT Reg-7 XBRL feed) + promoter pledges
        try:
            from apex.intelligence import insider as ins
            stats["insider"] = ins.ingest_insider_filings(days=7,
                                                           market="IN")
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("insider_failed", error=str(exc)[:200])
            stats["insider"] = {"error": str(exc)[:200]}
        try:
            from apex.intelligence import insider as ins
            stats["pledges"] = ins.ingest_pledge_data(market="IN")
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("pledges_failed", error=str(exc)[:200])
            stats["pledges"] = {"error": str(exc)[:200]}

        self.checkpoint("last", stats)
        self.logger.info("ownership_run", **{k: v for k, v in
                                             stats.items()
                                             if k != "fiidii"})
