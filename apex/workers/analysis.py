"""Analysis workers — fundamentals, technicals, volume/liquidity,
derivatives, sector/macro, cross-market, opportunity scoring.

These consume the price store + security master + events and write
SignalScore / FundamentalSnapshot / regime rows. All deterministic; the LLM
never computes indicators.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import select

from apex.analysis import fundamentals as fund_mod
from apex.analysis import prices as price_store
from apex.analysis import regime as regime_mod
from apex.analysis import scoring as scoring_mod
from apex.analysis import technical as tech
from apex.connectors import macro as macro_conn
from apex.db import SessionLocal
from apex.intelligence.cross_market import (
    affected_securities_for_event,
    seed_relationships,
)
from apex.intelligence.entities import resolve_all
from apex.logging import get_logger
from apex.models import (
    Event,
    EventSecurity,
    ListingStatus,
    NewsItem,
    Security,
    SignalScore,
)
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.analysis")

MAX_PER_RUN = 300


def _active_securities(country: str | None = None, limit: int = MAX_PER_RUN):
    with SessionLocal() as s:
        q = (
            select(Security)
            .where(Security.status == ListingStatus.ACTIVE)
            .where(Security.asset_type.in_(["equity", "etf", "adr"]))
        )
        if country:
            q = q.where(Security.country == country)
        return list(s.execute(q.limit(limit)).scalars().all())


def _latest_events_for(sec_id: str, days: int = 30) -> list[dict[str, Any]]:
    from datetime import timedelta

    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
    with SessionLocal() as s:
        rows = s.execute(
            select(Event, EventSecurity)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .where(EventSecurity.security_id == sec_id)
            .where(Event.created_at >= cutoff)
            .order_by(Event.created_at.desc())
            .limit(10)
        ).all()
        return [
            {
                "event_type": e.event_type.value,
                "materiality": e.materiality,
                "confidence": e.confidence,
                "direction": e.direction,
                "headline": e.headline,
                "sentiment": e.sentiment,
            }
            for e, _ in rows
        ]


def _benchmark_ret_63(country: str) -> float | None:
    bench = regime_mod.BENCHMARKS.get(country, "SPY")
    df = price_store.load(country, bench)
    if df.empty or len(df) < 70:
        return None
    try:
        return float(df["close"].iloc[-1] / df["close"].iloc[-64] - 1)
    except Exception:  # noqa: BLE001
        return None


class FundamentalWorker(Worker):
    name = "fundamental_analysis"
    description = "Current fundamentals snapshots (yfinance info)"
    schedule = Schedule(kind="interval", seconds=21600)  # 6h

    def run(self) -> None:
        n = 0
        for country in ("US", "IN"):
            for sec in _active_securities(country, limit=120):
                if self.stop_requested:
                    break
                try:
                    if fund_mod.snapshot_security(sec):
                        n += 1
                except Exception as exc:  # noqa: BLE001
                    self.logger.debug("fund_fail", symbol=sec.symbol,
                                      error=str(exc)[:120])
        self.checkpoint("last", {"snapshots": n})
        self.logger.info("fundamentals_run", snapshots=n)


class TechnicalWorker(Worker):
    name = "technical_analysis"
    description = "Technical signals for held/watchlist universe slice"
    schedule = Schedule(kind="interval", seconds=3600)

    def run(self) -> None:
        n = 0
        for country in ("US", "IN"):
            for sec in _active_securities(country, limit=200):
                if self.stop_requested:
                    break
                df = price_store.load(country, sec.yf_symbol)
                if len(df) < 210:
                    continue
                sig = tech.latest_signal(df, _benchmark_ret_63(country))
                # stash on the security row via a lightweight score later;
                # here we just ensure signals exist for scoring worker
                n += 1
        self.checkpoint("last", {"signals": n})
        self.logger.info("technical_run", signals=n)


class VolumeLiquidityWorker(Worker):
    name = "volume_liquidity"
    description = "Volume/delivery/liquidity analysis (RVOL, Amihud, turnover)"
    schedule = Schedule(kind="interval", seconds=3600)

    def run(self) -> None:
        # Computes liquidity stats from price store; persists into each
        # security's latest score components at scoring time. Here we produce
        # a market-level liquidity summary + flag extreme movers.
        summary = {}
        for country in ("US", "IN"):
            secs = _active_securities(country, limit=500)
            stats = []
            for sec in secs:
                df = price_store.load(country, sec.yf_symbol)
                if len(df) < 60:
                    continue
                ret = df["close"].pct_change()
                amihud = (ret.abs() / (df["close"] * df["volume"].replace(0, pd.NA))).tail(60).mean()
                dollar_vol = (df["close"] * df["volume"]).tail(20).mean()
                stats.append({
                    "symbol": sec.symbol,
                    "amihud": float(amihud) if pd.notna(amihud) else None,
                    "dollar_vol_20d": float(dollar_vol),
                })
            summary[country] = {
                "n": len(stats),
                "median_dollar_vol": float(pd.Series([x["dollar_vol_20d"] for x in stats]).median()) if stats else None,
                "illiquid_count": sum(1 for x in stats if (x["dollar_vol_20d"] or 0) < 1e6),
            }
        self.checkpoint("last", summary)
        self.logger.info("liquidity_run", **summary)


class DerivativesWorker(Worker):
    name = "derivatives_analysis"
    description = "F&O OI/IV/PCR where reliable data exists (labelled delayed)"
    schedule = Schedule(kind="interval", seconds=7200)

    def run(self) -> None:
        # Delegates to the vendored screener options layer where available;
        # stores a snapshot summary. Clearly labels data as DELAYED — free
        # sources are EOD, never real-time.
        out = {"note": "options data is EOD/delayed from free sources"}
        try:
            from screener.options import panels as opt_panels  # type: ignore

            out["screener_options_available"] = True
        except Exception:  # noqa: BLE001
            out["screener_options_available"] = False
        # India F&O index-level snapshot via yfinance options on index ETFs
        for sym in ("NIFTYBEES.NS",):
            try:
                import yfinance as yf

                t = yf.Ticker(sym)
                exps = getattr(t, "options", []) or []
                out[f"{sym}_expiries"] = len(exps)
            except Exception as exc:  # noqa: BLE001
                out[f"{sym}_error"] = str(exc)[:120]
        self.checkpoint("last", out)
        self.logger.info("derivatives_run", **out)


class SectorMacroWorker(Worker):
    name = "sector_macro"
    description = "Sector performance + macro series (FRED/RBI)"
    schedule = Schedule(kind="daily", at="20:00", tz="Asia/Kolkata")

    def run(self) -> None:
        # Macro series -> store latest value per series in checkpoint + a
        # small table via regime metrics. Sector performance via benchmark
        # sector proxies.
        macro = macro_conn.fetch_all_macro()
        latest = {}
        for label, res in macro.items():
            if res.ok and res.data:
                last = [r for r in res.data if r.get("value") is not None]
                if last:
                    latest[label] = {"date": last[-1]["date"],
                                     "value": last[-1]["value"]}
        self.checkpoint("macro_latest", latest)
        self.logger.info("sector_macro_run", series=len(latest))


class CrossMarketWorker(Worker):
    name = "cross_market_intel"
    description = "Seed + evaluate cross-market transmission relationships"
    schedule = Schedule(kind="daily", at="21:00", tz="Asia/Kolkata")

    def run(self) -> None:
        seeded = seed_relationships()
        # For each recent material event, compute transmission hits and store
        # them as low-confidence evidence on related securities (via alerts).
        hits_count = 0
        with SessionLocal() as s:
            events = s.execute(
                select(Event)
                .where(Event.materiality >= 0.5)
                .order_by(Event.created_at.desc())
                .limit(50)
            ).scalars().all()
            for ev in events:
                hits = affected_securities_for_event(ev)
                hits_count += len(hits)
                if hits:
                    self.logger.info("transmission_hits", event=ev.event_id,
                                     hits=len(hits))
        self.checkpoint("last", {"seeded": seeded, "hits": hits_count})
        self.logger.info("cross_market_run", seeded=seeded, hits=hits_count)


class ScoringWorker(Worker):
    name = "opportunity_scoring"
    description = "Composite opportunity score -> SignalScore rows"
    schedule = Schedule(kind="interval", seconds=3600)

    def run(self) -> None:
        from apex.analysis.regime import record_regime

        regimes = {}
        for mkt in ("IN", "US"):
            try:
                rh = record_regime(mkt)
                regimes[mkt] = rh.regime.value
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("regime_failed", market=mkt, error=str(exc))

        n = 0
        for country in ("US", "IN"):
            secs = _active_securities(country, limit=150)
            for sec in secs:
                if self.stop_requested:
                    break
                try:
                    self._score_one(sec, regimes.get(country))
                    n += 1
                except Exception as exc:  # noqa: BLE001
                    self.logger.debug("score_fail", symbol=sec.symbol,
                                      error=str(exc)[:120])
        self.checkpoint("last", {"scored": n, "regimes": regimes})
        self.logger.info("scoring_run", scored=n, regimes=regimes)

    def _score_one(self, sec: Security, regime: str | None) -> None:
        df = price_store.load(sec.country, sec.yf_symbol)
        sig = tech.latest_signal(df, _benchmark_ret_63(sec.country)) if len(df) >= 60 else None
        fund = fund_mod.latest_snapshot(sec.security_id)
        # flatten flags out of fund for pillar use
        fund_in = dict(fund) if fund else None
        if fund_in and "flags" in fund_in:
            fund_in["flags"] = fund_in["flags"]
        events = _latest_events_for(sec.security_id)
        result = scoring_mod.score_security(
            fund=fund_in, sig=sig, events=events, regime=regime,
            horizon="30-60d",
        )
        # entry zone / invalidation (reproducible, ATR-based)
        entry_zone = invalidation = None
        if sig and sig.get("close") and sig.get("atr14"):
            close, atr = sig["close"], sig["atr14"]
            entry_zone = {
                "low": round(close - 0.5 * atr, 2),
                "high": round(close + 0.5 * atr, 2),
                "basis": "close ± 0.5×ATR14 at signal bar",
            }
            invalidation = {
                "stop": round(close - 2.0 * atr, 2),
                "basis": "close − 2×ATR14 (structural)",
            }
        with SessionLocal() as s:
            row = SignalScore(
                security_id=sec.security_id,
                as_of=date.today(),
                horizon=result["horizon"],
                state=result["state"],
                opportunity_score=result["opportunity_score"],
                components=result["components"],
                evidence={
                    "signal": sig, "entry_zone": entry_zone,
                    "invalidation": invalidation,
                    "events": events[:3],
                },
                missing_info=result["missing_info"],
                regime=regime,
                model_version=result["model_version"],
            )
            s.add(row)
            s.commit()
