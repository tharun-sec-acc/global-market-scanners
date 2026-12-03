"""Bridge: run vendored `screener` screens and normalize results into APEX Signal rows.

This is the common signal interface (spec Phase 8): screener strategies emit
`apex.models.Signal` records so they share the same schema as APEX-native
signals — security_id, direction, value, confidence, observed_at vs available_at,
evidence, risk flags. No strategy logic is duplicated here; we shell out to the
screener CLI and adapt its CSV output.
"""
from __future__ import annotations

import csv
import io
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select

from ..db import SessionLocal
from ..models import Security, Signal

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCREENER_MODULE = "screener"

# map screener CSV columns we understand -> Signal fields (others land in evidence)
_CSV_VALUE_COLS = ("price", "close", "last", "score", "pct_change")


_MARKET_MAP = {"india": "IN", "in": "IN", "us": "US", "usa": "US"}


def _apex_market(market: str) -> str:
    return _MARKET_MAP.get(market.lower(), market.upper())


def _resolve_security(session, symbol: str, market: str) -> str | None:
    """Find security_id for a screener ticker.

    APEX stores US symbols bare ('AAPL') and India symbols as yfinance-style
    'RELIANCE.NS'/'.BO'; screener may emit either form.
    """
    apex_mkt = _apex_market(market)
    sym = symbol.strip().upper()
    # Screener emits "EXCHANGE:SYMBOL" (NASDAQ:AMZN, NSE:RELIANCE.NS)
    if ":" in sym:
        sym = sym.split(":", 1)[1]
    candidates = []
    if apex_mkt == "IN":
        base = sym.removesuffix(".NS").removesuffix(".BO")
        candidates = [sym, base + ".NS", base + ".BO", base]
    else:
        # APEX stores class shares as BRK-B; TradingView uses BRK.B
        candidates = [sym.replace(".", "-"), sym]
    for c in dict.fromkeys(candidates):
        sec = session.scalar(
            select(Security).where(
                Security.symbol == c,
                Security.country == apex_mkt,
            )
        )
        if sec:
            return sec.security_id
    return None


def run_screen(
    market: str,
    criteria: str,
    universe: str = "",
    limit: int = 50,
    timeout_s: int = 600,
) -> list[dict]:
    """Run `python -m screener screen` and return parsed CSV rows (list of dicts)."""
    screener_market = "india" if _apex_market(market) == "IN" else "us"
    cmd = [
        sys.executable, "-m", SCREENER_MODULE, "screen",
        "-m", screener_market,
        "-c", criteria,
        "-n", str(limit),
        "--csv",
    ]
    if universe:
        cmd += ["--universe", universe]
    logger.info("screener bridge: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True,
        timeout=timeout_s, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        logger.error("screener exited %s: %s", proc.returncode, proc.stderr[-2000:])
        return []
    out = proc.stdout.strip()
    # --csv writes CSV to stdout; agent-mode digest may precede it — find header row
    lines = out.splitlines()
    # real header is "ticker,name,description,close,..." — agent-mode warnings
    # precede it and may contain commas, so match the header shape, not "symbol"
    header_idx = next(
        (i for i, ln in enumerate(lines)
         if ln.lower().startswith(("ticker,", "symbol,"))),
        -1,
    )
    if header_idx < 0:
        logger.warning("no CSV header in screener output (%d lines)", len(lines))
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    return [dict(r) for r in reader]


def ingest_screen(market: str, criteria: str, universe: str = "", limit: int = 50) -> dict:
    """Run a screen and store each hit as a Signal row. Returns stats."""
    rows = run_screen(market, criteria, universe, limit)
    stored = skipped = 0
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with SessionLocal() as s:
        for row in rows:
            symbol = (row.get("symbol") or row.get("ticker") or "").strip()
            if not symbol:
                skipped += 1
                continue
            sec_id = _resolve_security(s, symbol, market)
            if not sec_id:
                skipped += 1
                continue
            value = None
            for col in _CSV_VALUE_COLS:
                raw = row.get(col)
                if raw not in (None, ""):
                    try:
                        value = float(str(raw).replace(",", "").replace("%", ""))
                        break
                    except ValueError:
                        continue
            # direction: bullish-ish criteria -> long; breakout/momentum -> long
            direction = "long" if criteria in {
                "ema", "breakout", "momentum_12_1", "near_52_high", "relative_strength",
            } else "neutral"
            evidence = {k: v for k, v in row.items() if k.lower() not in {"symbol", "ticker"}}
            # same-day dedupe: one signal per security+type+source per run-day
            today = now.date()
            exists = s.scalar(
                select(Signal.signal_id)
                .where(Signal.security_id == sec_id)
                .where(Signal.signal_type == f"screener:{criteria}")
                .where(Signal.source == f"screener:{_apex_market(market)}:{universe or 'all'}")
                .where(func.date(Signal.available_at) == today)
                .limit(1)
            )
            if exists:
                skipped += 1
                continue
            sig = Signal(
                security_id=sec_id,
                signal_type=f"screener:{criteria}",
                direction=direction,
                signal_value=value,
                confidence=None,  # screener emits ranks, not calibrated confidence
                time_horizon="",
                observed_at=now,   # screen reflects latest bars
                available_at=now,
                source=f"screener:{_apex_market(market)}:{universe or 'all'}",
                model_version="screener-cli",
                explanation=f"Matched {criteria} screen (universe={universe or 'all'}, limit={limit})",
                evidence=evidence,
                risk_flags=[],
            )
            s.add(sig)
            stored += 1
        s.commit()
    logger.info("screener bridge: stored=%d skipped=%d", stored, skipped)
    return {"market": market, "criteria": criteria, "rows": len(rows), "stored": stored, "skipped": skipped}
