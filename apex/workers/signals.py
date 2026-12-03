"""Signal synthesis worker — emit APEX-native ``Signal`` rows.

Reads each security's latest ``SignalScore`` and converts strong pillars into
the common signal schema (``apex.models.Signal``), so screener screens and
APEX analytics share one table/API (spec Phase 8/11).

Emission rules (deliberately conservative — these are research signals, not
trade instructions):

- ``apex:opportunity_score`` when state is SETUP_FORMING or better
- ``apex:<pillar>`` for technical_setup / momentum / event_quality /
  growth / liquidity / quality pillars scoring >= PILLAR_THRESHOLD
- direction is "long" for bullish-tilted pillars; event_quality inherits the
  top event's direction when known
- confidence is the pillar score / 100 — a *score-derived ranking*, NOT a
  calibrated probability (documented in each row's explanation)

Same-day dedupe per (security, signal_type, source) keeps hourly rescoring
from stacking duplicates.
"""
from __future__ import annotations

from datetime import datetime, time
from typing import Any

from sqlalchemy import func, select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import Security, Signal, SignalScore
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.signals")

PILLAR_THRESHOLD = 70.0
MAX_PER_RUN = 400
SOURCE = "apex:score_v1"

# pillars worth emitting as standalone signals (higher = more bullish)
_EMIT_PILLARS = {
    "technical_setup": "apex:technical_setup",
    "momentum": "apex:momentum",
    "event_quality": "apex:event_quality",
    "growth": "apex:growth",
    "liquidity": "apex:liquidity",
    "quality": "apex:quality",
}
_STRONG_STATES = {"SETUP_FORMING", "CONFIRMED_SETUP"}


def _latest_scores(limit: int = MAX_PER_RUN) -> list[SignalScore]:
    """Latest SignalScore row per security (by created_at), bounded."""
    with SessionLocal() as s:
        rows = s.execute(
            select(SignalScore)
            .order_by(SignalScore.created_at.desc())
            .limit(limit * 3)
        ).scalars().all()
    seen: dict[str, SignalScore] = {}
    for r in rows:
        seen.setdefault(r.security_id, r)
        if len(seen) >= limit:
            break
    return list(seen.values())


def _already_emitted(s, sec_id: str, sig_type: str, today) -> bool:
    return s.scalar(
        select(Signal.signal_id)
        .where(Signal.security_id == sec_id)
        .where(Signal.signal_type == sig_type)
        .where(Signal.source == SOURCE)
        .where(func.date(Signal.available_at) == today)
        .limit(1)
    ) is not None


def synthesize_for_score(score: SignalScore, sec: Security | None = None) -> list[Signal]:
    """Pure-ish: build Signal objects for one score row (no DB writes)."""
    now = datetime.now().replace(tzinfo=None)
    observed = datetime.combine(score.as_of, time(23, 59)) if score.as_of else now
    components = score.components or {}
    evidence = score.evidence or {}
    state = score.state.value if hasattr(score.state, "value") else str(score.state)
    out: list[Signal] = []

    def emit(sig_type: str, value: float, direction: str,
             explanation: str, ev: dict[str, Any] | None = None,
             risk_flags: list[str] | None = None) -> None:
        out.append(Signal(
            security_id=score.security_id,
            signal_type=sig_type,
            direction=direction,
            signal_value=round(value, 2),
            confidence=round(min(value, 100.0) / 100.0, 3),
            time_horizon=score.horizon or "",
            observed_at=observed,
            available_at=now,
            source=SOURCE,
            model_version=score.model_version or "score_v1",
            explanation=(
                f"{explanation} [state={state}, "
                f"composite={score.opportunity_score}; confidence is a "
                f"pillar-score ranking, not a calibrated probability]"
            ),
            evidence=ev or {"components": components, "state": state,
                            "opportunity_score": score.opportunity_score},
            risk_flags=risk_flags or list(score.missing_info or []),
        ))

    if state in _STRONG_STATES:
        emit("apex:opportunity_score", score.opportunity_score, "long",
             f"Opportunity score {score.opportunity_score} -> {state}")

    for pillar, sig_type in _EMIT_PILLARS.items():
        val = components.get(pillar)
        if val is None or val < PILLAR_THRESHOLD:
            continue
        direction = "long"
        ev = {"components": {pillar: val}, "state": state,
              "opportunity_score": score.opportunity_score}
        if pillar == "event_quality":
            events = evidence.get("events") or []
            top = events[0] if events else {}
            direction = top.get("direction") or "neutral"
            ev["top_event"] = {k: top.get(k) for k in
                               ("event_type", "materiality", "confidence",
                                "direction", "headline") if k in top}
        emit(sig_type, val, direction,
             f"{pillar} pillar scored {val} (threshold {PILLAR_THRESHOLD})",
             ev=ev)
    return out


class SignalSynthesisWorker(Worker):
    name = "signal_synthesis"
    description = "Emit apex-native Signal rows from opportunity scores"
    schedule = Schedule(kind="interval", seconds=3600)

    def run(self) -> None:
        scores = _latest_scores()
        today = datetime.now().date()
        stored = skipped = 0
        with SessionLocal() as s:
            sec_ids = {sc.security_id for sc in scores}
            secs = {
                sec.security_id: sec
                for sec in s.execute(
                    select(Security).where(Security.security_id.in_(sec_ids))
                ).scalars()
            } if sec_ids else {}
            for sc in scores:
                if self.stop_requested:
                    break
                for sig in synthesize_for_score(sc, secs.get(sc.security_id)):
                    if _already_emitted(s, sig.security_id, sig.signal_type, today):
                        skipped += 1
                        continue
                    s.add(sig)
                    stored += 1
            s.commit()
        self.checkpoint("last", {"scores": len(scores), "signals": stored,
                                 "deduped": skipped})
        self.logger.info("signal_synthesis_run", scores=len(scores),
                         stored=stored, deduped=skipped)
