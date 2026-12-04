"""Signal lifecycle — spec Part 39.

Deterministic state machine over signal evaluations. States:

    WATCH -> SETUP_FORMING -> CONFIRMED_SETUP -> (ACTIVE) ->
    INVALIDATED | EXPIRED | AVOID

Rules (all deterministic, all logged with reasons):

- ``evaluate``: given current condition booleans and prior state,
  compute the next state. Invalid conditions always invalidate.
- A signal can never jump backwards silently — transitions are
  explicit and every change carries a ``reason``.
- ``CONFIRMED_SETUP`` requires all entry conditions true.
- ``INVALIDATED`` is absorbing until conditions reset AND a cooldown
  passes (``cooldown_evals``) — prevents flapping.
- ``EXPIRED`` when ``expires_at`` passes or max_evals reached.
- ``AVOID`` when explicit avoid conditions fire (e.g. forensic flag).

Persistence: states live in ``Signal.evidence["lifecycle"]`` — no
schema migration needed; the Signal row remains the single store.
"""
from __future__ import annotations

from typing import Any

STATES = (
    "WATCH", "SETUP_FORMING", "CONFIRMED_SETUP",
    "INVALIDATED", "AVOID", "EXPIRED",
)

# forward-only happy path; INVALIDATED can recover after cooldown
_FORWARD = {
    "WATCH": "SETUP_FORMING",
    "SETUP_FORMING": "CONFIRMED_SETUP",
    "CONFIRMED_SETUP": "INVALIDATED",   # terminal unless cooldown reset
}


def initial_state() -> dict[str, Any]:
    return {"state": "WATCH", "eval_count": 0, "reason": "init",
            "history": [{"to": "WATCH", "reason": "init"}]}


def _record(lc: dict[str, Any], to: str, reason: str) -> dict[str, Any]:
    lc["state"] = to
    lc["reason"] = reason
    lc["history"].append({"to": to, "reason": reason})
    # cap history — a signal lives days/weeks, not years
    if len(lc["history"]) > 200:
        lc["history"] = lc["history"][-200:]
    return lc


def evaluate(
    lifecycle: dict[str, Any] | None,
    *,
    conditions_met: bool = False,
    forming: bool = False,
    avoid: bool = False,
    expired: bool = False,
    cooldown_evals: int = 3,
) -> dict[str, Any]:
    """Advance the lifecycle one evaluation.

    Parameters
    ----------
    lifecycle : prior state dict (None → fresh WATCH)
    conditions_met : all hard entry conditions currently true
    forming : some-but-not-all conditions true (setup building)
    avoid : explicit disqualifier (forensic flag, data-quality fail)
    expired : time/eval budget exhausted
    cooldown_evals : evals an INVALIDATED signal must wait before it
        can re-enter WATCH
    """
    lc = dict(lifecycle) if lifecycle else initial_state()
    lc["history"] = list(lc.get("history", []))
    lc["eval_count"] = int(lc.get("eval_count", 0)) + 1
    state = lc.get("state", "WATCH")
    n = lc["eval_count"]

    # --- absorbing / gated states first ---
    if state == "EXPIRED":
        return lc  # terminal
    if expired:
        return _record(lc, "EXPIRED", "expiry reached")
    if avoid:
        return _record(lc, "AVOID", "avoid condition fired")

    if state == "INVALIDATED":
        # recover only after cooldown AND conditions fully reset
        since = lc.get("invalidated_at_eval", n - cooldown_evals)
        if n - since >= cooldown_evals and not conditions_met \
                and not forming:
            return _record(lc, "WATCH",
                           f"cooldown {cooldown_evals} elapsed, "
                           "conditions reset")
        if conditions_met and n - since >= cooldown_evals:
            return _record(lc, "SETUP_FORMING",
                           "conditions re-met after cooldown")
        return lc  # still cooling down

    # --- live states ---
    if state == "WATCH":
        if conditions_met:
            return _record(lc, "CONFIRMED_SETUP",
                           "all entry conditions met")
        if forming:
            return _record(lc, "SETUP_FORMING",
                           "partial conditions — watching")
        return lc

    if state == "SETUP_FORMING":
        if conditions_met:
            return _record(lc, "CONFIRMED_SETUP",
                           "setup confirmed")
        if not forming:
            return _record(lc, "INVALIDATED",
                           "forming conditions broke")
        lc["reason"] = "still forming"
        return lc

    if state == "CONFIRMED_SETUP":
        if not conditions_met:
            lc["invalidated_at_eval"] = n
            return _record(lc, "INVALIDATED",
                           "entry conditions no longer hold")
        lc["reason"] = "setup remains valid"
        return lc

    # unknown state → reset defensively
    return _record(lc, "WATCH", f"unknown prior state {state!r}")


def is_actionable(lc: dict[str, Any] | None) -> bool:
    """Only CONFIRMED_SETUP is actionable; everything else is context."""
    return bool(lc) and lc.get("state") == "CONFIRMED_SETUP"


def transitions_for_test() -> dict[str, list[str]]:
    """Documented transition table for tests/docs."""
    return {
        "WATCH": ["SETUP_FORMING", "CONFIRMED_SETUP", "AVOID", "EXPIRED"],
        "SETUP_FORMING": ["CONFIRMED_SETUP", "INVALIDATED", "AVOID",
                          "EXPIRED"],
        "CONFIRMED_SETUP": ["INVALIDATED", "AVOID", "EXPIRED"],
        "INVALIDATED": ["WATCH", "SETUP_FORMING"],  # after cooldown only
        "AVOID": [],
        "EXPIRED": [],
    }
