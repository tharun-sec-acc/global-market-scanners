"""Validation gates — the only allowed lifecycle states for strategies,
models and hypotheses (spec Part 7).

A historical pass is NOT proof of future profitability; gates move forward
only on evidence, and DEGRADED/RETIRED exist so failures stay visible.
"""
from __future__ import annotations

# Ordered roughly by evidence strength; INCONCLUSIVE/INSUFFICIENT_DATA are
# absorbing until more data arrives — they are honest outcomes, not failures.
VALIDATION_GATES: tuple[str, ...] = (
    "REJECTED",
    "INSUFFICIENT_DATA",
    "INCONCLUSIVE",
    "RESEARCH_ONLY",
    "PASSED_HISTORICAL_VALIDATION",
    "PASSED_OUT_OF_SAMPLE_VALIDATION",
    "PAPER_MONITORING",
    "DEGRADED",
    "RETIRED",
)

# Gates that require recorded evidence before use
EVIDENCE_REQUIRED = {
    "PASSED_HISTORICAL_VALIDATION",
    "PASSED_OUT_OF_SAMPLE_VALIDATION",
    "PAPER_MONITORING",
}


def is_valid_gate(gate: str) -> bool:
    return gate in VALIDATION_GATES


def promote(current: str, target: str, *, evidence: dict | None = None) -> str:
    """Gate transition helper — refuses evidence-gated promotions without
    evidence and never silently resurrects REJECTED/RETIRED."""
    if not is_valid_gate(target):
        raise ValueError(f"unknown gate {target!r}")
    if target in EVIDENCE_REQUIRED and not evidence:
        raise ValueError(f"{target} requires evidence dict")
    if current in {"REJECTED", "RETIRED"} and target not in {"RETIRED"}:
        # re-opening a rejected idea is allowed only as RESEARCH_ONLY
        return "RESEARCH_ONLY" if target == "RESEARCH_ONLY" else current
    return target
