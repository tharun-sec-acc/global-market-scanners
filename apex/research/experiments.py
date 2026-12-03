"""Research experiment registry — every experiment is recorded, including
failures (spec Part 12D). Append-only JSONL at ``data/experiments.jsonl``.

An experiment record captures: hypothesis, dataset, code/model version,
parameters, number of variants tried (selection-bias context), evaluation
method, benchmark, costs, results, statistical uncertainty, conclusion.
Nothing is ever deleted — failed experiments are evidence too.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from apex.config import SETTINGS

PATH = SETTINGS.data_dir / "experiments.jsonl"


def record_experiment(
    *,
    hypothesis: str,
    subject: str,
    params: dict[str, Any],
    variants_tried: int = 1,
    method: str,
    benchmark: str = "",
    cost_assumptions: dict[str, Any] | None = None,
    results: dict[str, Any],
    uncertainty: dict[str, Any] | None = None,
    conclusion: str = "",
    gate: str = "RESEARCH_ONLY",
) -> dict[str, Any]:
    """Append an experiment record; returns it with its experiment_id."""
    rec = {
        "experiment_id": uuid.uuid4().hex[:16],
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hypothesis": hypothesis,
        "subject": subject,          # e.g. "backtest:mom_12_1 US"
        "params": params,
        "variants_tried": variants_tried,
        "method": method,
        "benchmark": benchmark,
        "cost_assumptions": cost_assumptions or {},
        "results": results,
        "uncertainty": uncertainty or {},
        "conclusion": conclusion,
        "gate": gate,
    }
    PATH.parent.mkdir(parents=True, exist_ok=True)
    with PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec


def list_experiments(limit: int = 100) -> list[dict[str, Any]]:
    if not PATH.exists():
        return []
    lines = PATH.read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines[-limit:]:
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return list(reversed(out))
