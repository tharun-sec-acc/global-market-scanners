"""Worker 19 — backtesting & prediction evaluation.

Two jobs:
1. Resolve due predictions (causal forward returns vs benchmark).
2. Weekly ledger metrics per market/segment/regime — the evidence base for
   deciding whether a model earns promotion (candidate -> shadow ->
   production). Uses the vendored screener engine for deeper strategy
   evaluation when invoked manually via CLI.
"""

from __future__ import annotations

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import ModelRegistry
from apex.predictions.ledger import ledger_metrics, resolve_due
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.backtest_eval")


class BacktestEvalWorker(Worker):
    name = "backtest_evaluation"
    description = "Resolve predictions + weekly ledger metrics"
    schedule = Schedule(kind="daily", at="18:00", tz="Asia/Kolkata")

    def run(self) -> None:
        res = resolve_due()
        metrics = {
            "all": ledger_metrics(),
            "IN": ledger_metrics("IN"),
            "US": ledger_metrics("US"),
        }
        # Register/update the baseline model's metrics row.
        with SessionLocal() as s:
            row = s.query(ModelRegistry).filter_by(
                name="baseline_composite_v1", version="baseline_v1"
            ).first()
            if row is None:
                row = ModelRegistry(
                    name="baseline_composite_v1", version="baseline_v1",
                    kind="baseline", status="production",
                )
                s.add(row)
            row.metrics = metrics
            s.commit()
        self.checkpoint("last", {"resolved": res, "metrics_keys": list(metrics)})
        self.logger.info("eval_run", resolved=res,
                         n_all=metrics["all"].get("n"))
