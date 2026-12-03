"""Worker 18 — prediction worker.

Generates ledger predictions from the day's SignalScore rows. Baseline models
first (interpretable): a momentum-quality composite emits a probability that
the security beats its benchmark over the horizon. Complex models (logistic,
GBM) join only after the ledger proves incremental value — the spec's rule.

Prediction content (all point-in-time): features = score components + signal
snapshot; probability calibrated conservatively (shrunk toward 0.5).
"""

from __future__ import annotations

from datetime import date

from sqlalchemy import select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import Security, SignalScore
from apex.predictions.ledger import create_prediction
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.predictions")

# Only predict on actionable states to keep the ledger meaningful.
PREDICT_STATES = {"SETUP_FORMING", "CONFIRMED_SETUP", "WATCH"}
MAX_PER_RUN = 200


class PredictionWorker(Worker):
    name = "prediction_engine"
    description = "Emit point-in-time predictions into the ledger"
    schedule = Schedule(kind="daily", at="16:45", tz="Asia/Kolkata")

    def run(self) -> None:
        today = date.today()
        created = 0
        with SessionLocal() as s:
            rows = s.execute(
                select(SignalScore, Security)
                .join(Security, SignalScore.security_id == Security.security_id)
                .where(SignalScore.as_of == today)
                .where(SignalScore.state.in_(PREDICT_STATES))
                .order_by(SignalScore.opportunity_score.desc())
                .limit(MAX_PER_RUN)
            ).all()
            for score, sec in rows:
                if self.stop_requested:
                    break
                # Baseline probability: composite score -> probability of
                # beating benchmark, shrunk toward 0.5 (no overconfidence).
                comp = score.opportunity_score or 50.0
                raw_p = 0.5 + (comp - 50.0) / 100.0  # 0..1-ish
                prob = round(0.5 + (raw_p - 0.5) * 0.5, 4)  # shrink 50%
                expected = round((comp - 50.0) / 100.0 * 0.15, 4)  # ±15% band
                sig = (score.evidence or {}).get("signal") or {}
                create_prediction(
                    security_id=sec.security_id,
                    model_name="baseline_composite_v1",
                    horizon=score.horizon or "30-60d",
                    features={
                        "opportunity_score": comp,
                        "components": score.components,
                        "missing_info": score.missing_info,
                    },
                    signal=sig,
                    regime=score.regime,
                    expected_return=expected,
                    probability=prob,
                    uncertainty=round(abs(prob - 0.5) * 2, 4),
                    entry_assumptions=(score.evidence or {}).get("entry_zone"),
                    invalidation=(score.evidence or {}).get("invalidation"),
                    model_version="baseline_v1",
                    as_of=today,
                )
                created += 1
        self.checkpoint("last", {"created": created, "as_of": str(today)})
        self.logger.info("predictions_created", count=created)
