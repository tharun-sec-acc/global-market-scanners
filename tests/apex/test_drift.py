"""Tests for §9 drift detection over direction_evals history."""
from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

from apex.research import drift as drift_mod  # noqa: E402

HOR = "drifttest"  # isolated horizon — no other test uses it


def _seed_evals(acc_baseline=0.70, acc_recent=0.45, n_base=10,
                n_recent=3, ic_base=0.08, ic_recent=0.02):
    """Insert DirectionEval rows: good baseline, degraded recent."""
    from apex.db import SessionLocal, init_db
    from apex.models import DirectionEval

    init_db()
    today = date.today()
    with SessionLocal() as s:
        # clear any prior rows for this test horizon
        for r in s.query(DirectionEval).filter_by(
                market="US", horizon=HOR).all():
            s.delete(r)
        s.commit()
        # baseline: oldest → newest ordering by as_of_date
        for i in range(n_base + n_recent):
            is_recent = i >= n_base
            acc = acc_recent if is_recent else acc_baseline
            m = {
                "n_decided": 40, "n_abstain": 10,
                "directional_accuracy": acc,
                "calibration": {"mean_p_up": 0.6,
                                "realized_pos_rate": acc,
                                "gap": abs(0.6 - acc)},
                "rank_ic_p_up": ic_base if not is_recent else ic_recent,
            }
            s.add(DirectionEval(
                as_of_date=today - timedelta(days=(n_base + n_recent - i) * 30),
                market="US", horizon=HOR, n_predictions=50,
                n_resolved=50, metrics=m))
        s.commit()


def test_drift_insufficient_history():
    _seed_evals(n_base=1, n_recent=1)
    out = drift_mod.drift_report("US", HOR, recent_windows=3,
                                 baseline_windows=10)
    assert out["status"] == "insufficient_history"


def test_drift_flags_accuracy_drop():
    _seed_evals()
    out = drift_mod.drift_report("US", HOR, recent_windows=3,
                                 baseline_windows=10)
    assert out["status"] == "ok"
    assert out["drifted"] is True
    types = {f["type"] for f in out["flags"]}
    assert "accuracy_drift" in types
    # calibration gap also widened (0.6-0.45=0.15 vs 0.1 baseline... check)
    assert out["recent_window"]["accuracy"] == 0.45
    assert out["baseline_window"]["accuracy"] == 0.70


def test_drift_clean_when_stable():
    _seed_evals(acc_baseline=0.65, acc_recent=0.66,
                ic_base=0.08, ic_recent=0.08)
    out = drift_mod.drift_report("US", HOR, recent_windows=3,
                                 baseline_windows=10)
    assert out["status"] == "ok"
    assert out["drifted"] is False
    assert out["flags"] == []


def test_drift_market_normalization():
    out = drift_mod.drift_report("india", HOR)
    assert out["market"] == "IN"
