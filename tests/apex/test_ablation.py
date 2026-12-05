"""P2e event-context ablation — segmented accountability + verdict."""
from __future__ import annotations

import os
import uuid
from datetime import date, timedelta
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from apex.analysis import prices as price_store  # noqa: E402
from apex.db import SessionLocal, init_db  # noqa: E402
from apex.models import DirectionPrediction  # noqa: E402
from apex.research import ablation  # noqa: E402


@pytest.fixture(autouse=True)
def _db():
    init_db()
    with SessionLocal() as s:
        s.query(DirectionPrediction).delete()
        s.commit()
    yield


def _mk_pred(symbol, direction, as_of, ctx=None):
    with SessionLocal() as s:
        s.add(DirectionPrediction(
            pred_id="dp-" + uuid.uuid4().hex[:12],
            as_of_date=as_of, market="IN", symbol=symbol,
            horizon="5d", direction=direction,
            p_up=0.6 if direction == "UP" else 0.4,
            expected_return=0.02, regime="TREND_UP",
            evidence={"event_context": ctx} if ctx else {}))
        s.commit()


def _price(yf, ret, dates):
    close = 100.0 * (1 + ret) ** np.arange(len(dates))
    price_store.save("IN", yf, pd.DataFrame({
        "date": dates, "open": close, "high": close * 1.01,
        "low": close * 0.99, "close": close, "volume": 1000}))


def _ctx(n_types=1, usable=0):
    return {"n_recent": n_types,
            "recent_by_type": {f"t{i}": {"n": 2, "max_materiality": 0.5}
                               for i in range(n_types)},
            "measured": {f"t{i}": {"usable": i < usable}
                         for i in range(n_types)}}


def test_unit_helpers():
    assert ablation._direction_correct(
        {"direction": "UP", "realized_return": 0.01}) is True
    assert ablation._direction_correct(
        {"direction": "UP", "realized_return": -0.01}) is False
    assert ablation._direction_correct(
        {"direction": "ABSTAIN", "realized_return": 0.01}) is None
    seg = ablation._segment_stats([
        {"direction": "UP", "realized_return": 0.02,
         "excess_return": 0.01},
        {"direction": "DOWN", "realized_return": -0.01,
         "excess_return": -0.005},
        {"direction": "ABSTAIN", "realized_return": 0.0}])
    assert seg["n"] == 2 and seg["accuracy"] == 1.0
    assert ablation._ctx_summary(None)["has_events"] is False
    assert ablation._ctx_summary(_ctx(2, usable=1))[
        "usable_types"] == 1


def test_ablation_empty():
    out = ablation.run_event_ablation("IN", horizon="5d")
    assert out.get("error") or out["n_predictions"] == 0


def test_ablation_segments_and_verdict():
    """20 resolved preds: 10 with event context (rising → UP correct),
    10 quiet (falling → UP wrong). As_of ~12d ago so the 5d horizon
    (7 trading days) resolves inside _resolve_rows' freshness window."""
    as_of = date.today() - timedelta(days=12)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(),
                           periods=60)
    tag = uuid.uuid4().hex[:6]
    # with-events group: symbol drifts up, direction UP → correct
    for i in range(10):
        sym = f"ABL{tag}{i}.NS"
        _mk_pred(sym, "UP", as_of, ctx=_ctx(1, usable=0))
        _price(sym, 0.01, dates)
    # quiet group: symbol drifts down, direction UP → wrong
    for i in range(10):
        sym = f"ABQ{tag}{i}.NS"
        _mk_pred(sym, "UP", as_of)
        _price(sym, -0.01, dates)
    _price("^NSEI", 0.0, dates)

    out = ablation.run_event_ablation("IN", horizon="5d")
    assert out["n_predictions"] >= 20
    assert out["n_resolved"] >= 20
    seg = out["segments"]
    assert seg["with_events"]["n"] >= 10
    assert seg["with_events"]["accuracy"] == 1.0
    assert seg["quiet"]["n"] >= 10
    assert seg["quiet"]["accuracy"] == 0.0
    assert "verdict" in out and "note" in out
