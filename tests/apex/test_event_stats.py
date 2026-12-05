"""Event-type outcome statistics — measured post-event returns."""
from __future__ import annotations

import os
import uuid
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from apex.analysis import prices as price_store  # noqa: E402
from apex.db import SessionLocal, init_db  # noqa: E402
from apex.intelligence import event_stats as es  # noqa: E402
from apex.models import (Event, EventSecurity, EventType, EventTypeStats,  # noqa: E402
                         Security, SourceTier)


@pytest.fixture(autouse=True)
def _db():
    init_db()
    with SessionLocal() as s:
        for m in (EventSecurity, Event, EventTypeStats):
            s.query(m).delete()
        s.commit()
    yield


def _seed_security(symbol, yf):
    """Returns the security_id (detached-safe)."""
    from sqlalchemy import select
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(
            Security.country == "IN", Security.exchange == "NSE",
            Security.symbol == symbol)).scalar_one_or_none()
        if sec is None:
            from apex.models import AssetType, ListingStatus, Segment
            sec = Security(
                security_id="sec-" + uuid.uuid4().hex[:12],
                symbol=symbol, name=f"{symbol} Ltd", country="IN",
                exchange="NSE", asset_type=AssetType.EQUITY,
                segment=Segment.MAINBOARD, currency="INR",
                status=ListingStatus.ACTIVE,
                provider_refs={"yfinance": yf})
            s.add(sec)
            s.commit()
            return sec.security_id
        return sec.security_id


def _mk_event(security_id, etype, when, mat=0.8):
    with SessionLocal() as s:
        ev = Event(event_id="ev-" + uuid.uuid4().hex[:12],
                   event_type=etype, country="IN",
                   headline=f"test event {uuid.uuid4().hex[:6]}",
                   published_at=when, materiality=mat,
                   direction="positive",
                   source_tier=SourceTier.OFFICIAL_DISCLOSURE)
        s.add(ev)
        s.flush()
        s.add(EventSecurity(event_id=ev.event_id,
                            security_id=security_id))
        s.commit()


def _price_series(dates, daily_ret, start=100.0):
    close = start * (1 + daily_ret) ** np.arange(len(dates))
    return pd.DataFrame({
        "date": dates, "open": close, "high": close * 1.01,
        "low": close * 0.99, "close": close,
        "volume": 1000})


def _setup_prices(yf, sec_ret=0.01, bench_ret=0.0, n=160):
    """Security drifting +1%/day, flat benchmark → positive CAR."""
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(),
                           periods=n)
    price_store.save("IN", yf, _price_series(dates, sec_ret))
    price_store.save("IN", "^NSEI",
                     _price_series(dates, bench_ret, start=20000.0))
    return dates


def test_compute_stats_positive_drift():
    sid = _seed_security("EVS", "EVS.NS")
    dates = _setup_prices("EVS.NS")
    # 4 insider buys spaced > horizon apart, all in-sample
    for d in (dates[100], dates[115], dates[130], dates[145]):
        _mk_event(sid, EventType.INSIDER_BUY,
                  pd.Timestamp(d).to_pydatetime())
    out = es.compute_market_stats("IN", horizon_days=5,
                                  lookback_days=365, min_n=3)
    assert out["types"] == 1
    with SessionLocal() as s:
        row = s.query(EventTypeStats).filter_by(
            market="IN", event_type="insider_buy").one()
        assert row.n_evaluated == 4
        assert row.usable is True
        # +1%/day vs flat bench over 5 post days ≈ +5% CAR
        assert row.mean_car_post == pytest.approx(0.05, abs=0.01)
        assert row.hit_rate == pytest.approx(1.0)
        assert row.t_stat is not None and row.t_stat > 0


def test_thin_sample_persisted_but_unusable():
    sid = _seed_security("THN", "THN.NS")
    dates = _setup_prices("THN.NS")
    _mk_event(sid, EventType.INSIDER_SELL,
              pd.Timestamp(dates[120]).to_pydatetime())
    es.compute_market_stats("IN", horizon_days=5,
                            lookback_days=365, min_n=15)
    with SessionLocal() as s:
        row = s.query(EventTypeStats).filter_by(
            market="IN", event_type="insider_sell").one()
        assert row.n_evaluated == 1 and row.usable is False
    # latest_stats surfaces it honestly
    st = es.latest_stats("IN", horizon_days=5, lookback_days=365)
    assert st["n_usable"] == 0 and st["n_types"] == 1


def test_symbol_event_context_and_decide_evidence():
    sid = _seed_security("CTX", "CTX.NS")
    dates = _setup_prices("CTX.NS")
    # recent enough to land inside recent_days=30 (~15 bdays ≈ 21 days)
    _mk_event(sid, EventType.PROMOTER_SELL,
              pd.Timestamp(dates[-15]).to_pydatetime(), mat=0.9)
    # production params: horizon=10, lookback=270 (worker defaults)
    es.compute_market_stats("IN", horizon_days=10,
                            lookback_days=270, min_n=1)
    ctx = es.symbol_event_context("IN", "CTX", recent_days=30,
                                  horizon_days=10, lookback_days=270)
    assert ctx["n_recent"] == 1
    assert "promoter_sell" in ctx["recent"]
    assert "promoter_sell" in ctx["measured"]

    from apex.research import decisions as dec
    slim = dec._event_context("IN", "CTX")
    assert slim is not None and slim["n_recent"] == 1
    assert slim["recent_by_type"]["promoter_sell"]["n"] == 1

    row = dec._decide_one(
        "CTX", "IN", "20d", p_out=0.7,
        band={"q05": -0.05, "q25": -0.01, "median": 0.02,
              "q75": 0.05, "q95": 0.10},
        cfg=dec.DirectionConfig(), regime="test",
        fitted={"oof_metrics": {"auc": 0.6}},
        member_scores={"p_m1": 0.7}, members=["m1"],
        event_ctx=slim)
    assert row["event_context"] == slim
    assert row["evidence"]["events"] == slim
    assert row["direction"] in ("UP", "DOWN", "NEUTRAL", "ABSTAIN")


def test_no_coverage_events_skipped():
    """Events too close to the last bar can't evaluate post window."""
    sid = _seed_security("EDGE", "EDGE.NS")
    dates = _setup_prices("EDGE.NS", n=80)
    # event on the very last bar → zero post days
    _mk_event(sid, EventType.INSIDER_BUY,
              pd.Timestamp(dates[-1]).to_pydatetime())
    es.compute_market_stats("IN", horizon_days=5,
                            lookback_days=365, min_n=1)
    with SessionLocal() as s:
        row = s.query(EventTypeStats).filter_by(
            market="IN", event_type="insider_buy").one()
        assert row.n_events == 1 and row.n_evaluated == 0
        assert row.usable is False


def test_events_measured_capability():
    from apex.orchestrator import capabilities as caps
    sid = _seed_security("CAP", "CAP.NS")
    dates = _setup_prices("CAP.NS")
    _mk_event(sid, EventType.INSIDER_BUY,
              pd.Timestamp(dates[-15]).to_pydatetime())
    es.compute_market_stats("IN", horizon_days=10,
                            lookback_days=270, min_n=1)
    cap = caps.get_capability("events.measured")
    assert cap is not None
    res = cap.run({"symbol": "CAP", "market": "IN"})
    assert res.ok
    assert res.output["n_recent"] == 1
    assert "insider_buy" in res.output["measured_for_symbol"]
    assert "insider_buy" in res.output["market_usable_types"]
    res2 = cap.run({})
    assert not res2.ok and "symbol required" in res2.error


def test_cli_event_stats_and_investigate():
    from click.testing import CliRunner
    from apex.cli import cli

    r = CliRunner().invoke(cli, ["event-stats", "-m", "IN",
                                 "--horizon", "10", "--lookback", "270"])
    assert r.exit_code == 0, r.output
    import json as _json
    out = _json.loads(r.output)
    assert out["market"] == "IN" and "stats" in out

    # unresolvable symbol → symbol-needing steps skip, plan still runs
    r2 = CliRunner().invoke(
        cli, ["investigate", "ZZZNOSUCHSYM", "-k", "user", "-m", "IN",
              "--max-seconds", "30", "--json"])
    assert r2.exit_code == 0, r2.output
    inv = _json.loads(r2.output)
    assert inv["kind"] == "user" and "findings" in inv
    assert inv["entities"]["symbol"] is None


def test_dashboard_and_api_surfaces():
    """Dashboard HTML exposes intelligence sections; API endpoints 200."""
    from fastapi.testclient import TestClient
    from apex.api.main import app, _DASHBOARD_HTML

    for marker in ("intel", "insider", "evstats", "invtable",
                   "invdetail", "caps", "irsrc", "runInv", "viewInv",
                   "refreshInvTable", "loadIntel"):
        assert marker in _DASHBOARD_HTML

    c = TestClient(app)
    for path in ("/api/intelligence/summary?hours=48",
                 "/api/intelligence/insider/summary?days=7&market=IN",
                 "/api/intelligence/event-stats?market=IN",
                 "/api/intelligence/ir-sources",
                 "/api/capabilities",
                 "/api/investigations?limit=5"):
        r = c.get(path)
        assert r.status_code == 200, (path, r.status_code, r.text[:200])
    # dashboard route serves the HTML shell
    r = c.get("/")
    assert r.status_code == 200 and "APEX" in r.text
    # investigation round-trip: unresolvable symbol → fast honest run
    r2 = c.post("/api/investigations", json={
        "query": "ZZZNOSUCH", "kind": "user", "market": "IN"})
    assert r2.status_code == 200, r2.text[:300]
    inv = r2.json()
    assert inv["status"] in ("completed", "aborted", "failed")
    iid = inv["investigation_id"]
    r3 = c.get(f"/api/investigations/{iid}")
    assert r3.status_code == 200 and r3.json()["investigation_id"] == iid
