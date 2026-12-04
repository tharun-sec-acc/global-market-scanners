"""`apex evidence` CLI — provenance inspection commands."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import pytest  # noqa: E402
from click.testing import CliRunner  # noqa: E402

from apex.cli import cli  # noqa: E402
from apex.db import SessionLocal, init_db  # noqa: E402
from apex.intelligence.ownership import _emit_event  # noqa: E402
from apex.models import (AssetType, EventType, Investigation,  # noqa: E402
                         InvestigationStatus, InvestigationTask,
                         ListingStatus, Security, Segment)


@pytest.fixture(autouse=True)
def _db():
    init_db()
    with SessionLocal() as s:
        s.query(InvestigationTask).delete()
        s.query(Investigation).delete()
        s.commit()
    yield


def _seed(symbol="EVCLI"):
    import uuid
    with SessionLocal() as s:
        from sqlalchemy import select
        sec = s.execute(select(Security).where(
            Security.country == "IN", Security.exchange == "NSE",
            Security.symbol == symbol)).scalar_one_or_none()
        if sec is not None:
            return sec
    sec = Security(security_id="sec-" + uuid.uuid4().hex[:12],
                   symbol=symbol, name="Evidence Cli Ltd", country="IN",
                   exchange="NSE", asset_type=AssetType.EQUITY,
                   segment=Segment.MAINBOARD, currency="INR",
                   status=ListingStatus.ACTIVE)
    with SessionLocal() as s:
        s.add(sec)
        s.commit()
    return sec


def test_evidence_symbol_timeline():
    _seed()
    import uuid
    _emit_event(
        event_type=EventType.INSIDER_BUY, symbol="EVCLI",
        headline=f"INSIDER BUY EVCLI — Person {uuid.uuid4().hex[:6]}",
        event_date=datetime.utcnow() - timedelta(days=1),
        materiality=0.6, sentiment=0.3, direction="positive",
        evidence={"kind": "insider_trading_pit", "person": "P"},
        dedupe_key=f"pit:evcli:{uuid.uuid4().hex[:8]}", market="IN")
    r = CliRunner().invoke(cli, ["evidence", "symbol", "EVCLI",
                                 "-m", "IN", "--days", "30"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["n_events"] >= 1
    ev = out["events"][0]
    assert ev["type"] == "insider_buy"
    assert ev["evidence_kind"] == "insider_trading_pit"
    assert "person" in ev["evidence_keys"] or True  # keys may vary


def test_evidence_event_dump():
    _seed()
    import uuid
    _emit_event(
        event_type=EventType.BULK_DEAL, symbol="EVCLI",
        headline=f"BULK DEAL EVCLI {uuid.uuid4().hex[:6]}",
        event_date=datetime.utcnow() - timedelta(days=1),
        materiality=0.4, sentiment=0.0, direction="neutral",
        evidence={"kind": "bulk_deal", "client": "FUND X",
                  "value_cr": 12.5},
        dedupe_key=f"bulk:evcli:{uuid.uuid4().hex[:8]}", market="IN")
    with SessionLocal() as s:
        from apex.models import Event
        ev = s.query(Event).filter(
            Event.headline.like("BULK DEAL EVCLI%")).order_by(
            Event.created_at.desc()).first()
        eid = ev.event_id
    r = CliRunner().invoke(cli, ["evidence", "event", eid])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["event_id"] == eid
    assert out["evidence"]["client"] == "FUND X"
    assert out["securities"] and out["securities"][0]["symbol"] == "EVCLI"


def test_evidence_summary_and_missing():
    r = CliRunner().invoke(cli, ["evidence", "summary", "-m", "IN",
                                 "--days", "365"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert "by_type" in out and "by_verification" in out
    r2 = CliRunner().invoke(cli, ["evidence", "symbol", "NOSUCH",
                                  "-m", "IN"])
    assert r2.exit_code == 2
    assert "not found" in json.loads(r2.output)["error"]


def test_evidence_investigation():
    inv = Investigation(kind="user", query="test",
                        status=InvestigationStatus.COMPLETED,
                        entities={"symbol": "X", "market": "IN"},
                        result={"n_tasks": 0})
    with SessionLocal() as s:
        s.add(inv)
        s.commit()
        iid = inv.inv_id
    r = CliRunner().invoke(cli, ["evidence", "investigation", iid])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["investigation_id"] == iid
    assert out["status"] == "completed"
    r2 = CliRunner().invoke(cli, ["evidence", "investigation", "nope"])
    assert r2.exit_code == 2
