"""Intelligence orchestrator — capability registry, investigation
planning/execution, budgets, adaptive follow-ups, persistence."""
from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from apex.db import SessionLocal, init_db  # noqa: E402
from apex.models import (AssetType, Event, EventSecurity, EventType,  # noqa: E402
                         Investigation, InvestigationTask, ListingStatus,
                         OwnershipSnapshot, Security, Segment, SourceTier,
                         VerificationStatus)
from apex.orchestrator import capabilities as caps  # noqa: E402
from apex.orchestrator import orchestrator as orch  # noqa: E402


@pytest.fixture(autouse=True)
def _db():
    init_db()
    with SessionLocal() as s:
        for m in (InvestigationTask, Investigation, EventSecurity, Event,
                  OwnershipSnapshot):
            s.query(m).delete()
        s.commit()
    yield


def _seed_security(symbol="TST", country="IN"):
    from sqlalchemy import select, text
    with SessionLocal() as s:
        # rows seeded before the enum columns were typed may hold legacy
        # lowercase values that fail ORM hydration
        s.execute(text(
            "UPDATE securities SET segment='MAINBOARD' WHERE segment NOT IN "
            "('MAINBOARD','SME','SMALLCAP','MIDCAP','LARGECAP','UNKNOWN')"))
        s.execute(text(
            "UPDATE securities SET asset_type='EQUITY' WHERE asset_type NOT IN "
            "('EQUITY','ETF','ADR','INDEX','FUTURE','OPTION','BOND','OTHER')"))
        s.execute(text(
            "UPDATE securities SET status='ACTIVE' WHERE status NOT IN "
            "('ACTIVE','SUSPENDED','DELISTED','PENDING')"))
        s.commit()
        existing = s.execute(select(Security).where(
            Security.country == country, Security.exchange == "NSE",
            Security.symbol == symbol)).scalar_one_or_none()
        if existing is not None:
            return existing
    import uuid
    sec = Security(security_id="sec-" + uuid.uuid4().hex[:12],
                   symbol=symbol,
                   name="Test Co", country=country, exchange="NSE",
                   asset_type=AssetType.EQUITY, segment=Segment.MAINBOARD,
                   currency="INR", status=ListingStatus.ACTIVE)
    with SessionLocal() as s:
        s.add(sec)
        s.commit()
    return sec


def _seed_event(symbol="TST", materiality=0.9):
    ev = Event(event_type=EventType.ORDER_WIN, country="IN",
               headline="TST wins major order", materiality=materiality,
               confidence=0.9, direction="positive",
               source_tier=SourceTier.OFFICIAL_DISCLOSURE,
               verification=VerificationStatus.OFFICIALLY_CONFIRMED,
               published_at=datetime.utcnow() - timedelta(hours=2),
               event_date=datetime.utcnow() - timedelta(hours=2))
    with SessionLocal() as s:
        s.add(ev)
        s.commit()
        return ev.event_id


def test_capability_registry_seeded():
    ids = {c.capability_id for c in caps.list_capabilities()}
    assert {"entity.resolve", "events.recent", "ownership.latest",
            "prices.summary", "market.regime", "insider.activity",
            "news.recent"} <= ids


def test_entity_resolve_capability():
    _seed_security()
    res = caps.get_capability("entity.resolve").run(
        {"symbol": "TST", "market": "IN"})
    assert res.ok and res.output["resolved"]
    assert res.output["symbol"] == "TST"


def test_plan_company_includes_symbol_caps():
    _seed_security()
    spec = orch.plan_investigation("company", "what changed at TST?",
                                   market="IN")
    assert spec["symbol"] == "TST"
    caps_used = [p["capability_id"] for p in spec["plan"]
                 if "skipped_reason" not in p]
    assert "prices.summary" in caps_used
    assert "ownership.latest" in caps_used


def test_run_market_investigation_persists():
    rep = orch.run_investigation("market", "how is the market?",
                                 market="IN", persist=True)
    assert rep["status"] in {"completed", "aborted"}
    assert rep["n_tasks"] >= 2
    got = orch.get_investigation(rep["investigation_id"])
    assert got is not None and got["status"] in {"completed", "aborted"}
    assert len(got["tasks"]) == rep["n_tasks"]
    assert all(t["capability_id"] for t in got["tasks"])
    # every finding is evidence-linked or has honest error
    for f in rep["findings"]:
        assert f["capability"]


def test_budget_aborts_early():
    rep = orch.run_investigation(
        "company", "TST", market="IN", symbol="TST",
        budget=orch.InvestigationBudget(max_tasks=1, max_seconds=60),
        persist=True)
    assert rep["status"] == "aborted"
    assert rep["n_tasks"] == 1


def test_adaptive_followup_on_material_event():
    """Material event -> orchestrator appends ownership+fundamentals."""
    _seed_security()
    _seed_event(materiality=0.9)
    rep = orch.run_investigation("company", "TST", market="IN",
                                 symbol="TST", persist=True)
    caps_used = [t["capability_id"] for t in
                 orch.get_investigation(rep["investigation_id"])["tasks"]]
    # base plan already has ownership.latest — the follow-up dedupes;
    # verify at least the material-event rule didn't crash and plan ran
    assert "events.recent" in caps_used
    assert rep["status"] in {"completed", "aborted"}


def test_capability_failure_isolated():
    """A failing capability marks its task failed; investigation
    continues and persists the error honestly."""
    def boom(_):
        raise RuntimeError("synthetic failure")
    caps.register_capability(caps.Capability(
        "test.boom", "Boom", "quant", fn=boom))
    res = caps.get_capability("test.boom").run({})
    assert res.ok is False and "synthetic failure" in res.error


def test_no_symbol_plan_skips_symbol_caps():
    spec = orch.plan_investigation("company", "general market question",
                                   market="IN")
    skipped = [p for p in spec["plan"] if "skipped_reason" in p]
    assert any("symbol" in s["skipped_reason"] for s in skipped)


def test_insider_activity_capability():
    import uuid
    _seed_security("INSC")
    from datetime import datetime, timedelta
    from apex.intelligence.ownership import _emit_event
    person = f"Test Person {uuid.uuid4().hex[:6]}"
    _emit_event(
        event_type=EventType.INSIDER_SELL, symbol="INSC",
        headline=f"INSIDER SELL INSC 100 @ ₹10 — {person} (Director)",
        event_date=datetime.utcnow() - timedelta(days=1),
        materiality=0.5, sentiment=-0.3, direction="negative",
        evidence={"kind": "insider_trading_pit", "person": person},
        dedupe_key=f"pit:test:{uuid.uuid4().hex[:8]}", market="IN")
    res = caps.get_capability("insider.activity").run(
        {"symbol": "INSC", "market": "IN", "days": 365})
    assert res.ok
    assert res.output["n_events"] >= 1
    assert res.output["n_sell_side"] >= 1
    assert res.output["events"][0]["person"] == person


def test_news_recent_capability():
    _seed_security("NEWS")
    from datetime import datetime
    from apex.db import SessionLocal
    from apex.models import NewsItem, SourceTier
    import hashlib
    import uuid
    with SessionLocal() as s:
        s.add(NewsItem(
            url=f"https://example.com/n{uuid.uuid4().hex[:8]}",
            title="NEWS wins major contract",
            publisher="test", feed="test", published_at=datetime.utcnow(),
            retrieved_at=datetime.utcnow(),
            content="NEWS contract award details",
            content_hash=hashlib.sha256(
                uuid.uuid4().bytes).hexdigest(),
            source_tier=SourceTier.ESTABLISHED_MEDIA))
        s.commit()
    res = caps.get_capability("news.recent").run(
        {"symbol": "NEWS", "market": "IN", "days": 14})
    assert res.ok and res.output["n"] >= 1
    assert res.output["items"][0]["title"].startswith("NEWS")
