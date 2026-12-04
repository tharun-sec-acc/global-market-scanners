"""Ownership/dealing intelligence — snapshots, deal events, dedupe,
briefing 'what changed' section, intelligence API."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import pytest  # noqa: E402

from apex.connectors.base import ProviderResult  # noqa: E402
from apex.db import init_db  # noqa: E402
from apex.intelligence import ownership as ow  # noqa: E402
from apex.intelligence import briefing_intel as bi  # noqa: E402
from apex.models import (Event, EventSecurity, EventType,  # noqa: E402
                         OwnershipSnapshot)


@pytest.fixture(autouse=True)
def _db():
    init_db()
    from apex.db import SessionLocal
    from sqlalchemy import delete
    with SessionLocal() as s:
        for model in (EventSecurity, Event, OwnershipSnapshot):
            s.execute(delete(model))
        s.commit()
    yield


def _shp_result(rows):
    return ProviderResult(ok=True, source="test", data=rows,
                          retrieved_at=None)


SHP_ROWS = [
    {"symbol": "TST", "quarter_end": "30-Jun-2026", "promoter": 55.0,
     "public": 45.0, "employee_trust": None, "raw": {}},
    {"symbol": "TST", "quarter_end": "30-Sep-2026", "promoter": 58.5,
     "public": 41.5, "employee_trust": None, "raw": {}},
]


def test_parse_quarter_end():
    assert ow._parse_quarter_end("30-Sep-2026") == date(2026, 9, 30)
    assert ow._parse_quarter_end("2026-06-30") == date(2026, 6, 30)
    assert ow._parse_quarter_end("junk") is None


def test_record_shareholding_and_dedupe(monkeypatch):
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "shareholding_pattern",
                        lambda sym: _shp_result(SHP_ROWS))
    r1 = ow.record_shareholding("TST", market="IN")
    assert r1["snapshots"] == 2
    r2 = ow.record_shareholding("TST", market="IN")
    assert r2["snapshots"] == 0 and r2["skipped"] == 2


def test_ownership_change_event_emitted(monkeypatch):
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "shareholding_pattern",
                        lambda sym: _shp_result(SHP_ROWS))
    ow.record_shareholding("TST", market="IN")
    n = ow.ownership_change_events("TST", market="IN")
    assert n == 1  # promoter +3.5pp QoQ -> accumulation event
    # second run must not duplicate (same headline)
    assert ow.ownership_change_events("TST", market="IN") == 0


def test_no_event_below_materiality(monkeypatch):
    rows = [
        {"symbol": "TST2", "quarter_end": "30-Jun-2026", "promoter": 50.0,
         "public": 50.0, "raw": {}},
        {"symbol": "TST2", "quarter_end": "30-Sep-2026", "promoter": 50.4,
         "public": 49.6, "raw": {}},
    ]
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "shareholding_pattern",
                        lambda sym: _shp_result(rows))
    ow.record_shareholding("TST2", market="IN")
    assert ow.ownership_change_events("TST2", market="IN") == 0


def test_ingest_deals_dedupes(monkeypatch):
    deals = [{
        "Date": "03-DEC-2026", "Symbol": "DEALX", "Client Name": "FUND A",
        "Buy/Sell": "BUY", "Quantity Traded": 100000,
        "Trade Price / Wght. Avg. Price": 50.0, "Remarks": "-",
        "_kind": "bulk"}]
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "bulk_deals",
                        lambda limit=500: _shp_result(deals))
    monkeypatch.setattr(conn, "block_deals",
                        lambda limit=500: _shp_result([]))
    s1 = ow.ingest_deals(market="IN")
    assert s1["events"] == 1
    s2 = ow.ingest_deals(market="IN")
    assert s2["events"] == 0 and s2["skipped"] == 1


def test_intelligence_summary_groups_events():
    from apex.db import SessionLocal
    from apex.models import EventSecurity
    from datetime import datetime, timedelta
    now = datetime.utcnow()
    with SessionLocal() as s:
        for et in (EventType.BULK_DEAL, EventType.ORDER_WIN,
                   EventType.POLICY_CHANGE):
            s.add(Event(
                event_type=et, country="IN", headline=f"{et.value} test",
                materiality=0.5, confidence=0.9, direction="neutral",
                source_tier="official_disclosure",
                verification="officially_confirmed",
                published_at=now - timedelta(hours=1),
                event_date=now - timedelta(hours=1)))
        s.commit()
    out = bi.intelligence_summary(hours=48, market="IN")
    assert out["n_events"] >= 3
    assert "ownership_insider" in out["groups"]
    assert "orders_contracts" in out["groups"]
    assert "macro_policy" in out["groups"]


def test_intelligence_api_endpoints():
    from fastapi.testclient import TestClient
    from apex.api.main import app
    c = TestClient(app)
    for path in ("/api/intelligence/summary?market=IN",
                 "/api/intelligence/events?market=IN&limit=5",
                 "/api/intelligence/ownership/RELIANCE?market=IN",
                 "/api/intelligence/transactions/RELIANCE?market=IN",
                 "/api/intelligence/source-health"):
        r = c.get(path)
        assert r.status_code == 200, (path, r.status_code, r.text[:200])
