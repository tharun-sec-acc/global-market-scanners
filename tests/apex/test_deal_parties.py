"""Deal-counterparty classification + tender ingest."""
from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import pytest  # noqa: E402

from apex.db import SessionLocal, init_db  # noqa: E402
from apex.intelligence import deal_parties as dp  # noqa: E402
from apex.models import (Event, EventSecurity, EventType,  # noqa: E402
                         GovernmentContract, Security)


@pytest.fixture(autouse=True)
def _db():
    init_db()
    from sqlalchemy import delete
    with SessionLocal() as s:
        s.execute(delete(EventSecurity))
        s.execute(delete(Event).where(
            Event.event_type.in_([EventType.BULK_DEAL,
                                  EventType.BLOCK_DEAL,
                                  EventType.GOVERNMENT_TENDER])))
        s.query(GovernmentContract).delete()
        s.commit()
    yield


def _seed_sec(symbol="DPTCO", name="DPTCO"):
    import uuid
    from sqlalchemy import select
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(
            Security.country == "IN", Security.exchange == "NSE",
            Security.symbol == symbol)).scalar_one_or_none()
        if sec is not None:
            return sec.security_id
        sec = Security(security_id="sec-" + uuid.uuid4().hex[:12],
                       symbol=symbol, name=name, country="IN",
                       exchange="NSE")
        s.add(sec)
        s.commit()
        return sec.security_id


def test_classify_institutional_buckets():
    cases = [
        ("Goldman Sachs", "fii"),
        ("MORGAN STANLEY ASIA", "fii"),
        ("Retail Investors", "retail"),
        ("HNI Individuals", "hni"),
        ("ICICI Prudential Mutual Fund", "mutual_fund"),
        ("Kotak Neo", "broker"),
        ("HDFC Bank Ltd", "dii"),
        ("State Bank of India", "dii"),
        ("DII (Domestic Institutional Investors)", "dii"),
        ("FIIs (Foreign Institutional Investors)", "fii"),
        ("Ministry of Defence", "government"),
    ]
    for client, want in cases:
        got = dp.classify_client(client, market="IN")["client_class"]
        assert got == want, (client, got)


def test_classify_persons_and_institutions():
    assert dp.classify_client("MANOJ AGARWAL",
                              market="IN")["client_class"] == "person"
    assert dp.classify_client("CHANDRAMOGAN R G",
                              market="IN")["client_class"] == "person"
    assert dp.classify_client("VIKRAM M DOSHI (HUF)",
                              market="IN")["client_class"] == "person"
    assert dp.classify_client("QE SECURITIES LLP",
                              market="IN")["client_class"] == "institution"
    # all-caps company names must NOT become persons
    assert dp.classify_client("TATA MOTORS",
                              market="IN")["client_class"] != "person"
    assert dp.classify_client("STATE BANK OF INDIA",
                              market="IN")["client_class"] == "dii"


def test_classify_promoter_and_empty():
    sid = _seed_sec("DPTCO", "DPTCO")
    r = dp.classify_client("DPTCO", symbol="DPTCO", market="IN")
    # symbol-name match -> promoter only when client mentions the
    # company; bare 'Promoter' label also resolves
    r2 = dp.classify_client("Promoter", symbol="DPTCO", market="IN")
    assert r2["client_class"] == "promoter"
    assert dp.classify_client("", market="IN")["client_class"] == "unknown"
    assert dp.classify_client("   ", market="IN")["client_class"] == \
        "unknown"


def test_enrich_and_backfill_deal_event():
    from datetime import datetime
    sid = _seed_sec("DPTCO", "DPTCO")
    with SessionLocal() as s:
        sec = s.get(Security, sid)
        ev = Event(event_type=EventType.BULK_DEAL, country="IN",
                   headline="BULK DEAL DPTCO BUY 1,000 @ 10.00 "
                            "(0.1 Cr) — Goldman Sachs",
                   event_date=datetime.utcnow(),
                   published_at=datetime.utcnow(),
                   materiality=0.4, direction="neutral",
                   evidence={"kind": "bulk_deal",
                             "client": "Goldman Sachs"})
        s.add(ev)
        s.flush()
        s.add(EventSecurity(event_id=ev.event_id,
                            security_id=sid))
        s.commit()
        eid = ev.event_id
    out = dp.backfill_deal_clients(market="IN", days=30)
    assert out["patched"] >= 1
    with SessionLocal() as s:
        ev = s.get(Event, eid)
        assert ev.evidence["client_class"] == "fii"
        # idempotent — second run patches nothing new for this row
        assert dp.enrich_deal_event(ev) is False


def test_parse_award_text_layouts():
    from apex.connectors.tenders import parse_award_text
    # current layout: inline bidder + 'Signed Contract price'
    txt = ("Awarded Bidder(s): SUBHASH NEGI GOVT CONTRACTOR "
           "(1150036) Shimla Country: India Bid Price at Opening "
           "INR 6405507.00 Evaluated Bid Price INR 6405507.00 "
           "Signed Contract price INR 6405507.00")
    p = parse_award_text(txt)
    assert p["bidders"] and "SUBHASH NEGI" in p["bidders"][0]
    assert "(1150036)" not in p["bidders"][0]
    assert p["price"] == 6405507.0 and p["currency"] == "INR"
    # older layout: 'Name: X Address: ...'
    txt2 = ("Awarded Consultant(s)/Firm: Name: Crown Agents (India) "
            "Pvt. Ltd Address: New Delhi, India Technical Score: 87 "
            "Contract Price: INR 300,000.00")
    p2 = parse_award_text(txt2)
    assert any("Crown Agents" in b for b in p2["bidders"])
    assert p2["price"] == 300000.0


def test_ingest_worldbank_tenders(monkeypatch):
    from apex.connectors import tenders as tc
    from apex.connectors.base import ProviderResult
    from apex.intelligence import tenders as ti

    today = date.today().isoformat()
    fake = [{
        "notice_id": "OPTEST1", "notice_type": "Contract Award",
        "noticedate": today, "notice_status": "Published",
        "project_name": "Test WB Project", "country": "India",
        "bid_reference_no": "RFP/1", "bid_description": "Supply of X",
        "procurement_method": "ICB",
        "bidders": ["TATA MOTORS"], "price": 1000000.0,
        "currency": "INR",
        "detail_url": "https://example.test/OPTEST1",
        "raw_text": "",
    }]
    monkeypatch.setattr(tc, "worldbank_procnotices",
                        lambda **kw: ProviderResult(
                            ok=True, source="test", data=fake,
                            retrieved_at=None))
    out = ti.ingest_worldbank_tenders(country="India", market="IN",
                                      days=30)
    assert out["new"] == 1
    with SessionLocal() as s:
        c = s.query(GovernmentContract).filter_by(
            source_url="https://example.test/OPTEST1").one()
        assert c.value == 1000000.0 and c.currency == "INR"
        assert c.awarded_on == date.today()
    # second ingest dedupes on source_url
    out2 = ti.ingest_worldbank_tenders(country="India", market="IN",
                                       days=30)
    assert out2["dup"] == 1 and out2["new"] == 0
