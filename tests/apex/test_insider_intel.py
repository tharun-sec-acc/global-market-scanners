"""Insider-trading (PIT Reg-7) & promoter-pledge intelligence."""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import pytest  # noqa: E402

from apex.connectors.base import ProviderResult  # noqa: E402
from apex.db import SessionLocal, init_db  # noqa: E402
from apex.intelligence import insider as ins  # noqa: E402
from apex.models import (Event, EventSecurity, EventType, PledgeSnapshot,  # noqa: E402
                         Security)


@pytest.fixture(autouse=True)
def _db():
    init_db()
    with SessionLocal() as s:
        for m in (EventSecurity, Event, PledgeSnapshot):
            s.query(m).delete()
        s.commit()
    yield


def _res(rows):
    return ProviderResult(ok=True, source="test", data=rows,
                          retrieved_at=None)


def _seed_security(symbol, name):
    from sqlalchemy import select, text
    with SessionLocal() as s:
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
            Security.country == "IN", Security.exchange == "NSE",
            Security.symbol == symbol)).scalar_one_or_none()
        if existing is not None:
            return existing
    import uuid
    from apex.models import AssetType, ListingStatus, Segment
    sec = Security(security_id="sec-" + uuid.uuid4().hex[:12],
                   symbol=symbol, name=name, country="IN",
                   exchange="NSE", asset_type=AssetType.EQUITY,
                   segment=Segment.MAINBOARD, currency="INR",
                   status=ListingStatus.ACTIVE)
    with SessionLocal() as s:
        s.add(sec)
        s.commit()
    return sec


def _pit_row(**kw):
    base = {
        "symbol": "INSX", "company": "Insider Test Ltd",
        "acqName": "Test Person", "personCategory": "Director",
        "secType": "Equity Shares", "anex": "7(2)",
        "befAcqSharesNo": "1000", "befAcqSharesPer": "1.0",
        "tkdAcqm": None, "secAcq": "500", "secVal": "500000",
        "tdpTransactionType": "Buy", "securitiesTypePost": "Equity Shares",
        "afterAcqSharesNo": "1500", "afterAcqSharesPer": "1.5",
        "acqMode": "Market Purchase",
        "acqfromDt": "01-Dec-2026", "acqtoDt": "01-Dec-2026",
        "intimDt": "02-Dec-2026",
        "date": (datetime.utcnow() - timedelta(hours=3)).strftime(
            "%d-%b-%Y %H:%M"),
        "xbrl": "https://nsearchives.nseindia.in/x.xml",
        "xbrlFileSize": "5 KB", "exchange": "NSE",
        "buyQuantity": "500", "buyValue": "500000",
        "sellquantity": "0", "sellValue": "0",
        "derivativeType": "-", "tdpDerivativeContractType": "-",
        "remarks": "-", "did": "1", "pid": "1",
    }
    base.update(kw)
    return base


def test_insider_buy_event_and_dedupe(monkeypatch):
    _seed_security("INSX", "Insider Test Ltd")
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "insider_trades",
                        lambda **kw: _res([_pit_row()]))
    s1 = ins.ingest_insider_trades(days=365, market="IN")
    assert s1["events"] == 1
    with SessionLocal() as s:
        ev = s.query(Event).filter_by(event_type=EventType.INSIDER_BUY
                                      ).one()
        assert ev.evidence["person"] == "Test Person"
        assert ev.evidence["xbrl"].startswith("https://")
        assert ev.direction == "positive"
    s2 = ins.ingest_insider_trades(days=365, market="IN")
    assert s2["events"] == 0 and s2["skipped"] == 1


def test_promoter_sell_maps_type(monkeypatch):
    _seed_security("PSEL", "Promoter Sell Ltd")
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "insider_trades", lambda **kw: _res([_pit_row(
        symbol="PSEL", personCategory="Promoter",
        tdpTransactionType="Sell", secAcq="200",
        secVal="1000000", buyQuantity="0", buyValue="0",
        sellquantity="200", sellValue="1000000")]))
    ins.ingest_insider_trades(days=365, market="IN")
    with SessionLocal() as s:
        ev = s.query(Event).filter_by(
            event_type=EventType.PROMOTER_SELL).one()
        assert ev.direction == "negative"


def test_pledge_mode_maps_share_pledge(monkeypatch):
    _seed_security("PLD1", "Pledge Mode Ltd")
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "insider_trades", lambda **kw: _res([_pit_row(
        symbol="PLD1", tdpTransactionType="Pledge",
        acqMode="Pledge", secAcq="1000", secVal="0")]))
    ins.ingest_insider_trades(days=365, market="IN")
    with SessionLocal() as s:
        assert s.query(Event).filter_by(
            event_type=EventType.SHARE_PLEDGE).count() == 1


def _pledge_row(com, shp, promoter_shares=50000.0,
                pledged=500.0):
    return {"broadcastDt": "05-Dec-2026 16:31:09", "comName": com,
            "compBroadcastDate": "31-03-2015", "shp": shp,
            "numSharesPledged": str(int(pledged)),
            "percSharesPledged": "1.5",
            "totPromoterHolding": str(int(promoter_shares)),
            "totIssuedShares": "100000", "totDematShares": "99000",
            "percPromoterHolding": "45.0", "percPromoterShares": "0.00",
            "percTotShares": "0.00", "nbfcPromoShare": "0",
            "nbfcNonPromoShare": "0", "noOfPledgeShare": "0",
            "noOfSecPledgeShare": "0", "sharesCollateral": "0",
            "totPublicHolding": "50000", "totPromoterShares": "0",
            "disclosureFromDate": None, "disclosureToDate": None}


def test_pledge_ingest_snapshots_and_change_event(monkeypatch):
    _seed_security("PLDG", "Pledge Test Limited")
    rows = [[_pledge_row("Pledge Test Limited", "30-Jun-2026",
                         pledged=500.0)],
            [_pledge_row("Pledge Test Limited", "30-Sep-2026",
                         pledged=2500.0),
             _pledge_row("Unknown Widgets Corp", "30-Sep-2026")]]
    # pct_of_promoter: 500/50000=1.0% -> 2500/50000=5.0% (4pp jump)
    calls = iter(rows)
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "pledge_data",
                        lambda: _res(next(calls, rows[-1])))
    s1 = ins.ingest_pledge_data(market="IN")
    assert s1["snapshots"] == 1 and s1["events"] == 0  # one snapshot only
    s2 = ins.ingest_pledge_data(market="IN")
    assert s2["unresolved"] == 1  # Unknown Widgets Corp not guessed
    assert s2["events"] == 1      # 4.5pp jump -> SHARE_PLEDGE event
    hist = ins.pledge_history("PLDG", market="IN")
    assert len(hist) == 2
    assert hist[0]["pct_of_promoter"] == pytest.approx(5.0)
    assert hist[1]["pct_of_promoter"] == pytest.approx(1.0)
    # third identical run -> no new event (dedupe + same headline)
    s3 = ins.ingest_pledge_data(market="IN")
    assert s3["events"] == 0


def test_xbrl_facts_parse(monkeypatch):
    from apex.connectors import india_filings as conn
    xml = """<?xml version="1.0"?>
<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
 xmlns:in-bse-co="http://www.bseindia.com/xbrl/co/2017-09-15/in-bse-co">
 <in-bse-co:Symbol contextRef="MainI">TEMBO</in-bse-co:Symbol>
 <in-bse-co:NameOfTheCompany contextRef="MainI">Tembo Global</in-bse-co:NameOfTheCompany>
 <in-bse-co:NameOfThePerson contextRef="Disclosure1">A Person</in-bse-co:NameOfThePerson>
 <in-bse-co:SecuritiesAcquiredOrDisposedTransactionType contextRef="Disclosure1">Pledge</in-bse-co:SecuritiesAcquiredOrDisposedTransactionType>
 <in-bse-co:SecuritiesAcquiredOrDisposedNumberOfSecurity contextRef="Disclosure1">81300</in-bse-co:SecuritiesAcquiredOrDisposedNumberOfSecurity>
</xbrli:xbrl>"""

    class _Resp:
        content = xml.encode()

        def raise_for_status(self):
            return None

    class _Sess:
        def get(self, *a, **k):
            return _Resp()

    monkeypatch.setattr(conn, "_archive_session", lambda: _Sess())
    r = conn.insider_xbrl_facts("https://x/IT.xml")
    assert r.ok
    ctx = r.data["contexts"]["Disclosure1"]
    assert ctx["NameOfThePerson"] == ["A Person"]
    assert ctx["SecuritiesAcquiredOrDisposedTransactionType"] == ["Pledge"]
    assert r.data["symbol"] == "TEMBO"
    assert r.data["company"] == "Tembo Global"


def test_insider_filings_xbrl_path(monkeypatch):
    _seed_security("XBRL", "Xbrl Test Ltd")
    filing = {"symbol": "XBRL", "companyName": "Xbrl Test Ltd",
              "broadcastDateTime": "05-Dec-2026 10:00:00",
              "typeOfSubmission": "Original",
              "regulation": "Regulation 7 (2)",
              "xmlFileName": "https://x/IT_1.xml"}
    revised = dict(filing, typeOfSubmission="Revised",
                   xmlFileName="https://x/IT_2.xml")
    facts = {"NameOfThePerson": ["Test Person"],
             "CategoryOfPerson": ["Promoter and Director"],
             "TypeOfInstrument": ["Equity"],
             "SecuritiesAcquiredOrDisposedTransactionType": ["Sell"],
             "SecuritiesAcquiredOrDisposedNumberOfSecurity": ["1000"],
             "SecuritiesAcquiredOrDisposedValueOfSecurity": ["5000000"],
             "DateOfAllotmentAdviceOrAcquisitionOfSharesOrSaleOfShares"
             "SpecifyToDate": ["2026-12-01"],
             "ModeOfAcquisitionOrDisposal": ["Market Sale"]}
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "insider_filings",
                        lambda **kw: _res([filing, revised]))
    monkeypatch.setattr(conn, "insider_xbrl_facts", lambda url: (
        ProviderResult(ok=True, source="t",
                       data={"contexts": {"D1": facts},
                             "symbol": "XBRL", "company": "Xbrl Test Ltd"},
                       retrieved_at=None)
        if "IT_1" in url else ProviderResult(
            ok=False, source="t", error="skip", retrieved_at=None)))
    stats = ins.ingest_insider_filings(days=7, market="IN")
    assert stats["xbrl_ok"] == 1 and stats["revised_skipped"] == 1
    assert stats["events"] == 1
    with SessionLocal() as s:
        ev = s.query(Event).filter_by(
            event_type=EventType.PROMOTER_SELL).one()
        assert ev.evidence["person"] == "Test Person"
        assert ev.evidence["mode"] == "Market Sale"
        assert ev.evidence["value_cr"] == pytest.approx(0.5)


def test_insider_history_and_summary(monkeypatch):
    _seed_security("HIST", "History Test Ltd")
    from apex.connectors import india_filings as conn
    monkeypatch.setattr(conn, "insider_trades", lambda **kw: _res(
        [_pit_row(symbol="HIST", secVal="2000000")]))
    ins.ingest_insider_trades(days=365, market="IN")
    hist = ins.insider_history("HIST", days=365, market="IN")
    assert len(hist) == 1 and hist[0]["person"] == "Test Person"
    summ = ins.insider_summary(days=7, market="IN")
    assert summ["n_events"] >= 1 and summ["n_buy_side"] >= 1
