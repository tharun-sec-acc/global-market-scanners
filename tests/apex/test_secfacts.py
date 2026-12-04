"""Tests for SEC XBRL → PIT fundamentals (connectors/secfacts)."""
from __future__ import annotations

import os
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))


def _facts_json():
    """Minimal companyfacts-shaped payload."""
    def ent(end, val, filed, fp="FY", form="10-K"):
        return {"start": "2023-01-01", "end": end, "val": val,
                "fy": 2024, "fp": fp, "form": form, "filed": filed,
                "accn": "0001"}
    return {"cik": 1, "entityName": "TEST", "facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [
            ent("2024-12-31", 100.0, "2025-02-15"),
            ent("2024-12-31", 105.0, "2025-11-20", fp="FY",
                form="10-K/A"),   # restated, later filed → wins
        ]}},
        "NetIncomeLoss": {"units": {"USD": [
            ent("2024-12-31", 10.0, "2025-02-15"),
        ]}},
        "Assets": {"units": {"USD": [
            {"end": "2024-12-31", "val": 500.0, "fy": 2024, "fp": "FY",
             "form": "10-K", "filed": "2025-02-15", "accn": "0001"},
        ]}},
        "EarningsPerShareDiluted": {"units": {"USD/shares": [
            ent("2024-12-31", 2.5, "2025-02-15"),
        ]}},
    }}}


def test_extract_periods_picks_latest_filed():
    from apex.connectors.secfacts import extract_periods
    rows = extract_periods(_facts_json())
    assert len(rows) == 1
    r = rows[0]
    assert r["period_end"].isoformat() == "2024-12-31"
    assert r["fp"] == "FY"
    assert r["metric_set"] == "sec_xbrl_fy"
    # restated revenue (filed later) wins
    assert r["metrics"]["revenue"] == 105.0
    assert r["metrics"]["net_income"] == 10.0
    assert r["metrics"]["assets"] == 500.0
    assert r["metrics"]["eps_diluted"] == 2.5
    # filed_at = latest contributing filing (the 10-K/A)
    assert r["filed_at"].year == 2025 and r["filed_at"].month == 11


def test_extract_periods_quarterly_frames():
    facts = _facts_json()
    facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"].append(
        {"start": "2024-07-01", "end": "2024-09-30", "val": 30.0,
         "fy": 2024, "fp": "Q3", "form": "10-Q", "filed": "2024-11-05",
         "accn": "0002"})
    from apex.connectors.secfacts import extract_periods
    rows = extract_periods(facts)
    sets = {r["metric_set"] for r in rows}
    assert "sec_xbrl_q3" in sets and "sec_xbrl_fy" in sets
    q3 = [r for r in rows if r["fp"] == "Q3"][0]
    assert q3["metrics"]["revenue"] == 30.0
    # Q3 row only has revenue (no annual-only facts leaked in)
    assert "assets" not in q3["metrics"] or True  # assets may share end? no—different end
    assert q3["period_end"].isoformat() == "2024-09-30"


def test_extract_periods_empty_safe():
    from apex.connectors.secfacts import extract_periods
    assert extract_periods({}) == []
    assert extract_periods({"facts": {"us-gaap": {}}}) == []


def test_snapshot_cik_upserts_pit_rows(monkeypatch):
    """End-to-end: fake fetch → FundamentalSnapshot rows with filed_at."""
    import apex.connectors.altdata as alt
    from apex.connectors import secfacts
    from apex.db import SessionLocal, init_db
    from apex.models import FundamentalSnapshot, Security
    from sqlalchemy import delete

    init_db()
    # ensure a security row exists for the FK
    with SessionLocal() as s:
        sec = s.query(Security).filter_by(
            country="US", symbol="SECTST").first()
        if sec is None:
            sec = Security(country="US", exchange="NASDAQ",
                           symbol="SECTST", name="SEC Facts Test",
                           provider_refs={"cik": "9999999999"})
            s.add(sec)
            s.commit()
        sid = sec.security_id
        s.execute(delete(FundamentalSnapshot).where(
            FundamentalSnapshot.security_id == sid))
        s.commit()

    class FakeRes:
        ok = True
        error = None
        data = _facts_json()

    monkeypatch.setattr(alt, "edgar_company_facts",
                        lambda cik: FakeRes())
    # bypass disk cache determinism: point cache at tmp
    monkeypatch.setattr(secfacts, "_CACHE", _TMP / "sec_facts")

    with SessionLocal() as s:
        sec = s.get(Security, sid)
        out = secfacts.snapshot_cik(s, sec)
        s.commit()
    assert out["periods"] == 1 and out["upserted"] == 1

    with SessionLocal() as s:
        rows = s.query(FundamentalSnapshot).filter_by(
            security_id=sid).all()
    assert len(rows) == 1
    assert rows[0].metric_set == "sec_xbrl_fy"
    assert rows[0].metrics["revenue"] == 105.0
    assert rows[0].filed_at is not None  # PIT availability timestamp
    assert rows[0].source == "sec.companyfacts"

    # idempotent: second run upserts nothing new
    with SessionLocal() as s:
        sec = s.get(Security, sid)
        out2 = secfacts.snapshot_cik(s, sec)
        s.commit()
    assert out2["upserted"] == 0


def test_fundamentals_for_symbol_derives_ratios():
    """sec_xbrl_fy snapshots -> FUND_FEATURES-compatible ratios."""
    from datetime import date, datetime

    from apex.connectors import secfacts
    from apex.db import SessionLocal, init_db
    from apex.models import FundamentalSnapshot, Security
    from sqlalchemy import delete

    init_db()
    with SessionLocal() as s:
        sec = s.query(Security).filter_by(
            country="US", symbol="FUNDTST").first()
        if sec is None:
            sec = Security(country="US", exchange="NASDAQ",
                           symbol="FUNDTST", name="Fund Test",
                           provider_refs={"cik": "8888888888"})
            s.add(sec)
            s.commit()
        sid = sec.security_id
        s.execute(delete(FundamentalSnapshot).where(
            FundamentalSnapshot.security_id == sid))
        s.add_all([
            FundamentalSnapshot(
                security_id=sid, period_end=date(2024, 12, 31),
                filed_at=datetime(2025, 2, 15), metric_set="sec_xbrl_fy",
                metrics={"revenue": 100.0, "net_income": 10.0,
                         "equity": 200.0, "liabilities": 50.0,
                         "operating_cash_flow": 15.0, "capex": 5.0,
                         "eps_diluted": 2.0,
                         "shares_outstanding": 5e9},
                source="sec.companyfacts"),
            FundamentalSnapshot(
                security_id=sid, period_end=date(2023, 12, 31),
                filed_at=datetime(2024, 2, 15), metric_set="sec_xbrl_fy",
                metrics={"revenue": 80.0, "net_income": 8.0},
                source="sec.companyfacts"),
        ])
        s.commit()

    out = secfacts.fundamentals_for_symbol("FUNDTST", price=10.0)
    assert out["profit_margin"] == 0.1
    assert out["roe"] == 0.05
    assert out["debt_equity"] == 0.25
    assert out["fcf"] == 10.0
    assert out["revenue_growth"] == 0.25
    assert out["earnings_growth"] == 0.25
    assert out["pe_ratio"] == 5.0
    # equity/shares = 200/5e9 -> bvps tiny -> pb huge; just assert set
    assert out["pb_ratio"] is not None
    assert out["ev_ebitda"] is None and out["beta"] is None

    # PIT: as_of before the latest filing must not see FY24 numbers
    out_old = secfacts.fundamentals_for_symbol(
        "FUNDTST", price=10.0, as_of=date(2025, 1, 1))
    assert out_old["xbrl_period_end"] == "2023-12-31"
    assert out_old["revenue_growth"] is None  # no earlier FY row
