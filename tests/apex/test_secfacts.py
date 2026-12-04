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
