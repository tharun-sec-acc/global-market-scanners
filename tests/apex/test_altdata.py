"""Offline tests for alt-data connectors — no network."""
from __future__ import annotations

from apex.connectors import altdata
from apex.workers.news import _gdelt_ts


def test_f_parser():
    assert altdata._f("1,234.5") == 1234.5
    assert altdata._f("-") is None
    assert altdata._f("") is None
    assert altdata._f(None) is None
    assert altdata._f("abc") is None


def test_gdelt_ts():
    assert _gdelt_ts("20261204T153000Z") == "04/12/2026 15:30:00 UTC"
    assert _gdelt_ts("") == ""
    assert _gdelt_ts("garbage") == "garbage"


def test_needs_key_stubs_honest():
    r = altdata.alphavantage_quote("IBM")
    assert r.ok is False
    assert "ALPHAVANTAGE_API_KEY" in r.error
    assert r.meta["requires_key"] == "ALPHAVANTAGE_API_KEY"


def test_gdelt_empty_query_still_calls(monkeypatch):
    """gdelt_articles returns ProviderResult; monkeypatch requests."""
    class FakeResp:
        def raise_for_status(self):
            pass
        def json(self):
            return {"articles": [{"title": "T", "url": "u",
                                  "domain": "d.com", "seendate": "20261204T120000Z"}]}
    monkeypatch.setattr(altdata.requests, "get",
                        lambda *a, **k: FakeResp())
    r = altdata.gdelt_articles("test", maxrecords=1)
    assert r.ok and r.data[0]["title"] == "T"
    assert r.data[0]["seendate"] == "20261204T120000Z"


def test_worldbank_indicator_parse(monkeypatch):
    class FakeResp:
        def raise_for_status(self):
            pass
        def json(self):
            return [{"page": 1}, [
                {"date": "2024", "value": 1.5,
                 "countryiso3code": "USA"},
                {"date": "2025", "value": None,
                 "countryiso3code": "USA"},
            ]]
    monkeypatch.setattr(altdata.requests, "get",
                        lambda *a, **k: FakeResp())
    r = altdata.worldbank_indicator("USA", "X")
    assert r.ok and len(r.data) == 1 and r.data[0]["date"] == "2024"


def test_imf_client_side_filter(monkeypatch):
    class FakeResp:
        def raise_for_status(self):
            pass
        def json(self):
            return {"values": {"NGDP_RPCH": {
                "USA": {"2024": 2.5, "2025": 2.0},
                "IND": {"2024": 6.5},
                "DEU": {"2024": 0.1}}}}
    monkeypatch.setattr(altdata.requests, "get",
                        lambda *a, **k: FakeResp())
    r = altdata.imf_indicator("NGDP_RPCH", "US,IN")
    countries = {row["country"] for row in r.data}
    assert countries == {"USA", "IND"}
    assert all(row["year"] >= 2000 for row in r.data)
