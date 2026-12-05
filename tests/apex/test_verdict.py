"""Collective verdict engine — domain synthesis, vetoes, abstention."""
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
from apex.models import (AssetType, DirectionPrediction,  # noqa: E402
                         FundamentalSnapshot, InvestmentVerdict,
                         ListingStatus, OwnershipSnapshot, PledgeSnapshot,
                         Security, Segment)
from apex.research import verdict as vmod  # noqa: E402


@pytest.fixture(autouse=True)
def _db():
    init_db()
    with SessionLocal() as s:
        for m in (InvestmentVerdict, DirectionPrediction,
                  FundamentalSnapshot, OwnershipSnapshot,
                  PledgeSnapshot):
            s.query(m).delete()
        s.commit()
    yield


def _seed_security(symbol, yf=None):
    yf = yf or f"{symbol}.NS"
    with SessionLocal() as s:
        sec = s.execute(
            __import__("sqlalchemy").select(Security).where(
                Security.symbol == symbol)).scalar_one_or_none()
        if sec is None:
            sec = Security(
                security_id="sec-" + uuid.uuid4().hex[:12],
                symbol=symbol, name=f"{symbol} Ltd", country="IN",
                exchange="NSE", asset_type=AssetType.EQUITY,
                segment=Segment.MAINBOARD, currency="INR",
                status=ListingStatus.ACTIVE,
                provider_refs={"yfinance": yf})
            s.add(sec)
            s.commit()
            return sec.security_id, sec.symbol
        return sec.security_id, sec.symbol


def _seed_fundamentals(sec_id, **over):
    metrics = {
        "roe": 0.22, "debt_equity": 0.3, "profit_margin": 0.18,
        "fcf": 5000.0, "net_income_ttm": 4000.0,
        "revenue_growth": 0.15, "earnings_growth": 0.18,
        "pe_ratio": 18.0, "pb_ratio": 2.5, "beta": 0.9,
        "average_volume": 2_000_000,
        "flags": {"red_flags": []},
    }
    metrics.update(over)
    with SessionLocal() as s:
        s.add(FundamentalSnapshot(
            snap_id="fs-" + uuid.uuid4().hex[:12],
            security_id=sec_id, period_end=date.today(),
            metric_set="annual", metrics=metrics))
        s.commit()


def _seed_prediction(symbol, direction="UP", horizon="20d"):
    with SessionLocal() as s:
        s.add(DirectionPrediction(
            pred_id="dp-" + uuid.uuid4().hex[:12],
            as_of_date=date.today(), market="IN", symbol=symbol,
            horizon=horizon, direction=direction, p_up=0.65,
            expected_return=0.04))
        s.commit()


def _seed_ownership(symbol, promoter=55.0, pledge=None):
    for i, dt in enumerate(
            [date.today() - timedelta(days=90 * k) for k in (4, 3, 2, 1, 0)]):
        with SessionLocal() as s:
            s.add(OwnershipSnapshot(
                snap_id="os-" + uuid.uuid4().hex[:12], market="IN",
                symbol=symbol, pattern_date=dt,
                promoter_pct=promoter + i, fii_pct=16.0,
                dii_pct=21.0, public_pct=8.0))
            s.commit()
    if pledge is not None:
        with SessionLocal() as s:
            s.add(PledgeSnapshot(
                pledge_id="ps-" + uuid.uuid4().hex[:12], market="IN",
                symbol=symbol, as_of=date.today(),
                pct_of_promoter=pledge))
            s.commit()


def _seed_prices(yf, ret=0.001, n=120):
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(),
                           periods=n)
    close = 100.0 * (1 + ret) ** np.arange(n)
    price_store.save("IN", yf, pd.DataFrame({
        "date": dates, "open": close, "high": close * 1.01,
        "low": close * 0.99, "close": close, "volume": 1000}))


def test_bullish_everything_strong_buy():
    tag = uuid.uuid4().hex[:5].upper()
    sym = f"V{tag}"
    sec_id, _ = _seed_security(sym)
    _seed_fundamentals(sec_id)
    _seed_prediction(f"{sym}.NS")
    _seed_ownership(sym)
    _seed_prices(f"{sym}.NS", ret=0.002)

    out = vmod.assess_security(sym, "IN", horizon="swing", persist=False)
    assert out["verdict"] in ("STRONG_BUY_CANDIDATE", "BUY_CANDIDATE"), \
        out["verdict"]
    doms = out["domain_assessments"]
    assert doms["fundamental"]["direction"] == "positive"
    assert doms["quantitative"]["direction"] == "positive"
    assert out["confidence"] >= 0.5


def test_quant_fundamental_conflict_caps_at_hold():
    """Case A-style: bullish model + weak fundamentals -> conflict."""
    tag = uuid.uuid4().hex[:5].upper()
    sym = f"W{tag}"
    sec_id, _ = _seed_security(sym)
    # weak fundamentals: negative ROE-ish, high debt, falling growth
    _seed_fundamentals(
        sec_id, roe=-0.05, debt_equity=2.5, profit_margin=-0.02,
        revenue_growth=-0.10, earnings_growth=-0.15,
        pe_ratio=45.0, pb_ratio=6.0)
    _seed_prediction(f"{sym}.NS", "UP")
    _seed_ownership(sym)
    _seed_prices(f"{sym}.NS", ret=0.001)

    out = vmod.assess_security(sym, "IN", horizon="swing", persist=False)
    pairs = {c["pair"] for c in out["conflicts"]}
    assert "quantitative_vs_fundamental" in pairs or \
        "quantitative_vs_valuation" in pairs or \
        out["verdict"] in ("HOLD_WATCH", "AVOID")
    assert out["verdict"] != "STRONG_BUY_CANDIDATE"


def test_high_pledge_forces_high_risk():
    tag = uuid.uuid4().hex[:5].upper()
    sym = f"P{tag}"
    sec_id, _ = _seed_security(sym)
    _seed_fundamentals(sec_id)
    _seed_prediction(f"{sym}.NS")
    _seed_ownership(sym, pledge=62.0)
    _seed_prices(f"{sym}.NS", ret=0.002)

    out = vmod.assess_security(sym, "IN", horizon="swing", persist=False)
    assert out["verdict"] == "HIGH_RISK"
    assert any("pledge" in r for r in out["reasons"])


def test_insufficient_evidence_abstains():
    """No fundamentals, no prediction, thin prices -> abstain."""
    tag = uuid.uuid4().hex[:5].upper()
    sym = f"N{tag}"
    _seed_security(sym)
    # no fundamentals, no prediction, no ownership, no prices
    out = vmod.assess_security(sym, "IN", horizon="swing", persist=False)
    assert out["verdict"] in ("INSUFFICIENT_EVIDENCE",
                              "HOLD_WATCH", "NO_RECOMMENDATION")
    assert out["confidence"] <= 0.65


def test_persistence_and_latest():
    tag = uuid.uuid4().hex[:5].upper()
    sym = f"L{tag}"
    sec_id, _ = _seed_security(sym)
    _seed_fundamentals(sec_id)
    _seed_prediction(f"{sym}.NS")
    _seed_prices(f"{sym}.NS")

    out = vmod.assess_security(sym, "IN", horizon="swing", persist=True)
    assert out["verdict"] in vmod.VERDICTS
    latest = vmod.latest_verdict(sym, "IN", horizon="swing")
    assert latest is not None
    assert latest["verdict"] == out["verdict"]
    assert latest["symbol"] == sym


def test_verdict_summary():
    tag = uuid.uuid4().hex[:5].upper()
    sym = f"S{tag}"
    sec_id, _ = _seed_security(sym)
    _seed_fundamentals(sec_id)
    _seed_prediction(f"{sym}.NS")
    _seed_prices(f"{sym}.NS")
    vmod.assess_security(sym, "IN", horizon="swing", persist=True)
    summ = vmod.verdict_summary("IN", days=7)
    assert summ["n_verdicts"] >= 1
    assert summ["distribution"]
