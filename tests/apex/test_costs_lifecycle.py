"""Tests: market cost models + signal-lifecycle wiring in signals worker."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apex.analysis import costs as cost_mod
from apex.analysis import backtest as bt
from apex.workers import signals as sig_worker


# ------------------------------------------------------------ costs.py

def test_in_cost_breakdown_structure():
    out = cost_mod.cost_breakdown("IN", price=1000.0, shares=100)
    assert "error" not in out
    assert out["market"] == "IN"
    # notional = 100k INR; STT sell = 1000*100*0.001 = 100
    assert out["breakdown"]["stt_sell"] == pytest.approx(100.0, abs=1.0)
    assert out["round_trip_cost"] > 0
    assert out["cost_bps_per_side_equiv"] > 0
    assert "as_of" in out


def test_us_cost_breakdown_structure():
    out = cost_mod.cost_breakdown("US", price=150.0, shares=100)
    assert "error" not in out
    assert out["market"] == "US"
    # SEC fee = 15000 * 27.8e-6 ≈ 0.417
    assert out["breakdown"]["sec_fee_sell"] == pytest.approx(0.417, abs=0.01)
    # US is far cheaper than IN in bps
    us_bps = out["cost_bps_per_side_equiv"]
    in_out = cost_mod.cost_breakdown("IN", price=1000.0, shares=100)
    assert us_bps < in_out["cost_bps_per_side_equiv"] / 5


def test_cost_breakdown_requires_notional():
    out = cost_mod.cost_breakdown("US")
    assert "error" in out
    out2 = cost_mod.cost_breakdown("XX", notional=1000)
    assert "error" in out2


def test_cost_bps_for_backtest_defaults():
    in_bps = cost_mod.cost_bps_for_backtest("IN")
    us_bps = cost_mod.cost_bps_for_backtest("US")
    assert 5 < in_bps < 30       # STT-dominated ~10-15bps/side
    assert 0 < us_bps < 5        # SEC/TAF only
    assert in_bps > us_bps * 3


def test_in_small_order_brokerage_floor():
    # ₹20/order flat dominates tiny orders — honest minimum cost
    tiny = cost_mod.cost_breakdown("IN", notional=1000)
    big = cost_mod.cost_breakdown("IN", notional=10_000_000)
    assert tiny["cost_bps_per_side_equiv"] > big["cost_bps_per_side_equiv"]


# ------------------------------------------- backtest market wiring

def _price_df(n=320):
    rng = np.random.default_rng(0)
    close = 100 * (1 + rng.normal(0.0004, 0.01, n)).cumprod()
    return pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="B"),
        "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close,
        "volume": np.full(n, 1e6)})


def _always_long(df):
    return 1


def test_evaluate_rule_market_costs_applied():
    df = _price_df()
    res_us = bt.evaluate_rule(df, _always_long, horizon=5,
                              market="US")
    res_in = bt.evaluate_rule(df, _always_long, horizon=5,
                              market="IN")
    assert res_us.metrics["cost_bps_per_side"] < \
        res_in.metrics["cost_bps_per_side"]
    # same trades, different net returns
    assert len(res_us.trades) == len(res_in.trades) > 0
    for tu, ti in zip(res_us.trades, res_in.trades):
        assert tu.gross_ret == pytest.approx(ti.gross_ret)
        assert tu.net_ret > ti.net_ret  # US cheaper → better net


def test_evaluate_rule_explicit_cost_still_works():
    df = _price_df()
    res = bt.evaluate_rule(df, _always_long, horizon=5, cost_bps=50.0)
    assert res.metrics["cost_bps_per_side"] == 50.0


# ------------------------------------- lifecycle wiring (worker layer)

def _score(**over):
    from apex.models import OpportunityState
    class FakeScore:
        security_id = "sec1"
        opportunity_score = 75.0
        as_of = None
        horizon = "30-60d"
        components = {"momentum": 80.0, "quality": 60.0}
        evidence = {}
        missing_info = []
        model_version = "v1"
        state = OpportunityState.CONFIRMED_SETUP
    fs = FakeScore()
    for k, v in over.items():
        setattr(fs, k, v)
    return fs


def test_synthesize_attaches_lifecycle():
    sigs = sig_worker.synthesize_for_score(_score())
    assert sigs
    for sig in sigs:
        lc = sig.evidence.get("lifecycle")
        assert lc is not None and "state" in lc
    opp = next(s for s in sigs if s.signal_type == "apex:opportunity_score")
    assert opp.evidence["lifecycle"]["state"] in (
        "SETUP_FORMING", "CONFIRMED_SETUP")


def test_synthesize_lifecycle_advances_with_prior():
    prior = {("sec1", "apex:momentum"): {
        "state": "WATCH", "eval_count": 1,
        "history": [{"to": "WATCH", "reason": "init"}]}}
    sigs = sig_worker.synthesize_for_score(
        _score(), prior_lifecycle=prior)
    mom = next(s for s in sigs if s.signal_type == "apex:momentum")
    assert mom.evidence["lifecycle"]["state"] == "CONFIRMED_SETUP"
    # history preserved + appended
    assert len(mom.evidence["lifecycle"]["history"]) >= 2


def test_synthesize_avoid_on_quality_risk_flag():
    sigs = sig_worker.synthesize_for_score(
        _score(missing_info=["stale_price_data"]))
    opp = next(s for s in sigs
               if s.signal_type == "apex:opportunity_score")
    # risk_flags contain 'stale' → avoid=True in emit
    assert opp.risk_flags
