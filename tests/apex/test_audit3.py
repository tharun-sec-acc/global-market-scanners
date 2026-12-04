"""Tests: options analytics, data-quality engine, signal lifecycle."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apex.analysis import options as opt
from apex.analysis import data_quality as dq
from apex.analysis import signal_lifecycle as lc


# ------------------------------------------------------------ options.py

def test_bs_put_call_parity():
    # C - P = S - K*exp(-rT)
    S, K, T, r, sig = 100.0, 100.0, 0.5, 0.05, 0.25
    c = opt.bs_price(S, K, T, r, sig, "call")
    p = opt.bs_price(S, K, T, r, sig, "put")
    assert c - p == pytest.approx(S - K * np.exp(-r * T), abs=1e-8)


def test_bs_bounds():
    # call price within [intrinsic, S]
    c = opt.bs_price(100, 90, 0.5, 0.05, 0.3, "call")
    assert 10 <= c <= 100
    # deep ITM put ~ K - S discounted
    p = opt.bs_price(100, 150, 0.01, 0.05, 0.01, "put")
    assert p > 45


def test_implied_vol_roundtrip():
    true_iv = 0.32
    price = opt.bs_price(100, 105, 0.25, 0.04, true_iv, "call")
    iv = opt.implied_vol(price, 100, 105, 0.25, 0.04, "call")
    assert iv == pytest.approx(true_iv, abs=0.01)


def test_implied_vol_impossible():
    # price below intrinsic → no-arbitrage violation → None
    out = opt.implied_vol(1.0, 100, 90, 0.5, 0.05, "call")
    assert out is None


def test_bs_greeks_atm_call():
    g = opt.bs_greeks(100, 100, 0.5, 0.05, 0.25, "call")
    assert 0.4 < g["delta"] < 0.7
    assert g["gamma"] > 0
    assert g["vega"] > 0
    assert g["theta"] < 0  # long call loses to time decay


def test_bs_greeks_degenerate():
    g = opt.bs_greeks(100, 100, 0.0, 0.05, 0.25, "call")
    assert g["delta"] is None


def _chain_row(k, typ, oi=100, vol=10, px=5.0, iv=0.3):
    return {"strike": k, "contractSymbol": f"X{k}{typ}",
            "lastPrice": px, "openInterest": oi, "volume": vol,
            "impliedVolatility": iv, "bid": px - 0.1, "ask": px + 0.1}


def test_chain_summary_pcr_and_maxpain():
    calls = pd.DataFrame([_chain_row(95, "C", oi=500, vol=50),
                          _chain_row(100, "C", oi=1000, vol=200),
                          _chain_row(105, "C", oi=300, vol=30)])
    puts = pd.DataFrame([_chain_row(95, "P", oi=800, vol=120),
                         _chain_row(100, "P", oi=600, vol=90),
                         _chain_row(105, "P", oi=200, vol=20)])
    out = opt.chain_summary(calls, puts, spot=100.0)
    assert out["call_oi"] == 1800 and out["put_oi"] == 1600
    assert out["oi_pcr"] == pytest.approx(1600 / 1800, abs=0.001)
    assert out["max_pain_strike"] in (95.0, 100.0, 105.0)
    assert "NOT a" in out["max_pain_note"] or "not" in out["max_pain_note"].lower()


def test_chain_greeks_and_iv():
    rows = []
    for k in (95, 100, 105):
        rows.append(_chain_row(k, "C", px=6.0, iv=0.28))
        rows.append(_chain_row(k, "P", px=4.0, iv=0.31))
    chain = pd.DataFrame(rows)
    calls = chain[chain["contractSymbol"].str.endswith("C")]
    puts = chain[chain["contractSymbol"].str.endswith("P")]
    out = opt.chain_greeks_and_iv(calls, puts, spot=100.0,
                                  expiry="2099-01-15")
    assert out["n_contracts"] > 0
    assert all(c["implied_vol"] is not None for c in out["contracts"])
    assert out["contracts"][0]["greeks"]["delta"] is not None


def test_iv_rank():
    hist = list(np.linspace(0.2, 0.6, 100))
    out = opt.iv_rank(0.3, hist)
    assert 0 <= out["iv_rank"] <= 100
    assert out["iv_percentile"] < 50  # 0.3 is below mid of 0.2-0.6
    out2 = opt.iv_rank(0.3, [0.3] * 10)  # too few
    assert "error" in out2


# -------------------------------------------------------- data_quality.py

def _ohlcv(n=100, start="2024-01-01", stale=False):
    idx = pd.date_range(start, periods=n, freq="B")
    if stale:
        idx = idx - pd.Timedelta(days=30)
    rng = np.random.default_rng(0)
    close = 100 * (1 + rng.normal(0, 0.01, n)).cumprod()
    return pd.DataFrame({
        "date": idx, "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close,
        "volume": rng.integers(1e6, 1e7, n)}, index=idx)


def test_price_frame_clean():
    df = _ohlcv(120)
    # now = last trading day + 1 → fresh
    last = pd.to_datetime(df["date"]).max()
    out = dq.assess_price_frame(df, now=last.to_pydatetime())
    assert out["quality_score"] >= 85
    assert out["verdict"] in ("good", "degraded")
    assert out["checks"]["duplicate_dates"] == 0


def test_price_frame_stale_penalised():
    df = _ohlcv(120, start="2023-01-01")
    out = dq.assess_price_frame(df, now=pd.Timestamp("2024-06-28"))
    assert out["checks"]["stale"] is True
    assert out["quality_score"] < 80


def test_price_frame_duplicates_and_bad_ohlc():
    df = _ohlcv(60)
    df.loc[df.index[5], "high"] = df.loc[df.index[5], "low"] - 5  # HL violation
    df = pd.concat([df, df.iloc[[10]]])  # duplicate date
    out = dq.assess_price_frame(df)
    assert out["checks"]["duplicate_dates"] >= 1
    assert out["checks"]["high_below_low"] >= 1
    assert out["quality_score"] < 100


def test_price_frame_empty():
    out = dq.assess_price_frame(pd.DataFrame())
    assert out["verdict"] == "no_data"
    assert out["quality_score"] == 0.0


def test_fundamentals_snapshot():
    good = {"pe_ratio": 20, "market_cap": 1e9, "revenue_ttm": 5e8,
            "roe": 0.2}
    out = dq.assess_fundamentals_snapshot(good)
    assert out["quality_score"] == 100.0
    bad = {}  # all required keys missing
    out2 = dq.assess_fundamentals_snapshot(bad)
    assert out2["quality_score"] < 60
    assert "market_cap" in out2["checks"]["missing_required"]


def test_universe_coverage_survivorship_note():
    out = dq.assess_universe_coverage(
        ["A", "B"], ["A", "B", "C", "D"])
    assert out["coverage"] == 0.5
    assert "survivorship" in out["survivorship_note"]
    assert "C" in out["missing_sample"]


def test_freshness_report():
    now = pd.Timestamp("2024-06-28")
    # 60 business days ending the Friday before `now`
    fresh = _ohlcv(60)
    fresh.index = pd.bdate_range(end="2024-06-27", periods=60)
    fresh["date"] = fresh.index
    stale_df = _ohlcv(60, start="2023-01-01")
    out = dq.freshness_report(
        {"FRESH": fresh, "STALE": stale_df, "NONE": pd.DataFrame()},
        now=now.to_pydatetime())
    assert out["n_symbols"] == 3
    assert out["n_stale_or_missing"] == 2
    # FRESH ends ~2024-06-26 (60 B-days from Apr 1) → within 4d of now


# ------------------------------------------------------ signal_lifecycle

def test_lifecycle_happy_path():
    s = lc.evaluate(None, conditions_met=False, forming=True)
    assert s["state"] == "SETUP_FORMING"
    s = lc.evaluate(s, conditions_met=True)
    assert s["state"] == "CONFIRMED_SETUP"
    s = lc.evaluate(s, conditions_met=False)
    assert s["state"] == "INVALIDATED"
    assert "history" in s and len(s["history"]) >= 4


def test_lifecycle_watch_to_confirmed_direct():
    s = lc.evaluate(None, conditions_met=True)
    assert s["state"] == "CONFIRMED_SETUP"


def test_lifecycle_invalidation_cooldown():
    s = lc.evaluate(None, conditions_met=True)
    s = lc.evaluate(s, conditions_met=False)   # INVALIDATED
    # immediate re-check with conditions met → still cooling down
    s2 = lc.evaluate(s, conditions_met=True, cooldown_evals=3)
    assert s2["state"] == "INVALIDATED"
    # after cooldown evals, can recover
    for _ in range(3):
        s2 = lc.evaluate(s2, conditions_met=False, cooldown_evals=3)
    s3 = lc.evaluate(s2, conditions_met=True, cooldown_evals=3)
    assert s3["state"] in ("SETUP_FORMING", "CONFIRMED_SETUP")


def test_lifecycle_avoid_and_expired():
    s = lc.evaluate(None, avoid=True)
    assert s["state"] == "AVOID"
    s2 = lc.evaluate(None, expired=True)
    assert s2["state"] == "EXPIRED"
    # terminal states don't move
    assert lc.evaluate(s2, conditions_met=True)["state"] == "EXPIRED"


def test_lifecycle_forming_breaks():
    s = lc.evaluate(None, conditions_met=False, forming=True)
    s = lc.evaluate(s, conditions_met=False, forming=False)
    assert s["state"] == "INVALIDATED"


def test_is_actionable():
    assert lc.is_actionable({"state": "CONFIRMED_SETUP"})
    assert not lc.is_actionable({"state": "SETUP_FORMING"})
    assert not lc.is_actionable(None)


def test_transitions_documented():
    t = lc.transitions_for_test()
    assert "WATCH" in t and "EXPIRED" in t["WATCH"]
    assert t["EXPIRED"] == [] and t["AVOID"] == []
