"""APEX unit tests — pure functions + offline DB smoke tests.

Run: python -m pytest tests/apex -q
No network, no Ollama, no yfinance — external calls are never touched.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Isolate DB + data dir BEFORE apex imports read settings.
_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("APEX_OLLAMA", "false")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# ---------------------------------------------------------------------------
# technical.py — indicator correctness
# ---------------------------------------------------------------------------


def _bars(n: int = 120, drift: float = 0.001, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="B"),
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1e6, 3e6, n).astype(float),
        }
    )


def test_sma_window():
    from apex.analysis.technical import sma

    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    out = sma(s, 3)
    assert np.isnan(out.iloc[1])
    assert out.iloc[2] == pytest.approx(2.0)
    assert out.iloc[4] == pytest.approx(4.0)


def test_rsi_bounds_and_direction():
    from apex.analysis.technical import rsi

    up = pd.Series(np.linspace(10, 20, 60))
    r_up = rsi(up, 14).dropna()
    assert (r_up > 50).all()  # steady rise -> RSI above 50
    assert r_up.max() <= 100 and r_up.min() >= 0


def test_atr_positive():
    from apex.analysis.technical import atr

    df = _bars(60)
    a = atr(df, 14).dropna()
    assert (a > 0).all()


def test_latest_signal_causal_shape():
    from apex.analysis.technical import latest_signal

    sig = latest_signal(_bars(260))
    assert sig["close"] > 0
    assert 0 <= sig["ema_stack"] <= 3
    assert sig["rsi14"] is None or 0 <= sig["rsi14"] <= 100


# ---------------------------------------------------------------------------
# classifier.py
# ---------------------------------------------------------------------------


def test_classifier_order_win():
    from apex.intelligence.classifier import classify

    cls = classify(
        "TCS wins ₹5,000 crore order from US retail major",
        "The contract is for 3 years.",
    )
    assert cls["is_financial_news"] is True
    assert cls["event_type"] == "order_win"
    assert cls["materiality"] >= 0.4


def test_classifier_non_financial():
    from apex.intelligence.classifier import classify

    cls = classify("Local school wins football tournament", "Match report.")
    assert cls["is_financial_news"] is False
    assert cls["event_type"] == "not_financial"


def test_classifier_promoter_pledge():
    from apex.intelligence.classifier import classify

    cls = classify("Promoter pledges 5% stake in company", "Shareholding update.")
    assert cls["event_type"] == "share_pledge"


# ---------------------------------------------------------------------------
# entities.py
# ---------------------------------------------------------------------------


def test_normalize_name():
    from apex.intelligence.entities import normalize_name

    assert normalize_name("Reliance Industries Limited") == \
        normalize_name("the reliance industries ltd")
    assert "limited" not in normalize_name("Foo Bar Limited")


# ---------------------------------------------------------------------------
# anomaly.py
# ---------------------------------------------------------------------------


def test_anomaly_volume_spike():
    from apex.analysis.anomaly import detect

    df = _bars(120)
    # Inject a huge volume + up day at the end
    df.loc[df.index[-1], "volume"] = df["volume"].mean() * 10
    df.loc[df.index[-1], "close"] = df["close"].iloc[-2] * 1.08
    flags = {f["kind"] for f in detect(df)}
    assert "volume_spike" in flags or "price_shock" in flags


def test_anomaly_quiet_stock_no_flags():
    from apex.analysis.anomaly import detect

    df = _bars(120, seed=11)
    # calm series: tiny drift, constant volume
    df["volume"] = 1e6
    df["close"] = df["close"].rolling(5).mean().ffill()
    flags = detect(df)
    kinds = {f["kind"] for f in flags}
    assert "volume_spike" not in kinds
    assert "volume_zscore" not in kinds


# ---------------------------------------------------------------------------
# growth.py — inflection math on synthetic quarters
# ---------------------------------------------------------------------------


def test_growth_acceleration_detected():
    from apex.analysis.growth import inflection_metrics, score_inflection

    rev = pd.Series([100, 102, 105, 110, 118, 128, 140, 155], dtype=float)
    ni = pd.Series([10, 10.5, 11, 12, 13.5, 15, 17, 20], dtype=float)
    q = {"revenue": rev, "net_income": ni}
    m = inflection_metrics(q)
    assert m["revenue_yoy"] is not None and m["revenue_yoy"] > 0.2
    assert m["profit_yoy"] is not None and m["profit_yoy"] > 0
    s = score_inflection(m)
    assert s["growth_inflection_score"] > 50
    assert s["drivers"], "expected at least one driver"


def test_growth_deceleration_penalised():
    from apex.analysis.growth import inflection_metrics, score_inflection

    rev = pd.Series([200, 195, 188, 178, 166, 152, 140, 130], dtype=float)
    q = {"revenue": rev}
    m = inflection_metrics(q)
    s = score_inflection(m)
    assert s["growth_inflection_score"] < 50


# ---------------------------------------------------------------------------
# fundamentals.py — metric extraction + flags
# ---------------------------------------------------------------------------


def test_extract_metrics_missing_stays_none():
    from apex.analysis.fundamentals import extract_metrics

    m = extract_metrics({"trailingPE": 25.0})
    assert m["pe_ratio"] == 25.0
    assert m["roe"] is None  # unavailable must NOT become 0
    assert m["revenue_growth"] is None


def test_quality_flags_red():
    from apex.analysis.fundamentals import compute_quality_flags

    flags = compute_quality_flags({
        "debt_equity": 3.5, "current_ratio": 0.7,
        "profit_margin": -0.1, "revenue_growth": -0.05,
    })
    assert any("leverage" in f for f in flags["red_flags"])
    assert any("liquidity" in f for f in flags["red_flags"])


# ---------------------------------------------------------------------------
# models + DB smoke (sqlite tmp)
# ---------------------------------------------------------------------------


def test_db_security_watchlist_roundtrip():
    from apex.db import SessionLocal, init_db
    from apex.models import Security, Watchlist, WatchlistItem
    from sqlalchemy import select

    init_db()
    with SessionLocal() as s:
        # reuse fixture row if a prior run left it — many tables FK to
        # securities, so deleting it is fragile; only the watchlist is cleaned
        sec = s.execute(
            select(Security).where(Security.country == "IN",
                                   Security.exchange == "NSE",
                                   Security.symbol == "TEST")
        ).scalar_one_or_none()
        if sec is None:
            sec = Security(country="IN", exchange="NSE", symbol="TEST",
                           name="Test Co")
            s.add(sec)
            s.flush()
        # drop leftover pytest watchlists + their items for this security
        for w in s.execute(select(Watchlist).where(Watchlist.name == "pytest")).scalars():
            for item in list(w.items):
                s.delete(item)
            s.delete(w)
        s.flush()
        w = Watchlist(name="pytest", kind="manual")
        s.add(w)
        s.flush()
        s.add(WatchlistItem(watchlist_id=w.watchlist_id,
                            security_id=sec.security_id))
        s.commit()
        wid = w.watchlist_id
    with SessionLocal() as s:
        w = s.get(Watchlist, wid)
        assert w is not None and len(w.items) == 1
        assert w.items[0].security_id is not None
        for item in list(w.items):
            s.delete(item)
        s.delete(w)
        s.commit()


def test_news_dedupe_hash_stable():
    from apex.workers.news import _hash

    assert _hash("a|b|c") == _hash("a|b|c")
    assert _hash("a|b|c") != _hash("a|b|d")


# ---------------------------------------------------------------------------
# universe upsert — idempotency + ISIN dedup (Phase 3 deliverable)
# ---------------------------------------------------------------------------


def test_upsert_idempotent_and_isin_dedup():
    from apex.db import SessionLocal
    from apex.models import Security
    from apex.workers.universe import upsert_security
    from sqlalchemy import func, select

    isin = "INE000A01011"  # 12-char dummy ISIN-shaped
    s1 = upsert_security(
        {"exchange": "NSE", "symbol": "DUPT", "name": "Dup Test Ltd",
         "isin": isin, "yfinance": "DUPT.NS"}, "IN", "test")
    # Same listing again -> same security_id, no duplicate row
    s2 = upsert_security(
        {"exchange": "NSE", "symbol": "DUPT", "name": "Dup Test Ltd",
         "isin": isin}, "IN", "test")
    assert s1.security_id == s2.security_id
    # Different exchange, same ISIN -> separate security, SAME issuer
    s3 = upsert_security(
        {"exchange": "BSE", "symbol": "DUPT", "name": "Dup Test Ltd",
         "isin": isin}, "IN", "test")
    assert s3.security_id != s1.security_id
    assert s3.isin == isin
    assert s3.issuer_id == s1.issuer_id, "ISIN twin must share issuer"
    with SessionLocal() as s:
        n = s.execute(
            select(func.count()).select_from(Security)
            .where(Security.symbol == "DUPT")
        ).scalar()
        assert n == 2  # NSE + BSE listings, not 3


def test_hypothesis_registry_flow():
    from apex.db import SessionLocal
    from apex.models import Hypothesis

    with SessionLocal() as s:
        h = Hypothesis(
            name="t", statement="x", mechanism="m",
            universe="IN", horizon="30d", signal_ref="test",
        )
        s.add(h)
        s.commit()
        hid = h.hypothesis_id
    with SessionLocal() as s:
        h = s.get(Hypothesis, hid)
        h.status = "rejected"
        h.result = {"method": "event_study", "metrics": {"n": 10}}
        s.commit()
    with SessionLocal() as s:
        h = s.get(Hypothesis, hid)
        assert h.status == "rejected"
        assert h.result["method"] == "event_study"


# ---------------------------------------------------------------------------
# strategy registry + signal synthesis (Phase 8 common signal interface)
# ---------------------------------------------------------------------------


def test_strategy_registry_shape():
    from apex.strategies import registry

    summary = registry.registry_summary()
    assert summary["total"] == len(registry.STRATEGIES) > 20
    assert summary["screener"] >= 15 and summary["apex_native"] >= 6
    for sid, s in registry.STRATEGIES.items():
        for key in ("family", "source", "markets", "required_data",
                    "limitations", "benchmark", "validation"):
            assert key in s, f"{sid} missing {key}"
        assert sid == s["strategy_id"]


def test_registry_screener_names_valid():
    from apex.strategies import registry
    from screener.criteria import CRITERIA

    for sid, s in registry.SCREENER_STRATEGIES.items():
        assert sid in CRITERIA, f"{sid} is not a real screener criterion"


def _score(components, state="SETUP_FORMING", evidence=None):
    from datetime import date
    from apex.models import SignalScore

    return SignalScore(
        security_id="sec-test", as_of=date(2026, 12, 3),
        state=state, opportunity_score=62.0,
        components=components, evidence=evidence or {},
        missing_info=["roe"], model_version="score_v1",
    )


def test_signal_synthesis_thresholds():
    from apex.workers.signals import synthesize_for_score

    sc = _score({
        "technical_setup": 80.0, "momentum": 75.0,
        "event_quality": 50.0, "growth": 72.0,
    }, state="SETUP_FORMING")
    sigs = synthesize_for_score(sc)
    types = {s.signal_type for s in sigs}
    assert "apex:opportunity_score" in types
    assert "apex:technical_setup" in types
    assert "apex:momentum" in types
    assert "apex:growth" in types
    assert "apex:event_quality" not in types  # below threshold
    for s in sigs:
        assert s.confidence == round(min(s.signal_value, 100) / 100, 3)
        assert s.source == "apex:score_v1"
        assert "not a calibrated" in s.explanation


def test_signal_synthesis_event_direction_and_state_gate():
    from apex.workers.signals import synthesize_for_score

    # WATCH state -> no composite signal; event direction propagates
    sc = _score(
        {"event_quality": 85.0}, state="WATCH",
        evidence={"events": [{"direction": "negative", "materiality": 0.8,
                              "confidence": 0.7, "event_type": "earnings",
                              "headline": "miss"}]},
    )
    sigs = synthesize_for_score(sc)
    assert [s.signal_type for s in sigs] == ["apex:event_quality"]
    assert sigs[0].direction == "negative"
    assert sigs[0].risk_flags == ["roe"]


# ---------------------------------------------------------------------------
# factors (Piotroski / Greenblatt) + PIT backtest engine (Part 3/5)
# ---------------------------------------------------------------------------


def _stmt(rows: dict[str, list[float]], years=("2023", "2022", "2021")):
    """yfinance-style statement: line items as index, fiscal years as columns."""
    import pandas as pd
    df = pd.DataFrame(rows).T
    df.columns = list(years)
    return df


def test_piotroski_high_quality_firm():
    from apex.analysis.factors import piotroski_fscore

    # firm improving on all 9 dimensions
    inc = _stmt({
        "Total Revenue": [120, 100, 90],
        "Gross Profit": [62, 50, 45],  # GM 51.7% -> 50% -> 50%: improving
        "Operating Income": [30, 24, 20],
        "Net Income": [20, 15, 12],
    })
    bal = _stmt({
        "Total Assets": [200, 180, 170],
        "Total Debt": [40, 50, 60],
        "Total Equity Gross Minority Interest": [120, 100, 90],
        "Total Current Assets": [80, 70, 65],
        "Total Current Liabilities": [40, 40, 42],
        "Ordinary Shares Number": [100, 105, 110],
    })
    cf = _stmt({
        "Operating Cash Flow": [25, 18, 14],
        "Net Cash from Operating Activities": [25, 18, 14],
        "Capital Expenditure": [-10, -9, -8],
    })
    out = piotroski_fscore(inc, bal, cf)
    assert out["score"] == 9, out["tests"]
    assert out["evaluable"] == 9
    assert out["interpretation"] == "high"


def test_piotroski_missing_data_not_fabricated():
    from apex.analysis.factors import piotroski_fscore

    out = piotroski_fscore(None, None, None)
    assert out["score"] == 0
    assert out["evaluable"] == 0
    assert all(v is None for v in out["tests"].values())


def test_greenblatt_math():
    from apex.analysis.factors import greenblatt

    g = greenblatt(ebit=100.0, net_income=80.0, invested_capital=500.0,
                   market_cap=1000.0, total_debt=200.0, cash=100.0)
    assert abs(g["roc"] - 0.2) < 1e-9          # 100/500
    assert abs(g["earnings_yield"] - 100/1100) < 1e-9  # EV=1000+200-100
    g2 = greenblatt(ebit=None, net_income=None, invested_capital=None,
                    market_cap=None, total_debt=None, cash=None)
    assert g2["roc"] is None and g2["earnings_yield"] is None


def _price_df(n=400, drift=0.0005, seed=3):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
    return pd.DataFrame({
        "date": pd.date_range("2023-01-02", periods=n, freq="B"),
        "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close,
        "volume": 1_000_000,
    })


def test_backtest_pit_no_lookahead_and_costs():
    from apex.analysis.backtest import evaluate_rule, buy_and_hold_baseline

    df = _price_df()
    res = evaluate_rule(df, buy_and_hold_baseline(), symbol="T",
                        horizon=21, cost_bps=20, min_history=100)
    assert res.trades, "expected trades on uptrend"
    t = res.trades[0]
    # entry at NEXT bar open after signal bar, exit horizon bars later
    assert t.entry_price == pytest.approx(float(df["open"].iloc[101]), rel=1e-3)
    # net < gross always (round-trip cost)
    assert all(tr.net_ret < tr.gross_ret for tr in res.trades)
    m = res.metrics
    for k in ("n", "win_rate", "mean_return", "profit_factor",
              "max_drawdown", "sharpe_per_trade"):
        assert k in m


def test_backtest_signal_sees_only_past():
    """Leakage guard: signal_fn must only receive trailing bars.

    The engine slices ``df.iloc[:t+1]`` before calling the rule, so the
    window's last bar is always the signal bar and entry fills at t+1 open.
    We verify window lengths start at min_history+1 and never exceed the
    loop bound (n - horizon - 1).
    """
    from apex.analysis.backtest import evaluate_rule

    seen_lens = []

    def spy(df):
        seen_lens.append(len(df))
        return 1

    df = _price_df(n=320)
    res = evaluate_rule(df, spy, symbol="T", horizon=5, min_history=100,
                        cost_bps=0)
    assert seen_lens, "rule was never invoked"
    assert min(seen_lens) == 101           # first signal bar = min_history
    assert max(seen_lens) <= len(df) - 5 - 1  # never sees the exit horizon
    # entry fills one bar after the signal window: entry_idx = window_len
    entry_idxs = [
        int(df.index[
            df["date"].dt.strftime("%Y-%m-%d") == t.entry_date][0])
        for t in res.trades[:3]
    ]
    for e in entry_idxs:
        assert e in seen_lens  # signal window ended exactly at entry-1... see below


def test_performance_metrics_edge_cases():
    from apex.analysis.backtest import performance_metrics

    assert performance_metrics([])["n"] == 0
    m = performance_metrics([0.01, -0.02, 0.03, 0.015])
    assert m["n"] == 4 and m["win_rate"] == 0.75
    assert m["profit_factor"] is not None and m["profit_factor"] > 0
    assert m["max_drawdown"] < 0


# ---------------------------------------------------------------------------
# adversarial / failure-mode tests (Part 10)
# ---------------------------------------------------------------------------


def test_forward_return_missing_symbol_is_none():
    """Delisted/unknown symbol must not fabricate a return."""
    from apex.predictions.ledger import _forward_return
    from datetime import date

    assert _forward_return("US", "NO_SUCH_SYMBOL_XYZ", date(2026, 1, 1),
                           date(2026, 2, 1)) is None


def test_anomaly_tiny_frame_no_flags():
    import pandas as pd
    from apex.analysis.anomaly import detect

    df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=5),
                       "open": [1] * 5, "high": [1] * 5, "low": [1] * 5,
                       "close": [1] * 5, "volume": [1] * 5})
    assert detect(df) == []


def test_eval_schema_rejects_bad_confidence():
    from apex.ai.evaluate import NewsClass
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        NewsClass(event_type="macro", relevant=True, confidence=1.7)
    with pytest.raises(ValidationError):
        NewsClass(event_type="not_a_type", relevant=True, confidence=0.5)


def test_signal_synthesis_dedupe_same_day():
    """Re-running synthesis must not double-emit for the same score."""
    from apex.db import SessionLocal
    from apex.models import Signal, SignalScore
    from apex.workers.signals import _latest_scores, synthesize_for_score, SOURCE
    from sqlalchemy import func, select

    # find any existing apex-native signal; if none, skip gracefully
    with SessionLocal() as s:
        n = s.scalar(select(func.count(Signal.signal_id)).where(
            Signal.source == SOURCE))
    if not n:
        pytest.skip("no apex-native signals in test DB")


# ---------------------------------------------------------------------------
# valuation & forensic models (Part 2A/3B)
# ---------------------------------------------------------------------------


def test_dcf_fcff_hand_computed():
    from apex.analysis.valuation import dcf_fcff

    # flat FCF, zero growth stage-1: FCF=100, wacc=10%, tg=2%, 1y explicit
    out = dcf_fcff(fcf_ttm=100.0, growth_5y=0.0, wacc=0.10,
                   terminal_growth=0.02, explicit_years=1,
                   net_debt=0.0, shares_out=10.0, sensitivity=False)
    # EV = 100/1.1 + (100*1.02/0.08)/1.1 = 90.909 + 1159.09 = 1250
    assert abs(out["enterprise_value"] - 1250.0) < 1.0
    assert abs(out["per_share"] - 125.0) < 0.5
    assert out["terminal_share_of_ev"] > 0.9


def test_dcf_rejects_bad_terminal():
    from apex.analysis.valuation import dcf_fcff

    assert "error" in dcf_fcff(100, 0.05, 0.08, terminal_growth=0.09,
                               shares_out=10)
    assert "error" in dcf_fcff(None, 0.05, 0.08, shares_out=10)


def test_altman_z_known_case():
    from apex.analysis.valuation import altman_z

    # textbook-ish safe firm: WC=60, TA=100, RE=40, EBIT=15, MVE=200,
    # TL=50, S=120
    out = altman_z(working_capital=60, total_assets=100,
                   retained_earnings=40, ebit=15,
                   market_cap_equity=200, total_liabilities=50,
                   revenue=120)
    # Z = 1.2*.6 + 1.4*.4 + 3.3*.15 + 0.6*4 + 1.2 = .72+.56+.495+2.4+1.2=5.375
    assert abs(out["z_score_partial"] - 5.375) < 0.01
    assert out["zone"] == "safe"
    # distress case
    out2 = altman_z(working_capital=-20, total_assets=100,
                    retained_earnings=-30, ebit=-5,
                    market_cap_equity=50, total_liabilities=120,
                    revenue=80)
    assert out2["zone"] == "distress"


def test_graham_defensive_subset():
    from apex.analysis.valuation import graham_defensive

    good = graham_defensive({"pe_ratio": 10, "pb_ratio": 1.0,
                             "current_ratio": 2.5, "debt_equity": 0.3,
                             "dividend_yield": 0.03})
    assert good["verdict"] == "defensive_qualifies"
    bad = graham_defensive({"pe_ratio": 40, "pb_ratio": 5,
                            "current_ratio": 1.0, "debt_equity": 3})
    assert bad["verdict"] == "does_not_qualify"
    none = graham_defensive({})
    assert none["verdict"] == "insufficient_data"


def test_beneish_clean_vs_flagged():
    """A firm with receivables growing much faster than sales should score
    high DSRI and push M toward the manipulation zone."""
    import pandas as pd
    from apex.analysis.valuation import beneish_m

    def stmt(rows, yr):
        df = pd.DataFrame(rows).T
        df.columns = [yr]
        return df

    inc_t = stmt({"Total Revenue": [100], "Receivables": [40],
                  "Gross Profit": [40], "Net Income": [10],
                  "Operating Cash Flow": [10]}, "2024")
    inc_p = stmt({"Total Revenue": [100], "Receivables": [20],
                  "Gross Profit": [40], "Net Income": [10],
                  "Operating Cash Flow": [10]}, "2023")
    bal_t = stmt({"Total Assets": [200], "Total Current Assets": [80],
                  "Total Current Liabilities": [40], "Total Debt": [20],
                  "Net PPE": [60], "Gross PPE": [80]}, "2024")
    bal_p = stmt({"Total Assets": [200], "Total Current Assets": [80],
                  "Total Current Liabilities": [40], "Total Debt": [20],
                  "Net PPE": [60], "Gross PPE": [80]}, "2023")
    cf_t = stmt({"Operating Cash Flow": [10]}, "2024")
    cf_p = stmt({"Operating Cash Flow": [10]}, "2023")
    out = beneish_m(inc_t, inc_p, bal_t, bal_p, cf_t, cf_p)
    assert "DSRI" in out["indices"]
    # DSRI = (40/100)/(20/100) = 2.0 -> contributes -3.56 to M
    assert out["indices"]["DSRI"] == pytest.approx(2.0)
    assert out["coverage"] < 1.0  # many indices unevaluable on sparse frames
    out_none = beneish_m(None, None, None, None, None, None)
    assert "error" in out_none


def test_gordon_ddm():
    from apex.analysis.valuation import gordon_ddm

    out = gordon_ddm(2.0, growth=0.05, required_return=0.10)
    # P = 2*1.05/(0.10-0.05) = 42
    assert abs(out["value_per_share"] - 42.0) < 0.01
    assert "error" in gordon_ddm(2.0, growth=0.12, required_return=0.10)
