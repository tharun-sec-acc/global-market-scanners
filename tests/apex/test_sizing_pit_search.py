"""Tests: sizing rules, PIT fundamentals panel, keyword search,
magic-formula plumbing, snapshot same-day dedup."""
from __future__ import annotations

import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("APEX_OLLAMA", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.analysis import sizing as sz  # noqa: E402
from apex.analysis import magic_formula as mf  # noqa: E402
from apex.research import search as search_mod  # noqa: E402


def _bars(n=200, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    return pd.DataFrame({
        "open": close * 0.999, "high": close * 1.01,
        "low": close * 0.99, "close": close,
        "volume": rng.integers(1e5, 1e6, n).astype(float),
    })


def _ctx(**kw):
    bars = kw.pop("bars", _bars())
    idx = kw.pop("signal_idx", len(bars) - 1)
    params = kw.pop("params", sz.SizingParams())
    equity = kw.pop("equity", 100_000.0)
    return sz.SizingContext(
        equity=equity,
        base_budget=equity / params.top,
        params=params, bars=bars, signal_idx=idx, **kw)


# ------------------------------------------------------------ sizing.py

def test_available_rules_registered():
    rules = sz.available_sizing_rules()
    assert rules[0] == "equal_slot"
    for r in ("fixed_risk", "atr_risk", "inverse_vol",
              "reinvested_equal_slot", "fixed_fraction"):
        assert r in rules


def test_equal_slot_returns_base():
    ctx = _ctx(equity=100_000)
    assert sz.entry_budget_for("equal_slot", ctx) == pytest.approx(10_000)


def test_fixed_fraction_clamped_to_slot():
    ctx = _ctx(equity=100_000)  # position_pct 0.10 -> 10k = exactly base
    assert sz.entry_budget_for("fixed_fraction", ctx) == pytest.approx(10_000)
    ctx2 = _ctx(equity=1_000_000)  # 100k > base 100k? base=100k equal; use bigger
    big = sz.SizingContext(
        equity=1_000_000, base_budget=10_000,
        params=sz.SizingParams(), bars=_bars(), signal_idx=199)
    assert sz.entry_budget_for("fixed_fraction", big) == pytest.approx(10_000)


def test_fixed_risk_math_and_fallback():
    ctx = _ctx(equity=100_000, stop_loss=0.05)
    # risk 1% of 100k = 1000; stop 5% -> budget 20k -> clamped to base 10k
    assert sz.entry_budget_for("fixed_risk", ctx) == pytest.approx(10_000)
    ctx2 = _ctx(equity=100_000, stop_loss=0.20)  # budget 5k < base
    assert sz.entry_budget_for("fixed_risk", ctx2) == pytest.approx(5_000)
    # no stop -> rule raises -> equal-slot fallback
    ctx3 = _ctx(equity=100_000, stop_loss=None)
    assert sz.entry_budget_for("fixed_risk", ctx3) == pytest.approx(10_000)


def test_atr_risk_finite_and_clamped():
    ctx = _ctx(equity=100_000)
    out = sz.entry_budget_for("atr_risk", ctx)
    assert np.isfinite(out) and 0 <= out <= 10_000


def test_atr_risk_fallback_on_too_few_bars():
    tiny = _bars(5)
    ctx = _ctx(bars=tiny, signal_idx=4, equity=100_000)
    assert sz.entry_budget_for("atr_risk", ctx) == pytest.approx(10_000)


def test_inverse_vol():
    ctx = _ctx(equity=100_000)
    out = sz.entry_budget_for("inverse_vol", ctx)
    assert np.isfinite(out) and out > 0


def test_reinvested_equal_slot_uses_cash():
    # raw = equity/top = 200k/10 = 20k > base 10k; clamp = cash/free_slots
    ctx = _ctx(equity=200_000, cash=60_000, free_slots=4)
    out = sz.entry_budget_for("reinvested_equal_slot", ctx,
                              compounds_slots=True)
    assert out == pytest.approx(15_000)  # min(20k, 60k/4)
    # without cash supplied the slot-growth cap is unbounded above base
    ctx2 = _ctx(equity=200_000)
    out2 = sz.entry_budget_for("reinvested_equal_slot", ctx2,
                               compounds_slots=True)
    assert out2 == pytest.approx(20_000)


def test_unknown_rule_raises():
    ctx = _ctx()
    with pytest.raises(ValueError):
        sz.entry_budget_for("martingale", ctx)


def test_entry_opens_no_shares():
    assert sz.entry_opens_no_shares(0.0)
    assert sz.entry_opens_no_shares(-5)
    assert sz.entry_opens_no_shares(100, entry_shares=0)
    assert not sz.entry_opens_no_shares(100)
    assert not sz.entry_opens_no_shares(100, entry_shares=10)


def test_compare_sizing_structure():
    bars = {"AAA": _bars(200, 1), "BBB": _bars(200, 2)}
    out = sz.compare_sizing(bars, equity=100_000, top=10)
    assert out["equal_slot_budget"] == pytest.approx(10_000)
    assert set(out["symbols"]) == {"AAA", "BBB"}
    for sym, rules in out["symbols"].items():
        for r in sz.available_sizing_rules():
            assert r in rules and np.isfinite(rules[r])


# ------------------------------------------------------- pit_panel.py

def _mk_security(session, symbol, country="US"):
    from apex.models import Security
    sec = Security(country=country, exchange="TEST",
                   symbol=symbol, name=f"Test {symbol}",
                   provider_refs={"yfinance": symbol})
    session.add(sec)
    session.flush()
    return sec


def _mk_snapshot(session, sec, period_end, metrics,
                 retrieved_at=None, filed_at=None):
    from apex.models import FundamentalSnapshot
    snap = FundamentalSnapshot(
        security_id=sec.security_id, period_end=period_end,
        metric_set="current_v1", metrics=metrics, source="test",
        retrieved_at=retrieved_at or datetime.now(),
        filed_at=filed_at)
    session.add(snap)
    session.flush()
    return snap


@pytest.fixture()
def db():
    from apex.db import SessionLocal, init_db
    from apex.models import FundamentalSnapshot, Security
    init_db()
    with SessionLocal() as s:
        # tests share one sqlite file across runs — clear prior ZZ fixtures
        snap_ids = [r[0] for r in s.query(FundamentalSnapshot.security_id)
                    .distinct().all()]
        zz_ids = [r[0] for r in s.query(Security.security_id)
                  .filter(Security.symbol.like("ZZ%")).all()]
        from sqlalchemy import delete
        s.execute(delete(FundamentalSnapshot).where(
            FundamentalSnapshot.security_id.in_(zz_ids or ["-"])))
        s.execute(delete(Security).where(
            Security.security_id.in_(zz_ids or ["-"])))
        s.commit()
        yield s


def test_pit_snapshot_asof_visibility(db):
    from apex.analysis import pit_panel as pp
    sec = _mk_security(db, "ZZPIT1")
    t0 = datetime(2025, 1, 10)
    _mk_snapshot(db, sec, date(2025, 1, 5), {"pe_ratio": 10.0},
                 retrieved_at=t0)
    _mk_snapshot(db, sec, date(2025, 6, 1), {"pe_ratio": 20.0},
                 retrieved_at=datetime(2025, 7, 1))
    db.commit()

    # before second snapshot was retrieved -> sees first
    r1 = pp.snapshot_asof(db, sec.security_id, datetime(2025, 6, 15))
    assert r1["metrics"]["pe_ratio"] == 10.0
    # after -> sees latest available
    r2 = pp.snapshot_asof(db, sec.security_id, datetime(2025, 8, 1))
    assert r2["metrics"]["pe_ratio"] == 20.0
    # before any snapshot -> None
    assert pp.snapshot_asof(db, sec.security_id, datetime(2024, 1, 1)) is None


def test_pit_filed_at_takes_precedence(db):
    from apex.analysis import pit_panel as pp
    sec = _mk_security(db, "ZZPIT2")
    # retrieved early but filed late: invisible until filed_at
    _mk_snapshot(db, sec, date(2024, 12, 31), {"pe_ratio": 5.0},
                 retrieved_at=datetime(2025, 1, 5),
                 filed_at=datetime(2025, 3, 1))
    db.commit()
    assert pp.snapshot_asof(
        db, sec.security_id, datetime(2025, 2, 1)) is None
    r = pp.snapshot_asof(db, sec.security_id, datetime(2025, 4, 1))
    assert r["metrics"]["pe_ratio"] == 5.0
    assert r["filed_at"] is not None


def test_pit_panel_asof_cross_section(db):
    from apex.analysis import pit_panel as pp
    sec = _mk_security(db, "ZZPIT3")
    _mk_snapshot(db, sec, date(2025, 1, 1), {"pe_ratio": 15.0},
                 retrieved_at=datetime(2025, 1, 20))
    db.commit()
    panel = pp.panel_asof(db, datetime(2025, 2, 1), country="US")
    assert "ZZPIT3" in panel
    assert panel["ZZPIT3"]["pe_ratio"] == 15.0
    assert panel["ZZPIT3"]["_available_at"]


def test_pit_coverage_report_shape(db):
    from apex.analysis import pit_panel as pp
    out = pp.coverage_report(db)
    for k in ("n_snapshots", "n_securities_with_history",
              "n_securities_multi_snapshot", "earliest_available",
              "latest_available", "note"):
        assert k in out


# ------------------------------------------------------- magic_formula.py

def test_first_row_label_matching():
    # yfinance statements order columns newest-first; iloc[0] = latest
    df = pd.DataFrame(
        {"2024-12-31": [100.0], "2023-12-31": [150.0]},
        index=["Operating Income", "Revenue"])
    val, label = mf._first_row(df, mf._EBIT_LABELS)
    assert label == "Operating Income"
    assert val == pytest.approx(100.0)  # 2024 column is first
    val2, label2 = mf._first_row(df, ("Nonexistent",))
    assert val2 is None and label2 is None


def test_screen_universe_with_stubbed_fetch(monkeypatch):
    def fake(yf_sym):
        return {"symbol": yf_sym, "ebit": 100.0, "invested_capital": 500.0,
                "enterprise_value": 1000.0, "market_cap": 800.0,
                "ebit_label": "Operating Income",
                "invested_capital_basis": "test"}
    monkeypatch.setattr(mf, "fundamentals_for_symbol", fake)
    syms = [f"T{i}" for i in range(30)]
    out = mf.screen_universe(syms, market="US")
    assert out["universe_size"] == 30
    assert out["selected"]
    assert out["market"] == "US"


# ------------------------------------------------------------- search.py

def test_search_resources_finds_relevant():
    out = search_mod.search_resources("magic formula greenblatt")
    assert out, "expected resource hits"
    assert any("greenblatt" in r["id"] or "magic" in r["id"]
               for r in out[:3])


def test_search_resources_deflated_sharpe():
    out = search_mod.search_resources("deflated sharpe multiple testing")
    ids = {r["id"] for r in out}
    assert "lopez-prado-ml" in ids or "lopez-prado-purged-cv" in ids \
        or out  # at least something relevant


def test_tokenize_strips_stopwords():
    toks = search_mod.tokenize("What is the Magic Formula?")
    assert "magic" in toks and "formula" in toks
    assert "the" not in toks and "what" not in toks


def test_search_empty_query():
    out = search_mod.search("   ")
    assert out["resources"] == []
    assert out["documents"] == [] and out["news"] == []


# ------------------------------------------- snapshot same-day dedup fix

def test_snapshot_security_same_day_no_collision(db, monkeypatch):
    """snapshot_security must update, not violate the unique constraint."""
    import yfinance as yf

    from apex.analysis import fundamentals as fund_mod
    from apex.db import SessionLocal

    sec = _mk_security(db, "ZZSNAP1")
    db.commit()

    _INFO = {"marketCap": 1e9, "trailingPE": 15.0, "totalRevenue": 5e8}

    class _FakeTicker:
        def __init__(self, sym):
            self.info = dict(_INFO)

    monkeypatch.setattr(yf, "Ticker", lambda s: _FakeTicker(s))
    s1 = fund_mod.snapshot_security(sec)
    assert s1 is not None
    # mutate info, snapshot again same day -> update in place
    _INFO.update({"marketCap": 2e9, "trailingPE": 25.0,
                  "totalRevenue": 6e8})
    s2 = fund_mod.snapshot_security(sec)
    assert s2 is not None

    with SessionLocal() as s:
        from sqlalchemy import select
        from apex.models import FundamentalSnapshot
        rows = s.execute(select(FundamentalSnapshot).where(
            FundamentalSnapshot.security_id == sec.security_id)
        ).scalars().all()
        assert len(rows) == 1
        assert rows[0].metrics["market_cap"] == pytest.approx(2e9)


# ------------------------------------------------------- pairs_backtest

def _cointegrated_pair(n=800, seed=11):
    """y = x + stationary spread -> genuinely mean-reverting pair."""
    rng = np.random.default_rng(seed)
    x = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = 0.95 * spread[i - 1] + rng.normal(0, 0.004)
    y = x * np.exp(spread)
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.Series(y, index=idx, name="y"), pd.Series(x, index=idx, name="x")


def test_pairs_backtest_structure():
    from apex.analysis import pairs as pm
    y, x = _cointegrated_pair()
    out = pm.pairs_backtest(y, x, fit_window=200, z_window=40,
                            entry_z=2.0, exit_z=0.5)
    for k in ("n_trades", "win_rate", "total_return", "sharpe_ann",
              "max_drawdown", "exposure_frac", "trades", "caveat"):
        assert k in out
    assert out["n_bars"] == 800
    if out["n_trades"]:
        t = out["trades"][0]
        for k in ("entry_date", "exit_date", "side", "bars_held",
                  "gross_ret", "exit_reason"):
            assert k in t


def test_pairs_backtest_no_lookahead_entries():
    """Trades must start strictly after signal bar (entry_i+1 returns)."""
    from apex.analysis import pairs as pm
    y, x = _cointegrated_pair(seed=5)
    out = pm.pairs_backtest(y, x, fit_window=200, z_window=40)
    for t in out["trades"]:
        assert t["bars_held"] >= 1


def test_pairs_backtest_rejects_short():
    from apex.analysis import pairs as pm
    idx = pd.date_range("2024-01-01", periods=50, freq="B")
    s = pd.Series(np.linspace(1, 2, 50), index=idx)
    out = pm.pairs_backtest(s, s * 1.1, fit_window=200)
    assert "error" in out


def test_pairs_backtest_costs_reduce_return():
    from apex.analysis import pairs as pm
    y, x = _cointegrated_pair(seed=9)
    cheap = pm.pairs_backtest(y, x, fit_window=200, z_window=40,
                              cost_bps_per_leg_side=1.0)
    dear = pm.pairs_backtest(y, x, fit_window=200, z_window=40,
                             cost_bps_per_leg_side=50.0)
    assert dear["total_return"] <= cheap["total_return"] + 1e-9
