"""Tests for cross-sectional ranking metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from apex.ml import rankeval as rk


def _panel(n_dates=30, n_syms=20, seed=0, signal=0.5):
    """Synthetic panel: score predicts ret with given strength."""
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n_dates):
        day = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)
        base = rng.randn(n_syms)
        noise = rng.randn(n_syms)
        ret = signal * base + np.sqrt(1 - signal ** 2) * noise
        score = base + rng.randn(n_syms) * 0.3
        for s in range(n_syms):
            rows.append({"date": day, "symbol": f"S{s}",
                         "score": score[s], "ret": ret[s]})
    return pd.DataFrame(rows)


def test_daily_rank_ic_positive_for_signal():
    df = _panel(signal=0.8)
    ics = rk.daily_rank_ic(df)
    assert len(ics) == 30
    assert ics.mean() > 0.3  # strong synthetic signal


def test_daily_rank_ic_zero_for_noise():
    df = _panel(signal=0.0)
    ics = rk.daily_rank_ic(df)
    assert abs(ics.mean()) < 0.15


def test_rank_report_structure():
    out = rk.rank_report(_panel())
    assert out["n_dates"] == 30
    assert out["rank_ic_mean"] is not None
    assert out["ndcg"]["ndcg"] > 0.5
    assert out["top_decile_spread"]["top_decile_spread"] > 0


def test_rank_report_handles_bad_input():
    assert "error" in rk.rank_report(pd.DataFrame({"a": [1]}))
    empty = pd.DataFrame({"date": [], "symbol": [], "score": [],
                          "ret": []})
    out = rk.rank_report(empty)
    assert out["n_rows"] == 0 or "error" in out


def test_ndcg_perfect_ranking():
    # score == ret exactly → NDCG should be ~1.0
    rows = []
    for i in range(10):
        day = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)
        for s in range(15):
            v = s / 15.0
            rows.append({"date": day, "symbol": f"S{s}",
                         "score": v, "ret": v})
    out = rk.ndcg_at_k(pd.DataFrame(rows), k=10)
    assert out["ndcg"] == 1.0


def test_precision_at_k_bounds():
    out = rk.precision_at_k(_panel(), k=5, q=0.5)
    assert 0 <= out["precision_at_k"] <= 1


def test_top_decile_spread_monotonic():
    good = rk.top_decile_spread(_panel(signal=0.9))
    bad = rk.top_decile_spread(_panel(signal=-0.9, seed=1))
    # inverted signal → negative spread
    assert good["top_decile_spread"] > 0
    assert bad["top_decile_spread"] < 0


# ------------------------------------------------- persisted ledger eval

TASK = "ZZ_evalsyn"  # isolated task key — no other test uses it


def test_eval_ensemble_predictions_end_to_end(monkeypatch, tmp_path):
    """Seed ensemble_predictions + price parquets; verify rank metrics."""
    from types import SimpleNamespace
    from apex.analysis import prices as ps
    fake = SimpleNamespace(price_dir=tmp_path / "prices")
    monkeypatch.setattr(ps, "SETTINGS", fake)

    import datetime as dt
    from sqlalchemy import delete
    from apex.db import SessionLocal, init_db
    from apex.models import EnsemblePrediction
    init_db()

    # one snapshot date ~90d ago; 12 symbols; scores predict returns
    as_of = dt.date.today() - dt.timedelta(days=90)
    rng = np.random.RandomState(7)
    syms = [f"ZR{i}" for i in range(12)]
    scores = {s: float(rng.rand()) for s in syms}
    # build price frames: entry at as_of, exit +28d; ret correlates w/ score
    for s in syms:
        drift = 0.0002 + 0.004 * scores[s]
        idx = pd.date_range(as_of - dt.timedelta(days=60),
                            as_of + dt.timedelta(days=60), freq="B")
        close = 100 * np.exp(np.cumsum(
            np.full(len(idx), drift) + rng.normal(0, 0.005, len(idx))))
        df = pd.DataFrame({"date": idx, "open": close, "high": close,
                           "low": close, "close": close,
                           "volume": 1e5})
        ps.save("US", s, df)

    with SessionLocal() as s:
        s.execute(delete(EnsemblePrediction).where(
            EnsemblePrediction.task == TASK))
        for sym in syms:
            s.add(EnsemblePrediction(
                as_of_date=as_of, market="US", symbol=sym,
                task=TASK, horizon="20d",
                model_name="__ensemble__", score=scores[sym]))
        s.commit()

    out = rk.eval_ensemble_predictions("US", task=TASK, horizon="20d")
    assert "error" not in out, out
    assert out["n_scored"] == 12
    assert out["rank_ic_mean"] is not None
    # positive synthetic drift → IC should lean positive
    assert out["rank_ic_mean"] > 0
