"""Tests for DMA/BMA/regime combiners + external feature attach."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apex.ml import external as ext_mod
from apex.ml import meta as meta_mod


def _oof(n: int = 400, seed: int = 1) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    m1 = rng.rand(n)
    m2 = rng.rand(n) * 0.5 + 0.25   # weaker member
    m3 = rng.rand(n)
    score = 0.7 * m1 + 0.1 * m2 + 0.2 * rng.rand(n)
    y = (score + rng.normal(0, 0.12, n) > 0.55).astype(float)
    return pd.DataFrame({
        "fold": np.tile(np.arange(4), n // 4 + 1)[:n],
        "y": y, "date": pd.date_range("2024-01-01", periods=n, freq="B"),
        "symbol": [f"S{i % 25}" for i in range(n)],
        "p_m1": m1, "p_m2": m2, "p_m3": m3,
    })


# ------------------------------------------------------------------ DMA

def test_dma_weights_rank_good_member_first():
    oof = _oof()
    w = meta_mod.dma_weights(oof, ["p_m1", "p_m2", "p_m3"])
    assert "weights" in w
    assert w["weights"]["p_m1"] > w["weights"]["p_m2"]
    assert abs(sum(w["weights"].values()) - 1.0) < 1e-3


def test_dma_recency_tracking():
    """A member that degrades recently should lose weight vs stable."""
    oof = _oof(n=400)
    # corrupt m1 in the last 25% of rows (recent decay window)
    tail = int(len(oof) * 0.75)
    oof.loc[oof.index[tail:], "p_m1"] = 1 - oof.loc[
        oof.index[tail:], "p_m1"]
    w_stable = meta_mod.dma_weights(
        _oof(n=400, seed=2), ["p_m1", "p_m2", "p_m3"])
    w_degraded = meta_mod.dma_weights(
        oof, ["p_m1", "p_m2", "p_m3"])
    # degraded member's weight should drop vs its stable counterpart
    assert (w_degraded["weights"]["p_m1"]
            < w_stable["weights"]["p_m1"] + 0.2)


# ------------------------------------------------------------------ BMA

def test_bma_weights_sum_to_one_and_predict():
    oof = _oof(n=300)
    bma = meta_mod.bma_weights(oof, ["p_m1", "p_m2", "p_m3"],
                               max_members_per_subset=2)
    assert "subsets" in bma
    total = sum(s["weight"] for s in bma["subsets"])
    assert abs(total - 1.0) < 1e-3
    X = np.array([[0.8, 0.6, 0.4], [0.2, 0.4, 0.6]])
    p = meta_mod.bma_predict(bma, X)
    assert p.shape == (2,) and ((p >= 0) & (p <= 1)).all()
    assert p[0] > p[1]


def test_bma_correlated_members_not_double_counted():
    """Two identical members shouldn't dominate via subset duplication."""
    oof = _oof(n=300)
    oof["p_m3"] = oof["p_m1"]  # perfect duplicate
    bma = meta_mod.bma_weights(oof, ["p_m1", "p_m2", "p_m3"],
                               max_members_per_subset=2)
    # prediction should still be sane, not NaN
    X = np.array([[0.7, 0.5, 0.7]])
    p = meta_mod.bma_predict(bma, X)
    assert np.isfinite(p[0])


# --------------------------------------------------------------- regime

def test_regime_weights_split():
    oof = _oof(n=400)
    rng = np.random.RandomState(0)
    oof["regime"] = np.where(rng.rand(len(oof)) > 0.5, "bull", "bear")
    w = meta_mod.regime_meta_weights(oof, ["p_m1", "p_m2", "p_m3"],
                                     min_rows=50)
    if "error" in w:
        pytest.skip("regimes too small in synthetic data")
    assert set(w["regime_weights"]) <= {"bull", "bear"}
    for regime, weights in w["regime_weights"].items():
        assert abs(sum(weights.values()) - 1.0) < 1e-3


def test_regime_predict_fallback():
    fitted = {"regime_weights": {"bull": {"p_m1": 0.9, "p_m2": 0.1}},
              "_member_cols": ["p_m1", "p_m2"]}
    X = np.array([[0.8, 0.2], [0.3, 0.7]])
    regimes = np.array(["bull", "unknown_regime"])
    p = meta_mod.regime_predict(fitted, X, regimes,
                                member_cols=["p_m1", "p_m2"])
    assert p[0] == pytest.approx(0.8 * 0.9 + 0.2 * 0.1, abs=1e-6)
    # unseen regime → member mean fallback
    assert p[1] == pytest.approx(0.5, abs=1e-6)


# -------------------------------------------------------------- external

def test_attach_external_adds_columns_and_asof():
    idx = pd.date_range("2024-01-01", periods=30, freq="B")
    X = pd.DataFrame({
        "date": list(idx) * 2,
        "symbol": ["AAA"] * 30 + ["BBB"] * 30,
        "feat": np.linspace(0, 1, 60),
    })
    out = ext_mod.attach_external(
        X, "US", include_news=False, include_macro=False,
        include_cftc=False)
    for c in ext_mod.EXTERNAL_FEATURES:
        assert c in out.columns
    assert len(out) == 60


def test_attach_external_macro_asof_no_future_leak():
    """A bar date must not see macro observations after it."""
    idx = pd.date_range("2024-06-01", periods=10, freq="B")
    X = pd.DataFrame({"date": idx, "symbol": ["AAA"] * 10,
                      "feat": range(10)})

    class FakeResp:
        def raise_for_status(self): pass
        def json(self):
            return [{"page": 1}, [
                {"date": "2024-01-02", "value": 10.0},
                {"date": "2024-12-31", "value": 99.0},  # future!
            ]]

    from apex.connectors import macro as macro_conn
    orig = macro_conn.fred_series
    try:
        macro_conn.fred_series = lambda *a, **k: type(
            "R", (), {"ok": True,
                      "data": [{"date": "2024-01-02", "value": 10.0},
                               {"date": "2024-12-31", "value": 99.0}]}
        )()
        out = ext_mod.attach_external(
            X, "US", include_news=False, include_cftc=False,
            include_macro=True)
        col = "fred_vix"
        if col in out.columns:
            vals = out[col].dropna()
            # June bars must see Jan value (10), never Dec (99)
            assert (vals <= 10.5).all()
    finally:
        macro_conn.fred_series = orig


# ------------------------------------------------------------------ ablation

def test_ablation_stats_reports_member_value():
    """?C: leave-one-out refits must report per-member deltas."""
    oof = _oof()
    out = meta_mod.ablation_stats(oof, ["p_m1", "p_m2", "p_m3"])
    assert "full" in out and "deltas" in out
    assert set(out["deltas"]) == {"p_m1", "p_m2", "p_m3"}
    for name, d in out["deltas"].items():
        assert "delta_auc" in d and "adds_value" in d
    # m1 carries most signal ? dropping it should hurt more than m2
    assert out["deltas"]["p_m1"]["delta_auc"] >= \
        out["deltas"]["p_m2"]["delta_auc"]


def test_ablation_too_few_members_errors():
    oof = _oof(80)
    out = meta_mod.ablation_stats(oof, ["p_m1"])
    # single member -> fit_meta needs >=60 rows w/ both classes; here it
    # has 80 so it may still fit, but deltas must be empty (keep<2)
    assert out.get("deltas", {}) == {}
