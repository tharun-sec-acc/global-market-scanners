"""Tests for econometric diagnostics — synthetic series, known truth."""
from __future__ import annotations

import numpy as np
import pandas as pd

from apex.ml import econometrics as ec


def _rw(n=600, seed=0):
    rng = np.random.RandomState(seed)
    return np.cumsum(rng.randn(n))


def _ou(n=600, seed=1, phi=0.9):
    rng = np.random.RandomState(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = x[i - 1] + phi * (50 - x[i - 1]) + rng.randn() * 2
    return x


def test_hurst_bounds_and_error():
    h = ec.hurst(_rw())
    assert "hurst" in h and 0 < h["hurst"] < 1.5
    assert "error" in ec.hurst([1, 2, 3])


def test_adf_unit_root_not_rejected():
    r = ec.adf_test(_rw())
    # random walk should NOT reject unit root at 5%
    assert r["stationary_5pct"] is False
    assert r["pvalue"] > 0.05


def test_adf_stationary_rejected():
    rng = np.random.RandomState(3)
    r = ec.adf_test(rng.randn(600))
    assert r["stationary_5pct"] is True


def test_kpss_structure():
    r = ec.kpss_test(_rw())
    assert "kpss_stat" in r and "pvalue" in r
    assert "error" in ec.kpss_test([1.0, 2.0])


def test_ou_halflife_mean_reverting():
    r = ec.ou_halflife(_ou())
    assert r["halflife_bars"] is not None
    assert r["halflife_bars"] < 10  # phi=0.9 → fast reversion
    rw = ec.ou_halflife(_rw())
    # random walk: b>=0 or huge half-life — either honest answer ok
    assert "error" in rw or rw.get("halflife_bars") is None \
        or rw["halflife_bars"] > 100


def test_ljung_box_runs():
    r = ec.ljung_box(_rw())
    assert "lb_stat" in r


def test_diagnose_series_completeness():
    out = ec.diagnose_series(_rw())
    assert set(out) == {"hurst", "adf", "kpss", "ou_halflife",
                        "ljung_box"}


def test_hurst_panel():
    dates = pd.date_range("2024-01-01", periods=300, freq="B")
    panel = pd.DataFrame({
        "AAA": _rw(300, 0), "BBB": _ou(300, 1),
    }, index=dates)
    out = ec.hurst_panel(panel)
    assert set(out.index) == {"AAA", "BBB"}
    assert out.loc["AAA", "hurst"] != out.loc["BBB", "hurst"]
