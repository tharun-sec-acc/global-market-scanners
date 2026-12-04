"""Tests for the §7 feature-factory expansion (v2 feature set)."""
from __future__ import annotations

import os
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from apex.ml import features as fm  # noqa: E402
from apex.ml import contracts  # noqa: E402


def _bars(n=400, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    # asymmetric H/L so Chaikin MFV is non-degenerate
    return pd.DataFrame({
        "date": pd.date_range("2023-01-02", periods=n, freq="B"),
        "open": close * (1 + rng.normal(0, 0.003, n)),
        "high": close * (1 + np.abs(rng.normal(0, 0.006, n))),
        "low": close * (1 - np.abs(rng.normal(0, 0.006, n))),
        "close": close,
        "volume": rng.integers(1e5, 5e5, n).astype(float),
    })


def test_feature_count_and_registry_coverage():
    assert len(fm.ALL_FEATURES) == 54
    # every feature has a registry spec with a sensible block
    for name in fm.ALL_FEATURES:
        spec = contracts.FEATURE_SPECS[name]
        assert spec["block"] in {
            "price", "volatility", "volume", "technical", "fundamental"}
        assert spec["formula"]


def test_new_features_populated():
    f = fm.features_for_symbol(_bars())
    assert list(f.columns) == fm.ALL_FEATURES
    for name in ("parkinson_21", "gk_21", "rsi_14", "adx_14",
                 "bb_pct_20", "stoch_k_14", "donchian_pos_20",
                 "mom_accel_21", "price_efficiency_20", "reversal_5d",
                 "vol_adj_mom_63", "downside_dev_21", "skew_63",
                 "kurt_63", "es_5pct_63", "max_dd_63",
                 "ad_slope_20", "vol_price_corr_20",
                 "macd_hist_pct"):
        assert f[name].notna().sum() > 250, name


def test_new_features_causal():
    """Truncating future bars must not change earlier feature values."""
    df = _bars(300)
    full = fm.features_for_symbol(df)
    trunc = fm.features_for_symbol(df.iloc[:250])
    common = full.index.intersection(trunc.index)
    for name in ("es_5pct_63", "adx_14", "ad_slope_20",
                 "price_efficiency_20", "gk_21", "max_dd_63",
                 "vol_price_corr_20"):
        pd.testing.assert_series_equal(
            full.loc[common, name], trunc.loc[common, name],
            check_names=False)


def test_indicator_ranges():
    f = fm.features_for_symbol(_bars())
    last = f.iloc[-1]
    # bounded indicators stay in range on real-ish data
    assert 0 <= last["rsi_14"] <= 1.0
    assert 0 <= last["stoch_k_14"] <= 1.0
    assert 0 <= last["adx_14"] <= 1.0
    # expected shortfall of daily returns is negative (tail losses)
    assert last["es_5pct_63"] < 0
    # max drawdown is <= 0
    assert last["max_dd_63"] <= 0
    # efficiency ratio in [0,1]
    assert 0 <= last["price_efficiency_20"] <= 1.0


def test_adx_and_stochastic_units():
    from apex.analysis import technical as tech
    df = _bars(200)
    a = tech.adx(df, 14)
    assert a.notna().sum() > 100
    assert ((a.dropna() >= 0) & (a.dropna() <= 100)).all()
    k = tech.stochastic(df, 14)
    assert ((k.dropna() >= 0) & (k.dropna() <= 100)).all()


def test_feature_set_version_bumped():
    assert contracts.FEATURE_SET_VERSION == "2"
    v = contracts.feature_set_version()
    assert len(v) == 12
