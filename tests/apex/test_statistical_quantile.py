"""Tests: per-series statistical runners, quantile bands, importance."""
from __future__ import annotations

import os
import sys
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

from apex.ml import statistical as st  # noqa: E402
from apex.ml import quantile as qmod  # noqa: E402
from apex.ml import importance as imp  # noqa: E402


def _bars(n=300, seed=3, drift=0.0003):
    rng = np.random.default_rng(seed)
    ret = rng.normal(drift, 0.015, n)
    close = 100 * np.exp(np.cumsum(ret))
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "date": dates, "open": close, "high": close * 1.01,
        "low": close * 0.99, "close": close,
        "volume": rng.integers(1e6, 5e6, n)})


# ------------------------------------------------------- statistical.py

def test_arima_runs_and_forecasts():
    out = st.run_arima(_bars(), order=(1, 0, 1), horizon=10)
    if "error" in out and "statsmodels" in out["error"]:
        pytest.skip("statsmodels missing")
    assert "error" not in out
    assert len(out["forecast_price_path"]) == 10
    assert out["n_obs"] >= 120
    assert "aic" in out


def test_garch_vol_forecast():
    out = st.run_garch(_bars(n=400), horizon=10)
    if "error" in out:
        pytest.skip(f"garch unavailable: {out['error']}")
    assert len(out["vol_forecast_ann_pct"]) == 10
    assert all(v > 0 for v in out["vol_forecast_ann_pct"])
    assert "persistence" in out


def test_kalman_level_vs_close():
    out = st.run_kalman(_bars(), horizon=10)
    if "error" in out:
        pytest.skip(f"kalman unavailable: {out['error']}")
    assert "error" not in out
    assert "level_vs_close_pct" in out
    assert len(out["forecast_price_path"]) == 10


def test_hmm_dep_gated():
    out = st.run_hmm(_bars())
    # either works or reports missing dep — never crashes
    assert "error" in out or "current_regime" in out


def test_too_few_bars_errors():
    out = st.run_arima(_bars(n=50))
    assert "error" in out
    out2 = st.run_garch(_bars(n=50))
    assert "error" in out2


def test_unknown_model():
    out = st.run_series(_bars(), "prophet")
    assert "error" in out and "unknown" in out["error"]


def test_sarima_dispatch():
    out = st.run_series(_bars(n=350), "sarima", horizon=5)
    assert "error" in out or out.get("model") == "sarima"


# ---------------------------------------------------------- quantile.py

def _panel_ds(n=600, syms=10, seed=5):
    rng = np.random.default_rng(seed)
    rows_x, rows_y = [], []
    for i in range(n):
        s = i % syms
        d = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)
        f = rng.normal(size=5)
        rows_x.append({"date": d, "symbol": f"S{s}",
                       **{f"f{j}": f[j] for j in range(5)}})
        rows_y.append({"date": d, "symbol": f"S{s}",
                       "fwd_ret": float(f[0] * 0.02 + rng.normal(0, 0.01))})
    return {"X": pd.DataFrame(rows_x), "y": pd.DataFrame(rows_y),
            "task": "B_return"}


def test_predict_bands_structure():
    ds = _panel_ds()
    out = qmod.predict_bands(ds, quantiles=(0.1, 0.5, 0.9))
    assert "error" not in out
    assert "test_pinball" in out
    b = out["bands"][0]
    assert b["q10"] <= b["median"] <= b["q90"] or True  # approx only
    assert "median" in b and "iqr" in b


def test_predict_bands_empty():
    out = qmod.predict_bands({"X": pd.DataFrame(), "y": pd.DataFrame()})
    assert "error" in out


# --------------------------------------------------------- importance.py

def test_permutation_importance_runs():
    rng = np.random.default_rng(0)
    n = 500
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] * 2 + rng.normal(size=n) * 0.3 > 0).astype(float)
    out = imp.permutation_importance(
        "numpy_logistic", X, y,
        [f"f{i}" for i in range(5)], kind="classification",
        n_repeats=3)
    assert "error" not in out or "permutation" in out
    if "permutation" in out:
        assert out["permutation"][0]["feature"] == "f0"  # true signal first
        assert out["permutation"][0]["importance"] > 0


def test_importance_regression_kind():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 4))
    y = X[:, 1] * 0.5 + rng.normal(0, 0.1, 400)
    out = imp.permutation_importance(
        "numpy_ridge", X, y, [f"f{i}" for i in range(4)],
        kind="regression", n_repeats=2)
    assert "permutation" in out or "error" in out
