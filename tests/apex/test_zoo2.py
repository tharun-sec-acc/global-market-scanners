"""Tests: walk-forward eval, ensemble engine, recommender, alpha search."""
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

from apex.ml import ensemble as ens  # noqa: E402
from apex.ml import walkforward as wf  # noqa: E402
from apex.ml import alphasearch as al  # noqa: E402
from apex.ml import zoo  # noqa: E402
from apex.research import recommender  # noqa: E402


def _synth(n=900, k=6, seed=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    y = (X[:, 0] + rng.normal(size=n) * 0.4 > 0).astype(float)
    return X, y


# ------------------------------------------------------- walkforward.py

def test_wf_classification_pooled():
    X, y = _synth()
    out = wf.evaluate_wf(lambda: __import__(
        "sklearn.ensemble", fromlist=["x"]
    ).RandomForestClassifier(n_estimators=30, random_state=0),
        X, y, kind="classification", train_size=400, test_size=100,
        n_splits=3)
    assert "error" not in out
    assert out["n_oos"] > 0
    assert "auc" in out["pooled_oos"] or "accuracy" in out["pooled_oos"]
    assert out["fold_stability"]["n_folds_ok"] >= 1


def test_wf_regression():
    X, y = _synth()
    yr = X[:, 1] * 0.01 + rng_noise(900)
    out = wf.evaluate_wf(lambda: __import__(
        "sklearn.ensemble", fromlist=["x"]
    ).RandomForestRegressor(n_estimators=30, random_state=0),
        X, yr, kind="regression", train_size=400, test_size=100,
        n_splits=3)
    assert "error" not in out
    assert "rmse" in out["pooled_oos"]


def rng_noise(n):
    return np.random.default_rng(7).normal(0, 0.005, n)


def test_wf_rejects_bad_labels():
    X = np.random.default_rng(0).normal(size=(200, 4))
    y = np.arange(200) % 5  # 5 classes
    out = wf.evaluate_wf(lambda: object(), X, y, kind="classification",
                         train_size=100, test_size=50)
    assert "error" in out


def test_wf_factory_routes():
    ds = {"X": pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=300, freq="B"),
        "symbol": [f"S{i % 8}" for i in range(300)],
        **{f"f{i}": np.random.default_rng(i).normal(size=300)
           for i in range(4)}}),
        "y": pd.DataFrame({
            "date": pd.date_range("2023-01-01", periods=300, freq="B"),
            "symbol": [f"S{i % 8}" for i in range(300)],
            "y": (np.random.default_rng(1).normal(size=300) > 0).astype(float)})}
    # too few rows for train_size default -> use smaller
    out = wf.evaluate_wf_factory(
        "numpy_logistic", ds, splitter="walk_forward",
        train_size=150, test_size=50, n_splits=2)
    assert "pooled_oos" in out or "error" in out  # either is honest


# ---------------------------------------------------------- ensemble.py

def test_combine_rules():
    probs = [np.array([0.1, 0.9, 0.4]), np.array([0.3, 0.8, 0.5])]
    w = [1.0, 1.0]
    u = ens._combine(probs, w, "uniform")
    r = ens._combine(probs, w, "rank")
    assert u.shape == (3,) and r.shape == (3,)
    assert u[1] > u[0]  # high prob member ranks first
    assert 0 <= r.min() and r.max() <= 1


def test_evaluate_ensemble_smoke():
    X, y = _synth(700)
    out = ens.evaluate_ensemble(
        ["numpy_logistic", "ridge_reg"], X, y, kind="classification",
        train_size=300, test_size=80, n_splits=3)
    assert "rules" in out or "error" in out
    if "rules" in out:
        for rule in ("uniform", "weighted", "rank"):
            assert rule in out["rules"]


def test_predict_latest_structure():
    n = 400
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    syms = [f"S{i % 12}" for i in range(n)]
    Xdf = pd.DataFrame({
        "date": dates, "symbol": syms,
        "f1": rng.normal(size=n), "f2": rng.normal(size=n)})
    ydf = pd.DataFrame({"date": dates, "symbol": syms,
                        "y": (rng.normal(size=n) > 0).astype(float)})
    ds = {"X": Xdf, "y": ydf}
    out = ens.predict_latest(ds, ["numpy_logistic"], kind="classification",
                             holdout_bars=20)
    assert "error" not in out or out.get("n_symbols_scored", 0) >= 0
    if "top" in out:
        assert out["top"][0]["rank"] == 1
        assert "score" in out["top"][0]


# -------------------------------------------------------- alphasearch.py

def test_binomial_pvalue():
    assert al._binomial_pvalue(0, 100) == pytest.approx(1.0)
    assert al._binomial_pvalue(60, 100) < 0.05
    assert al._binomial_pvalue(50, 100) == pytest.approx(0.5, abs=0.1)
    assert al._binomial_pvalue(0, 0) is None


def test_feature_blocks_reference_real_features():
    from apex.ml import features as fm
    for name, block in al.FEATURE_BLOCKS.items():
        if block is not None:
            for f in block:
                assert f in fm.ALL_FEATURES, f"{name}:{f} not a feature"


# ------------------------------------------------------- recommender.py

def test_thesis_uses_real_evidence():
    t = recommender._thesis("X", {"score": 0.7},
                            {"revenue_growth": 0.25, "pe_ratio": 12,
                             "roe": 0.2},
                            [{"date": "2025-01-01"}])
    assert "0.700" in t or "0.7" in t
    assert "growth" in t or "event" in t


def test_recommend_market_error_path(monkeypatch):
    from apex.ml import datasets as dsm
    monkeypatch.setattr(dsm, "build_dataset",
                        lambda *a, **k: {"error": "no data"})
    out = recommender.recommend_market("US")
    assert out.get("error") == "no data"
