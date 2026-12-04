"""Tests: feature store, task labels, dataset assembly, model zoo."""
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

from apex.ml import features as fm  # noqa: E402
from apex.ml import tasks as tm  # noqa: E402
from apex.ml import zoo  # noqa: E402


def _bars(n=400, seed=1, drift=0.0004):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.012, n)))
    return pd.DataFrame({
        "date": pd.date_range("2023-01-02", periods=n, freq="B"),
        "open": close * 0.999, "high": close * 1.008,
        "low": close * 0.992, "close": close,
        "volume": rng.integers(1e5, 5e5, n).astype(float),
    })


# ---------------------------------------------------------- features.py

def test_features_columns_and_coverage():
    feat = fm.features_for_symbol(_bars())
    assert list(feat.columns) == fm.ALL_FEATURES
    # warmup rows are NaN but later rows populated
    assert feat["ret_21d"].notna().sum() > 300
    assert feat["rv_21d"].notna().sum() > 300
    assert feat["rvol_20d"].notna().sum() > 300


def test_features_causal_no_future():
    """Feature at bar t must not change if future bars are truncated."""
    df = _bars(300)
    full = fm.features_for_symbol(df)
    trunc = fm.features_for_symbol(df.iloc[:250])
    common = full.index.intersection(trunc.index)
    pd.testing.assert_series_equal(
        full.loc[common, "ret_21d"], trunc.loc[common, "ret_21d"])
    pd.testing.assert_series_equal(
        full.loc[common, "rv_63d"], trunc.loc[common, "rv_63d"])


def test_build_panel_stacks_symbols():
    frames = {"AAA": _bars(300, 1), "BBB": _bars(300, 2)}
    panel = fm.build_panel(frames)
    assert set(panel["symbol"]) == {"AAA", "BBB"}
    assert {"date", "symbol"} <= set(panel.columns)
    cov = fm.feature_coverage(panel)
    assert cov["n_symbols"] == 2 and cov["n_rows"] > 0


# ------------------------------------------------------------- tasks.py

def _panel(n=300, syms=("A", "B", "C"), seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-02", periods=n, freq="B")
    data = {}
    for s in syms:
        data[s] = 100 * np.exp(np.cumsum(
            rng.normal(0.0003, 0.01, n)))
    return pd.DataFrame(data, index=idx)


def test_forward_returns_direction():
    px = pd.DataFrame({"A": [100, 110, 121]},
                      index=pd.date_range("2024-01-01", periods=3))
    fwd = tm.forward_returns(px, 1)
    assert fwd.loc[fwd.index[0], "A"] == pytest.approx(0.10)
    assert np.isnan(fwd.iloc[-1, 0])  # no future bar at the end


def test_task_b_return_labels():
    px = _panel(200)
    y = tm.task_b_return(px, "20d")
    assert isinstance(y, pd.Series)
    assert y.index.names == ["date", "symbol"]
    assert y.notna().sum() > 0


def test_task_c_outperform_binary():
    px = _panel(200)
    bench = px["A"] * 1.001  # benchmark slightly above A
    y = tm.task_c_outperform(px, bench, "20d")
    assert set(y.dropna().unique()).issubset({0.0, 1.0})


def test_task_a_rank_bounds():
    px = _panel(200)
    bench = px.mean(axis=1)
    y = tm.task_a_rank(px, bench, "20d")
    vals = y.dropna()
    assert vals.min() >= 0 and vals.max() <= 1.0
    # rank should vary cross-sectionally
    assert vals.nunique() > 2


def test_task_d_downside_two_targets():
    px = _panel(200)
    out = tm.task_d_downside(px, "20d")
    assert set(out) == {"p_neg", "shortfall"}
    assert set(out["p_neg"].dropna().unique()).issubset({0.0, 1.0})
    assert (out["shortfall"].dropna() <= 0).all()


def test_task_e_trend_binary():
    px = _panel(200)
    y = tm.task_e_trend(px)
    assert set(y.dropna().unique()).issubset({0.0, 1.0})


def test_task_f_event_abnormal():
    px = _panel(200, syms=("A", "B", "C", "D", "E"))
    events = {"A": [str(px.index[100].date())]}
    y = tm.task_f_event(px, events, pre=3, post=3)
    assert len(y) == 1
    assert y.index.names == ["date", "symbol"]


# ---------------------------------------------------------- datasets.py

def test_build_dataset_end_to_end(monkeypatch):
    from apex.ml import datasets as dsm
    frames = {f"S{i}": _bars(350, seed=i) for i in range(8)}
    monkeypatch.setattr(dsm, "load_universe_frames",
                        lambda *a, **k: frames)
    idx = dsm.close_panel(frames).index
    bench = pd.Series(100 * np.exp(np.cumsum(
        np.random.default_rng(9).normal(0.0003, 0.01, len(idx)))),
        index=idx)
    monkeypatch.setattr(dsm, "benchmark_series",
                        lambda *a, **k: bench)
    ds = dsm.build_dataset("US", "C_outperform", horizon="20d",
                           limit=8, min_bars=300)
    assert "error" not in ds
    assert ds["n_rows"] > 100
    assert ds["X"].shape[1] >= len(fm.PRICE_FEATURES)
    assert ds["y"].shape[0] == ds["X"].shape[0]
    # labels are binary for task C
    assert set(ds["y"]["y"].dropna().unique()).issubset({0.0, 1.0})


# --------------------------------------------------------------- zoo.py

def test_zoo_status_shape():
    st = zoo.zoo_status()
    assert st["n_total"] == len(zoo.ZOO)
    for fam in zoo.FAMILIES:
        assert fam in st["families"]
        assert "runnable" in st["families"][fam]
    # sklearn+sklearn-ensemble+xgb+lgbm all installed in this env
    runnable = st["families"]["tree"]["runnable"]
    for m in ("rf_clf", "xgb_clf", "lgbm_clf", "hgb_clf"):
        assert m in runnable


def test_get_model_guards():
    with pytest.raises(KeyError):
        zoo.get_model("nonexistent_model")
    # stub models raise RuntimeError (tcn still unimplemented)
    with pytest.raises(RuntimeError):
        zoo.get_model("tcn")


def _synthetic_dataset(n=400, k=6, seed=2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    y = (X[:, 0] + rng.normal(size=n) * 0.3 > 0).astype(float)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    syms = [f"S{i % 10}" for i in range(n)]
    Xdf = pd.DataFrame(X, columns=[f"f{i}" for i in range(k)])
    Xdf["date"] = dates
    Xdf["symbol"] = syms
    ydf = pd.DataFrame({"date": dates, "symbol": syms, "y": y})
    return {"X": Xdf, "y": ydf, "task": "C_outperform",
            "horizon": "20d", "feature_names": [f"f{i}" for i in range(k)],
            "meta": {}}


def test_train_eval_classifier_path():
    ds = _synthetic_dataset()
    out = zoo.train_eval("rf_clf", ds)
    assert "test" in out and "accuracy" in out["test"]
    assert 0 <= out["test"]["accuracy"] <= 1


def test_train_eval_regressor_path():
    ds = _synthetic_dataset()
    # continuous labels -> regression metrics
    ds["y"]["y"] = np.random.default_rng(3).normal(size=len(ds["y"]))
    out = zoo.train_eval("hgb_reg", ds)
    assert "test" in out
    assert "rmse" in out["test"] and "directional_acc" in out["test"]


def test_compare_ranking():
    results = [
        {"model": "a", "test": {"directional_acc": 0.55}},
        {"model": "b", "test": {"directional_acc": 0.62}},
        {"model": "c", "test": {"directional_acc": 0.51}},
        {"model": "d", "test": {}},
    ]
    ranked = zoo.compare(results, metric="directional_acc")
    assert [r["model"] for r in ranked] == ["b", "a", "c"]
    assert ranked[0]["rank"] == 1


def test_compare_rmse_lower_better():
    results = [
        {"model": "a", "test": {"rmse": 0.05}},
        {"model": "b", "test": {"rmse": 0.02}},
    ]
    ranked = zoo.compare(results, metric="rmse")
    assert ranked[0]["model"] == "b"


def test_promote_and_registry(db=None):
    from apex.db import SessionLocal, init_db
    init_db()
    out = zoo.promote("rf_clf", version="v-test", kind="classifier",
                      status="shadow",
                      metrics={"test_acc": 0.6})
    assert out["status"] == "shadow"
    rows = zoo.registry_rows(status="shadow")
    assert any(r["name"] == "rf_clf" and r["version"] == "v-test"
               for r in rows)
    # invalid status rejected
    with pytest.raises(ValueError):
        zoo.promote("rf_clf", status="bogus")


def test_lgbm_rank_end_to_end():
    """LTR path: per-date groups -> LambdaRank -> mean rank IC."""
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(7)
    n_dates, n_syms = 60, 12
    rows = []
    yrows = []
    base = pd.Timestamp("2023-01-02")
    for d in range(n_dates):
        date = base + pd.offsets.BDay(d)
        f0 = rng.normal(size=n_syms)
        for s in range(n_syms):
            rows.append({"date": date, "symbol": f"R{s}",
                         "f0": f0[s], "f1": rng.normal()})
            yrows.append({"date": date, "symbol": f"R{s}",
                          "y": float(pd.Series(f0).rank(pct=True).iloc[s])})
    Xdf = pd.DataFrame(rows)
    ydf = pd.DataFrame(yrows)
    ds = {"X": Xdf, "y": ydf, "task": "A_rank", "horizon": "20d",
          "feature_names": ["f0", "f1"], "meta": {}}
    out = zoo.train_eval("lgbm_rank", ds)
    assert "error" not in out, out.get("error")
    assert out["task"] == "ranking"
    assert out["test"]["mean_rank_ic"] is not None
    assert out["test"]["mean_rank_ic"] > 0.3  # f0 drives the label


def test_evaluate_ranker_rejects_noncontiguous_groups():
    """Honest failure: interleaved groups must not silently misfit."""
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 3))
    y = rng.random(n)
    groups = np.tile(np.arange(20), 10)  # interleaved -> non-contiguous
    out = zoo.evaluate_ranker(
        lambda: None, X, y, groups=groups, model_name="x")
    # factory never reached — contiguity checked first? order: mask,
    # sizes, contiguity -> error before fit
    assert "error" in out
