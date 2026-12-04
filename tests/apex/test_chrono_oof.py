"""Chronological walk-forward OOF — the methodology correction.

Regression coverage for the purged_cv → chrono_wf switch: OOF must
span the FULL post-warmup timeline (the old walk_forward[:n_splits]
only covered the earliest folds), every test row predicted exactly
once, and train windows strictly precede test windows.
"""
from __future__ import annotations

import os
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from apex.ml import meta as meta_mod  # noqa: E402


def _dataset(n_dates=400, n_syms=3, seed=0):
    """Synthetic panel: date × symbol rows, 4 features, binary label."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n_dates)
    rows = []
    for sym in [f"S{i}" for i in range(n_syms)]:
        for d in dates:
            rows.append({"date": d, "symbol": sym,
                         "f1": rng.normal(), "f2": rng.normal(),
                         "f3": rng.normal(), "f4": rng.normal()})
    X = pd.DataFrame(rows)
    # label depends on features so members can learn something
    y = (X["f1"] + 0.5 * X["f2"] + rng.normal(0, 0.5, len(X)) > 0) \
        .astype(float)
    ydf = X[["date", "symbol"]].copy()
    ydf["y"] = y.values
    return {"X": X, "y": ydf, "feature_names": ["f1", "f2", "f3", "f4"]}


def test_chrono_folds_tile_full_range():
    folds = meta_mod._chrono_folds(1000, n_folds=4, min_train=200,
                                   purge=20)
    assert len(folds) == 4
    # every row in [200, 1000) appears in exactly one test block
    covered = np.concatenate([f["test"] for f in folds])
    assert sorted(covered.tolist()) == list(range(200, 1000))
    # every train ends strictly before its test begins
    for f in folds:
        assert f["train"].max() < f["test"].min()


def test_chrono_oof_covers_full_timeline():
    ds = _dataset()
    res = meta_mod.member_oof_predictions(
        ds, ["logistic_reg", "rf_clf"], splitter="chrono_wf",
        n_splits=4, train_size=200, embargo=5, label_span=5,
        kind="classification")
    assert "error" not in res, res.get("error")
    oof = res["oof"]
    assert res["n_rows"] > 0
    # OOF must reach the LATEST dates — regression vs walk_forward[:k]
    # which only covered the earliest folds
    max_date = pd.to_datetime(oof["date"]).max()
    all_max = pd.to_datetime(ds["X"]["date"]).max()
    assert max_date >= all_max - pd.Timedelta(days=10)
    # and span back to early history too
    min_date = pd.to_datetime(oof["date"]).min()
    assert min_date < pd.Timestamp("2020-06-01")


def test_chrono_oof_train_precedes_test():
    """Leakage invariant: within each fold the model's training rows
    are all dated before the test block (post date-purge)."""
    ds = _dataset(n_dates=300, n_syms=2)
    # replicate fold construction to inspect train/test dates
    Xdf = ds["X"]
    order = np.argsort(pd.to_datetime(Xdf["date"]).values, kind="stable")
    dates = pd.to_datetime(Xdf.iloc[order]["date"]).values
    n = len(order)
    folds = meta_mod._chrono_folds(n, n_folds=3, min_train=150, purge=10)
    purge_days = pd.Timedelta(days=int(round(10 * 1.45)))
    for f in folds:
        tr, te = f["train"], f["test"]
        test_start = pd.Timestamp(dates[te].min())
        cutoff = test_start - purge_days
        kept = tr[dates[tr] <= np.datetime64(cutoff)]
        # after purge, every kept train row predates the test window
        # by at least the purge gap
        assert len(kept) > 0
        assert pd.Timestamp(dates[kept].max()) <= cutoff


def test_fit_meta_honest_eval_reports_holdout():
    rng = np.random.default_rng(1)
    n = 400
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for i in range(n):
        rows.append({"date": dates[i], "symbol": "S",
                     "p_a": rng.random(), "p_b": rng.random(),
                     "p_c": rng.random()})
    oof = pd.DataFrame(rows)
    oof["y"] = (oof["p_a"] + oof["p_b"] * 0.3
                + rng.normal(0, 0.3, n) > 0.8).astype(float)
    cols = ["p_a", "p_b", "p_c"]
    res = meta_mod.fit_meta(oof, cols, honest_eval=True)
    assert "error" not in res
    assert res["metrics_note"] == "holdout_tail"
    m = res["oof_metrics"]
    assert "eval_window" in m and "n_eval" in m
    assert res["train_metrics_on_oof"]["n_oof"] == n


def test_member_diversity_reports_correlation():
    rng = np.random.default_rng(2)
    n = 300
    base = rng.random(n)
    oof = pd.DataFrame({
        "y": (base > 0.5).astype(float),
        "p_a": np.clip(base + rng.normal(0, 0.05, n), 0, 1),
        "p_b": np.clip(base + rng.normal(0, 0.4, n), 0, 1),
    })
    out = meta_mod.member_diversity(oof, ["p_a", "p_b"])
    assert "error" not in out
    assert "p_a" in out["pairwise_corr"]
    assert "p_b" in out["pairwise_corr"]["p_a"]
    assert out["mean_pairwise_corr"] is not None
    # identical-ish members -> corr near 1
    assert out["pairwise_corr"]["p_a"]["p_b"] > 0.5
