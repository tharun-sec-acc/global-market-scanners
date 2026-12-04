"""Quantile return forecasting — distributional, not point.

Fits one HistGradientBoostingRegressor per quantile (pinball loss) on
the B_return task panel, then predicts the full return distribution
for each symbol at the latest date. This is the honest version of
"expected return range": q05/q25/median/q75/q95 over the horizon,
not a single number dressed up as a forecast.

Also usable per-symbol: ``predict_symbol_bands`` trains on that
symbol's own feature rows only (smaller n, wider bands — reported).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.logging import get_logger
from apex.ml import datasets as ds_mod
from apex.ml import zoo

log = get_logger("apex.ml.quantile")

DEFAULT_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def _hgb_quantile_factory(q: float):
    def make():
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=200,
            learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42)
    return make


def predict_bands(
    dataset: dict[str, Any],
    *,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    train_frac: float = 0.8,
) -> dict[str, Any]:
    """Fit per-quantile GBMs on the panel; predict latest cross-section.

    ``dataset`` is the output of ``datasets.build_dataset`` for a
    regression task (e.g. B_return). Returns per-symbol quantile bands
    plus the train-window metrics (pinball loss per quantile).
    """
    Xdf = dataset.get("X")
    ydf = dataset.get("y")
    if Xdf is None or ydf is None or Xdf.empty:
        return {"error": "empty dataset"}

    feat_cols = [c for c in Xdf.columns if c not in ("date", "symbol")]
    X = Xdf[feat_cols].to_numpy(dtype=float)
    ycol = [c for c in ydf.columns if c not in ("date", "symbol")]
    if not ycol:
        return {"error": "no label column"}
    y = ydf[ycol[0]].to_numpy(dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) < 200:
        return {"error": f"need >=200 rows for quantile fit, got {len(y)}"}

    # time-ordered split
    dates = pd.to_datetime(Xdf.loc[ok, "date"]).values
    order = np.argsort(dates, kind="stable")
    X, y = X[order], y[order]
    split = int(len(y) * train_frac)
    Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]

    models = {q: _hgb_quantile_factory(q)() for q in quantiles}
    for q, m in models.items():
        m.fit(Xtr, ytr)

    # pinball loss on test per quantile
    losses = {}
    for q, m in models.items():
        pred = m.predict(Xte)
        err = yte - pred
        losses[f"q{int(q * 100):02d}"] = round(
            float(np.mean(np.maximum(q * err, (q - 1) * err))), 6)

    # latest cross-section: last date's rows
    last_date = pd.Timestamp(dates[-1])
    latest_mask = pd.to_datetime(Xdf.loc[ok, "date"]).values == \
        np.datetime64(last_date)
    idx = np.where(latest_mask)[0]
    # rebuild aligned frame for symbol lookup
    sub = Xdf.loc[ok].iloc[idx]
    preds = {q: m.predict(X[idx]) for q, m in models.items()}
    qkeys = [f"q{int(round(q * 100)):02d}" for q in quantiles]
    qpos = {q: i for i, q in enumerate(quantiles)}
    rows = []
    for i, (_, row) in enumerate(sub.iterrows()):
        band = {k: round(float(preds[q][i]), 5)
                for k, q in zip(qkeys, quantiles)}
        lo = band.get("q25", band[qkeys[0]])
        hi = band.get("q75", band[qkeys[-1]])
        med = band.get("q50", band[qkeys[len(qkeys) // 2]])
        rows.append({
            "symbol": row.get("symbol"),
            "date": str(pd.Timestamp(row["date"]).date()),
            **{k: v for k, v in band.items()},
            "median": med,
            "iqr": round(hi - lo, 5),
        })
    rows.sort(key=lambda r: r["median"], reverse=True)

    return {
        "task": dataset.get("task"),
        "quantiles": list(quantiles),
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "test_pinball": losses,
        "latest_date": str(last_date.date()),
        "bands": rows,
        "note": ("bands are model quantiles of the *return label*, not "
                 "price levels; q05<q25<median<q75<q95 is enforced by "
                 "construction only approximately (separate fits)"),
    }


def predict_symbol_bands(
    country: str, symbol: str, *, horizon: str = "20d",
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> dict[str, Any]:
    """Single-symbol quantile bands — trains on that symbol's panel rows.

    Small n → wide, honest bands; reported with n so the user can
    judge reliability.
    """
    ds = ds_mod.build_dataset(country, "B_return", horizon=horizon,
                              symbols=[symbol])
    if "error" in ds:
        return ds
    sub_X = ds["X"][ds["X"]["symbol"] == symbol] \
        if "symbol" in ds["X"].columns else ds["X"]
    sub_y = ds["y"][ds["y"]["symbol"] == symbol] \
        if "symbol" in ds["y"].columns else ds["y"]
    dates_x = pd.to_datetime(sub_X["date"]).values
    dates_y = pd.to_datetime(sub_y["date"]).values
    # align on (date, symbol)
    merged = sub_X.merge(
        sub_y, on=["date", "symbol"] if "symbol" in sub_y.columns
        else ["date"], how="inner")
    if merged.empty:
        return {"error": f"no aligned rows for {symbol}"}
    feat_cols = [c for c in merged.columns
                 if c not in ("date", "symbol", "y")]
    if "y" not in merged.columns:
        ycol = [c for c in sub_y.columns if c not in ("date", "symbol")][0]
        merged = merged.rename(columns={ycol: "y"})
    X = merged[feat_cols].to_numpy(dtype=float)
    y = merged["y"].to_numpy(dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) < 120:
        return {"error": f"need >=120 rows for {symbol}, got {len(y)}"}
    models = {q: _hgb_quantile_factory(q)() for q in quantiles}
    for m in models.values():
        m.fit(X, y)
    x_last = X[-1:]
    bands = {f"q{int(q * 100):02d}": round(float(m.predict(x_last)[0]), 5)
             for q, m in models.items()}
    return {
        "symbol": symbol, "market": country.upper(),
        "horizon": horizon, "n_train": int(len(y)),
        "bands": bands,
        "note": ("in-sample quantile fit on the symbol's own history — "
                 "treat as a range estimate, not a forecast"),
    }


__all__ = ["predict_bands", "predict_symbol_bands", "DEFAULT_QUANTILES"]
