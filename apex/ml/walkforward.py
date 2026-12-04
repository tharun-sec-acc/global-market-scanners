"""Walk-forward / purged-CV evaluation for zoo models.

The contiguous 60/20/20 split in ``evaluate.py`` is one draw. Financial
labels overlap (a 20d-forward label at t shares bars with t+1), so the
honest OOS estimate pools predictions across walk-forward folds with an
embargo — this module does exactly that.

``evaluate_wf`` returns metrics computed on the *pooled* out-of-sample
predictions (not averaged fold metrics — pooling preserves the full OOS
distribution), plus per-fold metrics for stability inspection.
"""
from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from apex.analysis import validation as val
from apex.ml import evaluate as ev


def _predict(factory: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (labels, probas-or-None) for a fitted estimator."""
    proba = ev._proba(factory, X)
    if proba is not None:
        pred = (proba[:, -1] >= 0.5).astype(int) \
            if proba.ndim == 2 else (proba >= 0.5).astype(int)
        if proba.ndim == 2 and proba.shape[1] == 2:
            proba = proba[:, 1]
        return pred, proba
    return np.asarray(factory.predict(X)).astype(int), None


def _clf_metrics(y_true: np.ndarray, pred: np.ndarray,
                 proba: np.ndarray | None) -> dict[str, Any]:
    return ev._metrics(y_true, pred, proba)


def _reg_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=float)
    yt = np.asarray(y_true, dtype=float)
    rmse = float(np.sqrt(np.mean((pred - yt) ** 2)))
    mae = float(np.mean(np.abs(pred - yt)))
    ss_res = float(((pred - yt) ** 2).sum())
    ss_tot = float(((yt - yt.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else None
    baseline = float(np.mean(yt))
    dir_acc = float(np.mean((pred > baseline) == (yt > baseline))) \
        if yt.size else None
    return {"rmse": round(rmse, 6), "mae": round(mae, 6),
            "r2": round(r2, 4) if r2 is not None else None,
            "directional_acc": round(dir_acc, 4)
            if dir_acc is not None else None,
            "n": int(len(yt))}


def evaluate_wf(
    model_factory: Any,
    X: Any,
    y: Any,
    *,
    model_name: str = "model",
    kind: str = "classification",
    splitter: str = "walk_forward",
    train_size: int = 500,
    test_size: int = 120,
    step: int | None = None,
    n_splits: int = 5,
    embargo: int = 0,
    label_span: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Walk-forward evaluation with pooled OOS metrics.

    - ``splitter``: 'walk_forward' | 'rolling' | 'purged_cv'
    - ``train_size``/``test_size``/``step`` in *samples* (rows are
      (date,symbol) pairs — callers should sort by date first so folds
      are time-contiguous).
    - ``embargo``/``label_span`` feed purged_cv (label_span = horizon).
    """
    X, y = ev._as_arrays(X, y)
    n = len(y)
    if kind == "classification":
        classes = set(np.unique(y[np.isfinite(y)]).tolist())
        if classes - {0, 1} or len(classes) < 2:
            return {"error": "walk-forward classification needs binary "
                             f"labels, got {classes}"}

    if splitter == "purged_cv":
        splits = list(val.purged_cv(n, k=n_splits, embargo=embargo,
                                    label_span=label_span))
    elif splitter == "rolling":
        splits = list(val.rolling_window(
            n, train_size=train_size, test_size=test_size, step=step))[:n_splits]
    else:
        splits = list(val.walk_forward(
            n, train_size=train_size, test_size=test_size,
            step=step))[:n_splits]
    if not splits:
        return {"error": "no folds produced — check sizes vs n"}

    factory_proto = model_factory() if callable(model_factory) \
        else model_factory
    oos_pred, oos_proba, oos_y, fold_metrics = [], [], [], []
    import copy
    for fold in splits:
        tr, te = fold["train"], fold["test"]
        if len(tr) < 30 or len(te) < 5:
            continue
        model = copy.deepcopy(factory_proto) \
            if not callable(model_factory) else model_factory()
        try:
            model.fit(X[tr], y[tr])
        except Exception as exc:  # noqa: BLE001
            fold_metrics.append({"error": str(exc)[:120]})
            continue
        pred, proba = _predict(model, X[te])
        if kind == "classification":
            oos_pred.append(pred)
            if proba is not None:
                oos_proba.append(proba)
            fm_ = _clf_metrics(y[te], pred, proba)
        else:
            oos_pred.append(np.asarray(pred, dtype=float))
            fm_ = _reg_metrics(y[te], pred)
        fm_["fold"] = len(fold_metrics)
        fm_["train_n"] = int(len(tr))
        fm_["test_n"] = int(len(te))
        fold_metrics.append(fm_)
        oos_y.append(np.asarray(y[te]))

    if not oos_pred:
        return {"error": "all folds failed to fit"}
    y_oos = np.concatenate(oos_y)
    pred_oos = np.concatenate(oos_pred)
    proba_oos = np.concatenate(oos_proba) if oos_proba else None

    if kind == "classification":
        pooled = _clf_metrics(y_oos, pred_oos, proba_oos)
    else:
        pooled = _reg_metrics(y_oos, pred_oos)

    # stability: std of per-fold primary metric
    key = "auc" if kind == "classification" else "directional_acc"
    vals = [f[key] for f in fold_metrics
            if isinstance(f.get(key), (int, float))]
    stability = {"metric": key,
                 "fold_mean": round(float(np.mean(vals)), 4)
                 if vals else None,
                 "fold_std": round(float(np.std(vals)), 4)
                 if vals else None,
                 "n_folds_ok": len(vals)}

    return {
        "model": model_name, "kind": kind, "splitter": splitter,
        "n_samples": int(n), "n_oos": int(len(y_oos)),
        "n_folds": len(fold_metrics),
        "pooled_oos": pooled,
        "fold_stability": stability,
        "folds": fold_metrics,
        "caveat": ("pooled walk-forward OOS — still in-sample hedge/"
                   "feature choices upstream; purged_cv needs honest "
                   "label_span=horizon"),
    }


def evaluate_wf_factory(
    model_name: str,
    dataset: dict[str, Any],
    *,
    splitter: str = "walk_forward",
    train_size: int = 500,
    test_size: int = 120,
    n_splits: int = 5,
    embargo: int = 20,
    label_span: int = 20,
) -> dict[str, Any]:
    """Convenience: resolve a zoo model + dataset dict → evaluate_wf."""
    from apex.ml import zoo

    spec = zoo.get_model(model_name)
    X, y, feats = zoo._xy_arrays(dataset)
    kind = "classification" if spec["kind"] == "classification" else "regression"
    # sort rows by date so folds are time-contiguous
    import pandas as pd
    Xdf = dataset["X"]
    if "date" in Xdf.columns:
        order = np.argsort(pd.to_datetime(Xdf["date"]).values,
                           kind="stable")
        X, y = X[order], y[order]
    return evaluate_wf(
        spec["factory"], X, y, model_name=model_name, kind=kind,
        splitter=splitter, train_size=train_size, test_size=test_size,
        n_splits=n_splits, embargo=embargo, label_span=label_span)


__all__ = ["evaluate_wf", "evaluate_wf_factory"]
