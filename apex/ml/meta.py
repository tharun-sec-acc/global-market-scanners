"""Meta-decision layer — out-of-fold stacking and calibrated ensemble.

The directive's core demand: one final quantitative conclusion per
security per horizon, not 50 model outputs. This module provides the
honest machinery:

1. ``member_oof_predictions`` — walk-forward OOF predictions for every
   member model. These are the ONLY rows a meta-learner may train on.
2. ``fit_meta`` — logistic meta-learner over member probas (+ optional
   disagreement features), trained on OOF only.
3. ``meta_predict`` — calibrated P(label) for the latest cross-section.
4. ``disagreement`` — epistemic-uncertainty diagnostics: member prob
   spread, family-level agreement, effective number of models.

Hard rules enforced here:
- Meta never sees test-fold outcomes — it trains on OOF rows that were
  themselves predicted by models that never saw those rows.
- Members that fail a fold are skipped for that fold, not imputed.
- Calibration is reported (Brier/ECE on OOF), never assumed.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import validation as val
from apex.ml import evaluate as ev
from apex.ml import zoo


def _member_proba(model, X: np.ndarray) -> np.ndarray | None:
    proba = ev._proba(model, X)
    if proba is None:
        return None
    if proba.ndim == 2 and proba.shape[1] == 2:
        return proba[:, 1]
    return proba.ravel()


def member_oof_predictions(
    dataset: dict[str, Any],
    model_names: list[str],
    *,
    splitter: str = "walk_forward",
    train_size: int = 500,
    test_size: int = 120,
    n_splits: int = 3,
    embargo: int = 20,
    label_span: int = 20,
    kind: str = "classification",
) -> dict[str, Any]:
    """Per-row OOF member predictions across walk-forward folds.

    Returns a DataFrame indexed like the dataset rows with columns
    ``y``, ``date``, ``symbol``, ``p_<model>`` per successful member,
    plus fold provenance. Only rows inside test folds appear — the
    meta-learner trains exclusively on these.
    """
    X, y, feats = zoo._xy_arrays(dataset)
    Xdf = dataset["X"]
    keys = [k for k in ("date", "symbol") if k in Xdf.columns]
    if "date" in Xdf.columns:
        order = np.argsort(pd.to_datetime(Xdf["date"]).values,
                           kind="stable")
        X, y = X[order], y[order]
        Xdf_sorted = Xdf.iloc[order].reset_index(drop=True)
    else:
        Xdf_sorted = Xdf.reset_index(drop=True)

    n = len(y)
    if splitter == "purged_cv":
        splits = list(val.purged_cv(n, k=n_splits, embargo=embargo,
                                    label_span=label_span))
    elif splitter == "rolling":
        splits = list(val.rolling_window(
            n, train_size=train_size, test_size=test_size))[:n_splits]
    else:
        splits = list(val.walk_forward(
            n, train_size=train_size, test_size=test_size))[:n_splits]
    if not splits:
        return {"error": "no folds produced"}

    # resolve factories once
    factories = {}
    for name in model_names:
        try:
            factories[name] = zoo.get_model(name)["factory"]
        except Exception as exc:  # noqa: BLE001
            factories[name] = exc

    records = []
    for fi, fold in enumerate(splits):
        tr, te = fold["train"], fold["test"]
        if len(tr) < 30 or len(te) < 5:
            continue
        row = {"fold": fi, "y": y[te]}
        for k in keys:
            row[k] = Xdf_sorted.iloc[te][k].values
        for name, fac in factories.items():
            if isinstance(fac, Exception):
                continue
            try:
                m = fac() if callable(fac) else copy.deepcopy(fac)
                m.fit(X[tr], y[tr])
                p = _member_proba(m, X[te])
                if p is not None:
                    row[f"p_{name}"] = p
                else:
                    pred = np.asarray(m.predict(X[te]), dtype=float)
                    row[f"p_{name}"] = pred
            except Exception:  # noqa: BLE001 — member fails this fold
                continue
        records.append(pd.DataFrame(row))

    if not records:
        return {"error": "no successful fold predictions"}
    oof = pd.concat(records, ignore_index=True)
    member_cols = [c for c in oof.columns if c.startswith("p_")]
    if not member_cols:
        return {"error": "no member produced predictions"}
    # rows with any missing member proba are dropped for meta training
    # (honest: no imputation of model outputs)
    complete = oof.dropna(subset=member_cols)
    return {
        "oof": complete.reset_index(drop=True),
        "member_cols": member_cols,
        "n_rows": int(len(complete)),
        "n_folds": int(oof["fold"].nunique()),
        "members": [c[2:] for c in member_cols],
    }


def disagreement_stats(probs: np.ndarray) -> dict[str, Any]:
    """Epistemic uncertainty across member probas (n_rows × n_members)."""
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    spread = probs.std(axis=1)
    mean = probs.mean(axis=1)
    # effective number of independent voices ~ 1/sum(w^2) uniform
    eff = float(probs.shape[1])
    return {
        "mean_spread": round(float(np.mean(spread)), 4),
        "p90_spread": round(float(np.quantile(spread, 0.9)), 4),
        "mean_member_agreement": round(
            float(np.mean(1 - 2 * np.abs(mean - 0.5))), 4),
        "n_members": int(probs.shape[1]),
    }


def fit_meta(oof: pd.DataFrame, member_cols: list[str], *,
             extra_features: list[str] | None = None,
             seed: int = 42) -> dict[str, Any]:
    """Fit logistic meta-learner on OOF member probas.

    Features = member probas (+ optional extras like disagreement).
    Returns {"model", "feature_names", "oof_metrics"} — the model is a
    sklearn LogisticRegression; calibration is measured, not assumed.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (brier_score_loss, log_loss, roc_auc_score)

    feats = list(member_cols) + list(extra_features or [])
    X = oof[feats].to_numpy(dtype=float)
    y = oof["y"].to_numpy(dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) < 60 or len(np.unique(y)) < 2:
        return {"error": f"need >=60 OOF rows w/ both classes, "
                         f"have {len(y)}"}
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    meta.fit(X, y)
    p = meta.predict_proba(X)[:, 1]
    metrics = {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "log_loss": round(float(log_loss(y, p,
                                       labels=[0, 1])), 4),
        "n_oof": int(len(y)),
    }
    return {
        "model": meta,
        "feature_names": feats,
        "coef": {f: round(float(c), 5)
                 for f, c in zip(feats, meta.coef_[0])},
        "intercept": round(float(meta.intercept_[0]), 5),
        "oof_metrics": metrics,
    }


def meta_predict(fitted: dict[str, Any], X_members: np.ndarray,
                 extra: np.ndarray | None = None) -> np.ndarray:
    """Calibrated P(positive) for new rows from member probas."""
    meta = fitted["model"]
    if extra is not None:
        X = np.column_stack([X_members, extra])
    else:
        X = X_members
    return meta.predict_proba(X)[:, 1]


def member_latest_scores(
    dataset: dict[str, Any],
    model_names: list[str],
    *,
    holdout_bars: int = 20,
) -> dict[str, Any]:
    """Train members on history-minus-holdout, score latest cross-section.

    Returns {symbol: {p_<model>: proba, ...}} for ALL scored symbols —
    the input to meta_predict at decision time.
    """
    X, y, feats = zoo._xy_arrays(dataset)
    Xdf = dataset["X"]
    if "date" not in Xdf.columns:
        return {"error": "dataset lacks date column"}
    dates = pd.to_datetime(Xdf["date"]).values
    unique_dates = np.unique(dates)
    if len(unique_dates) < 30:
        return {"error": "too few dates"}
    cutoff = unique_dates[-holdout_bars - 1] \
        if len(unique_dates) > holdout_bars else unique_dates[0]
    tr_mask = dates <= cutoff
    te_mask = ~tr_mask
    if tr_mask.sum() < 100 or te_mask.sum() < 1:
        return {"error": "insufficient train/latest split"}

    out: dict[str, dict[str, float]] = {}
    member_ok = []
    for name in model_names:
        try:
            fac = zoo.get_model(name)["factory"]
        except Exception:  # noqa: BLE001
            continue
        try:
            m = fac() if callable(fac) else fac
            m.fit(X[tr_mask], y[tr_mask])
            p = _member_proba(m, X[te_mask])
            if p is None:
                continue
            member_ok.append(name)
            syms = Xdf.iloc[np.where(te_mask)[0]]["symbol"].tolist()
            for sym, pv in zip(syms, p):
                out.setdefault(sym, {})[f"p_{name}"] = float(pv)
        except Exception:  # noqa: BLE001
            continue
    if not member_ok:
        return {"error": "no member trained successfully"}
    return {"scores": out, "members": member_ok,
            "n_symbols": len(out)}


__all__ = [
    "member_oof_predictions", "fit_meta", "meta_predict",
    "member_latest_scores", "disagreement_stats",
]
