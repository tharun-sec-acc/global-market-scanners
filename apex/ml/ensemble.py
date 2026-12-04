"""Ensemble engine — combine zoo models into one scored output.

Three combination rules, all evaluated through the SAME walk-forward
harness as individuals (no free lunch):

- ``uniform``        — mean of member probabilities/scores
- ``weighted``       — weights ∝ max(member OOS AUC − 0.5, ε); members
                       that don't beat coin-flip get ~zero weight
- ``rank``           — average of per-date cross-sectional ranks
                       (robust to calibration differences between
                       model families)

``evaluate_ensemble`` runs each member through walk-forward folds,
collects OOS probas, combines them per rule, and scores the *combined*
OOS predictions — the honest comparison vs the best single model.

``predict_latest`` trains members on all-but-recent data and scores the
latest cross-section — the production path for recommendations.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import validation as val
from apex.ml import evaluate as ev
from apex.ml import zoo


def _member_probs(model_names: list[str], Xtr, ytr, Xte,
                  kind: str) -> tuple[list[np.ndarray], list[str],
                                      list[float]]:
    """Fit each member on (Xtr,ytr), return test probas + names + weights.

    Weights = max(pooled quick-AUC on a 20% tail of train − 0.5, 0.01)
    for classifiers; uniform for regressors (directional_acc proxy).
    """
    n = len(ytr)
    cut = max(int(n * 0.8), n - 200)
    probs, names, weights = [], [], []
    for name in model_names:
        try:
            spec = zoo.get_model(name)
        except Exception:  # noqa: BLE001
            continue
        factory = spec["factory"]
        # quick validation slice for weighting (last 20% of train)
        w = 1.0
        if kind == "classification" and n > 100:
            proto = factory()
            try:
                proto.fit(Xtr[:cut], ytr[:cut])
                pv = ev._proba(proto, Xtr[cut:])
                if pv is not None:
                    pv = pv[:, 1] if pv.ndim == 2 and pv.shape[1] == 2 \
                        else pv
                    pred = (pv >= 0.5).astype(int)
                    yt = ytr[cut:]
                    if len(set(yt.tolist())) == 2:
                        # rank-AUC via evaluate._metrics
                        m = ev._metrics(yt, pred, pv)
                        auc = m.get("auc") or 0.5
                        w = max(float(auc) - 0.5, 0.01)
            except Exception:  # noqa: BLE001
                w = 1.0
        model = factory()
        try:
            model.fit(Xtr, ytr)
        except Exception:  # noqa: BLE001
            continue
        p = ev._proba(model, Xte)
        if p is None:
            pr = np.asarray(model.predict(Xte), dtype=float)
            if kind == "classification":
                p = pr  # hard 0/1 votes still combine
        else:
            p = p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p
        probs.append(np.asarray(p, dtype=float))
        names.append(name)
        weights.append(w)
    return probs, names, weights


def _combine(probs: list[np.ndarray], weights: list[float],
             rule: str) -> np.ndarray:
    P = np.vstack(probs)
    if rule == "rank":
        # per-model percentile ranks, then weighted mean
        ranks = np.apply_along_axis(
            lambda c: pd.Series(c).rank(pct=True).values, 1, P)
        W = np.asarray(weights)[:, None]
        return (ranks * W).sum(0) / W.sum()
    W = np.asarray(weights)
    W = W / W.sum()
    return (P * W[:, None]).sum(0)


def evaluate_ensemble(
    model_names: list[str],
    X: np.ndarray,
    y: np.ndarray,
    *,
    kind: str = "classification",
    rules: tuple[str, ...] = ("uniform", "weighted", "rank"),
    train_size: int = 500,
    test_size: int = 120,
    n_splits: int = 5,
    embargo: int = 20,
    label_span: int = 20,
) -> dict[str, Any]:
    """Walk-forward eval of an ensemble vs its members.

    Returns pooled OOS metrics per combination rule + per-member metrics
    for comparison. X must already be time-ordered.
    """
    n = len(y)
    splits = list(val.walk_forward(n, train_size=train_size,
                                   test_size=test_size))[:n_splits]
    if not splits:
        return {"error": "no folds — check train/test sizes vs n"}

    member_oos: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    member_y: list[np.ndarray] = []
    ens_oos: dict[str, list[np.ndarray]] = {r: [] for r in rules}

    for fold in splits:
        tr, te = fold["train"], fold["test"]
        if len(tr) < 60 or len(te) < 5:
            continue
        probs, names, weights = _member_probs(
            model_names, X[tr], y[tr], X[te], kind)
        if not probs:
            continue
        member_y.append(np.asarray(y[te]))
        y_true_te = y[te]
        for name, p in zip(names, probs):
            member_oos[name].append(p)
        for rule in rules:
            ens_oos[rule].append(_combine(probs, weights, rule))

    if not member_y:
        return {"error": "no successful folds"}
    y_oos = np.concatenate(member_y)

    def _score(scores_list):
        s = np.concatenate(scores_list)
        if kind == "classification":
            # continuous scores → treat as probas for AUC/log-loss;
            # hard-vote mixtures (>2 unique but bounded) still rank fine
            continuous = len(np.unique(np.round(s, 6))) > 2
            pred = (s >= 0.5).astype(int) if s.max() <= 1.0 and \
                s.min() >= 0.0 else (s >= np.median(s)).astype(int)
            return ev._metrics(y_oos.astype(int), pred,
                               s if continuous and s.min() >= 0
                               and s.max() <= 1 else None)
        yt = y_oos.astype(float)
        rmse = float(np.sqrt(np.mean((s - yt) ** 2)))
        mae = float(np.mean(np.abs(s - yt)))
        base = float(yt.mean())
        dir_acc = float(np.mean((s > base) == (yt > base)))
        return {"rmse": round(rmse, 6), "mae": round(mae, 6),
                "directional_acc": round(dir_acc, 4)}

    out = {"kind": kind, "n_oos": int(len(y_oos)),
           "members": model_names, "rules": {}}
    for rule in rules:
        out["rules"][rule] = _score(ens_oos[rule])
    # member pooled scores for comparison
    out["members_oos"] = {}
    for name in model_names:
        if member_oos.get(name):
            out["members_oos"][name] = _score(member_oos[name])
    out["caveat"] = ("ensemble OOS pooled across walk-forward folds; "
                     "weights derived from train-tail AUC only — "
                     "selection bias remains possible")
    return out


def predict_latest(
    dataset: dict[str, Any],
    model_names: list[str],
    *,
    kind: str = "classification",
    rule: str = "weighted",
    holdout_bars: int = 0,
) -> dict[str, Any]:
    """Train members on history, score the latest cross-section.

    ``holdout_bars``: exclude the most recent N *dates* from training so
    labels near 'now' (whose forward windows aren't fully realized) don't
    leak. Defaults to 0 — caller should pass ~horizon for honesty.
    """
    Xdf, ydf = dataset["X"], dataset["y"]
    keys = [k for k in ("date", "symbol") if k in Xdf.columns]
    feat_cols = [c for c in Xdf.columns if c not in keys]
    # sort by date
    Xdf = Xdf.copy()
    Xdf["_d"] = pd.to_datetime(Xdf["date"])
    Xdf = Xdf.sort_values("_d", kind="stable")
    dates = Xdf["_d"].unique()
    if holdout_bars and len(dates) > holdout_bars:
        train_dates = set(dates[:-holdout_bars])
    else:
        train_dates = set(dates)
    latest_date = dates[-1]
    is_train = Xdf["_d"].isin(train_dates)
    is_latest = Xdf["_d"] == latest_date

    X = Xdf[feat_cols].to_numpy(dtype=float)
    # align y to X rows via merge on keys
    if keys and all(k in ydf.columns for k in keys):
        m = Xdf[keys + ["_d"]].merge(
            ydf[keys + [ydf.columns[-1]]], on=keys, how="left")
        y = m.iloc[:, -1].to_numpy(dtype=float)
    else:
        y = np.asarray(ydf.iloc[:, -1], dtype=float)

    tr_idx = np.where(is_train.to_numpy())[0]
    te_idx = np.where(is_latest.to_numpy())[0]
    if len(te_idx) == 0 or len(tr_idx) < 100:
        return {"error": "insufficient rows for train/latest split"}

    probs, names, weights = _member_probs(
        model_names, X[tr_idx], y[tr_idx], X[te_idx], kind)
    if not probs:
        return {"error": "no member model trained successfully"}
    combined = _combine(probs, weights, rule)

    syms = Xdf.iloc[te_idx]["symbol"].tolist() if "symbol" in Xdf \
        else [f"row{i}" for i in range(len(te_idx))]
    rows = []
    order = np.argsort(-combined)
    for rank, i in enumerate(order, 1):
        row = {"rank": rank, "symbol": syms[i],
               "score": round(float(combined[i]), 4)}
        for nm, p in zip(names, probs):
            row[f"p_{nm}"] = round(float(p[i]), 4)
        rows.append(row)
    return {
        "latest_date": str(pd.Timestamp(latest_date).date()),
        "n_symbols_scored": len(rows),
        "members": names, "rule": rule,
        "kind": kind,
        "top": rows[:50],
        "rows": rows,
        "caveat": ("scores are model outputs, not recommendations — "
                   "combine with risk/invalidation before acting"),
    }


__all__ = ["evaluate_ensemble", "predict_latest"]
