"""Model zoo — central registry, training, comparison, lifecycle.

Design (directive §3): a *benchmark-driven* zoo, not a model collection.
Every entry declares its family, supported task kinds, required deps,
and a zero-arg factory. ``zoo_status`` reports what's actually runnable
on this machine — deep-learning / foundation / graph / RL families are
registered as stubs with honest dep requirements, not fake
implementations.

Lifecycle states (persisted in ``model_registry`` table):
candidate → shadow → production → retired. ``promote``/``retire`` are
deliberate calls, never automatic.

Task kinds: ``classification`` (binary), ``regression`` (returns,
shortfall), ``ranking`` (cross-sectional), ``quantile``.
"""
from __future__ import annotations

import importlib
import time
import uuid
from typing import Any

import numpy as np

from apex.ml import evaluate as ev

# ---------------------------------------------------------------------------
# Registry — name → spec. ``factory`` is a zero-arg callable returning an
# unfitted estimator; ``deps`` are import-checked at status time.
# ---------------------------------------------------------------------------


def _sklearn_cls(path: str, **defaults):
    def make() -> Any:
        mod_name, cls_name = path.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)
        kw = dict(defaults)
        kw.setdefault("random_state", 42)
        return cls(**kw)
    return make


def _sklearn_reg(path: str, **defaults):
    return _sklearn_cls(path, **defaults)


ZOO: dict[str, dict[str, Any]] = {
    # ---- numpy baselines (always available) ----
    "numpy_logistic": {
        "family": "classical", "kind": "classification",
        "deps": [], "note": "dependency-free GD baseline",
        "factory": lambda: __import__(
            "apex.ml.models", fromlist=["NumpyLogistic"]).NumpyLogistic()},
    "numpy_ridge": {
        "family": "classical", "kind": "regression",
        "deps": [], "note": "closed-form ridge baseline",
        "factory": lambda: __import__(
            "apex.ml.models", fromlist=["NumpyRidge"]).NumpyRidge()},
    # ---- classical (sklearn) ----
    "logistic_reg": {
        "family": "classical", "kind": "classification",
        "deps": ["sklearn"],
        "factory": _sklearn_cls(
            "sklearn.linear_model.LogisticRegression", max_iter=1000)},
    "ridge_reg": {
        "family": "classical", "kind": "regression",
        "deps": ["sklearn"],
        "factory": _sklearn_reg("sklearn.linear_model.Ridge")},
    "lasso_reg": {
        "family": "classical", "kind": "regression",
        "deps": ["sklearn"],
        "factory": _sklearn_reg("sklearn.linear_model.Lasso",
                                alpha=1e-4, max_iter=5000)},
    "elastic_net": {
        "family": "classical", "kind": "regression",
        "deps": ["sklearn"],
        "factory": _sklearn_reg("sklearn.linear_model.ElasticNet",
                                alpha=1e-4, l1_ratio=0.5, max_iter=5000)},
    "bayes_ridge": {
        "family": "classical", "kind": "regression",
        "deps": ["sklearn"],
        "note": "Bayesian linear regression",
        "factory": _sklearn_reg("sklearn.linear_model.BayesianRidge")},
    "svr_reg": {
        "family": "classical", "kind": "regression",
        "deps": ["sklearn"],
        "note": "SVR — O(n²); keep datasets modest",
        "factory": _sklearn_reg("sklearn.svm.SVR", C=1.0,
                                epsilon=0.01)},
    "svc_clf": {
        "family": "classical", "kind": "classification",
        "deps": ["sklearn"],
        "factory": _sklearn_cls("sklearn.svm.SVC",
                                probability=True, C=1.0)},
    "arima": {
        "family": "classical", "kind": "regression",
        "deps": ["statsmodels"],
        "note": "univariate ARIMA — per-series runner in "
                "apex.ml.statistical (apex stats-run); not a panel model",
        "factory": None},
    "garch": {
        "family": "classical", "kind": "volatility",
        "deps": ["arch"],
        "note": "GARCH/EGARCH vol forecasting — runner in "
                "apex.ml.statistical (apex stats-run --model garch)",
        "factory": None},
    "kalman": {
        "family": "classical", "kind": "state_space",
        "deps": ["statsmodels"],
        "note": "Kalman local-level — runner in apex.ml.statistical "
                "(apex stats-run --model kalman)",
        "factory": None},
    "hmm": {
        "family": "classical", "kind": "regime",
        "deps": ["hmmlearn"],
        "note": "Gaussian HMM regime model — runner in "
                "apex.ml.statistical; needs hmmlearn (no cp314 wheel)",
        "factory": None},
    # ---- tree / ensemble ----
    "rf_clf": {
        "family": "tree", "kind": "classification",
        "deps": ["sklearn"],
        "factory": _sklearn_cls(
            "sklearn.ensemble.RandomForestClassifier", n_estimators=200,
            min_samples_leaf=5, n_jobs=-1)},
    "et_clf": {
        "family": "tree", "kind": "classification",
        "deps": ["sklearn"],
        "factory": _sklearn_cls(
            "sklearn.ensemble.ExtraTreesClassifier", n_estimators=200,
            min_samples_leaf=5, n_jobs=-1)},
    "hgb_clf": {
        "family": "tree", "kind": "classification",
        "deps": ["sklearn"],
        "factory": _sklearn_cls(
            "sklearn.ensemble.HistGradientBoostingClassifier",
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0)},
    "hgb_reg": {
        "family": "tree", "kind": "regression",
        "deps": ["sklearn"],
        "factory": _sklearn_reg(
            "sklearn.ensemble.HistGradientBoostingRegressor",
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0)},
    "rf_reg": {
        "family": "tree", "kind": "regression",
        "deps": ["sklearn"],
        "factory": _sklearn_reg(
            "sklearn.ensemble.RandomForestRegressor", n_estimators=200,
            min_samples_leaf=5, n_jobs=-1)},
    "xgb_clf": {
        "family": "tree", "kind": "classification",
        "deps": ["xgboost"],
        "factory": lambda: __import__(
            "apex.ml.models", fromlist=["xgb_classifier"]
        ).xgb_classifier()},
    "xgb_reg": {
        "family": "tree", "kind": "regression",
        "deps": ["xgboost"],
        "factory": lambda: __import__(
            "xgboost").XGBRegressor(n_estimators=200, max_depth=4,
                                    learning_rate=0.05,
                                    reg_lambda=1.0, random_state=42)},
    "lgbm_clf": {
        "family": "tree", "kind": "classification",
        "deps": ["lightgbm"],
        "factory": lambda: __import__(
            "apex.ml.models", fromlist=["lgbm_classifier"]
        ).lgbm_classifier()},
    "lgbm_reg": {
        "family": "tree", "kind": "regression",
        "deps": ["lightgbm"],
        "factory": lambda: __import__(
            "lightgbm").LGBMRegressor(n_estimators=200, num_leaves=15,
                                      learning_rate=0.05,
                                      reg_lambda=1.0, random_state=42,
                                      verbose=-1)},
    "lgbm_rank": {
        "family": "tree", "kind": "ranking",
        "deps": ["lightgbm"],
        "note": "LambdaRank LTR — needs per-date groups; routed via "
                "evaluate_ranker (train_eval kind='ranking')",
        "factory": lambda: __import__(
            "apex.ml.models", fromlist=["lgbm_ranker"]
        ).lgbm_ranker()},
    "catboost_clf": {
        "family": "tree", "kind": "classification",
        "deps": ["catboost"],
        "factory": lambda: __import__(
            "catboost").CatBoostClassifier(
                iterations=300, depth=6, learning_rate=0.05,
                loss_function="Logloss", verbose=0, thread_count=4,
                random_seed=42)},
    "catboost_reg": {
        "family": "tree", "kind": "regression",
        "deps": ["catboost"],
        "factory": lambda: __import__(
            "catboost").CatBoostRegressor(
                iterations=300, depth=6, learning_rate=0.05,
                loss_function="RMSE", verbose=0, thread_count=4,
                random_seed=42)},
    "iso_forest": {
        "family": "tree", "kind": "anomaly",
        "deps": ["sklearn"],
        "note": "unsupervised anomaly detection — scores, not labels",
        "factory": _sklearn_cls(
            "sklearn.ensemble.IsolationForest", n_estimators=200,
            random_state=42)},
    "quantile_gbm": {
        "family": "tree", "kind": "quantile",
        "deps": ["sklearn"],
        "note": "pinball-loss quantile GBMs — apex.ml.quantile "
                "(apex quantile); separate per-quantile fits",
        "factory": None},
    # ---- deep learning (torch required; CPU-first wrappers in
    # apex.ml.deep — same fit/predict/predict_proba harness) ----
    "mlp": {
        "family": "deep", "kind": "classification",
        "deps": ["torch"],
        "factory": lambda: __import__(
            "apex.ml.deep", fromlist=["TorchMLPClassifier"]
        ).TorchMLPClassifier(epochs=40, hidden=64, random_state=42),
        "note": "PyTorch MLP (CPU) — standardized features, BCE loss; "
                "same walk-forward gates as tree models"},
    "mlp_reg": {
        "family": "deep", "kind": "regression",
        "deps": ["torch"],
        "factory": lambda: __import__(
            "apex.ml.deep", fromlist=["TorchMLPRegressor"]
        ).TorchMLPRegressor(epochs=40, hidden=64, random_state=42),
        "note": "PyTorch MLP regressor (CPU)"},
    "resmlp_clf": {
        "family": "deep", "kind": "classification",
        "deps": ["torch"],
        "factory": lambda: __import__(
            "apex.ml.deep", fromlist=["TorchResMLPClassifier"]
        ).TorchResMLPClassifier(epochs=40, hidden=64, random_state=42),
        "note": "residual MLP — skip connections; CPU"},
    "resmlp_reg": {
        "family": "deep", "kind": "regression",
        "deps": ["torch"],
        "factory": lambda: __import__(
            "apex.ml.deep", fromlist=["TorchResMLPRegressor"]
        ).TorchResMLPRegressor(epochs=40, hidden=64, random_state=42),
        "note": "residual MLP regressor — CPU"},
    "lstm": {
        "family": "deep", "kind": "classification",
        "deps": ["torch"],
        "factory": lambda: __import__(
            "apex.ml.deep", fromlist=["TorchLSTMClassifier"]
        ).TorchLSTMClassifier(seq_len=10, n_features=5, hidden=32,
                              epochs=30, random_state=42),
        "note": "LSTM over flattened sequences — REQUIRES "
                "datasets.flatten_sequences(seq_len=10, 5 feats)=50 "
                "cols; errors honestly on flat panels"},
    "lstm_reg": {
        "family": "deep", "kind": "regression",
        "deps": ["torch"],
        "factory": lambda: __import__(
            "apex.ml.deep", fromlist=["TorchLSTMRegressor"]
        ).TorchLSTMRegressor(seq_len=10, n_features=5, hidden=32,
                             epochs=30, random_state=42),
        "note": "LSTM regressor — same sequence-dataset requirement"},
    "tcn": {
        "family": "deep", "kind": "classification",
        "deps": ["torch"], "factory": None,
        "note": "temporal convolution — deps missing"},
    "transformer_ts": {
        "family": "deep", "kind": "classification",
        "deps": ["torch"], "factory": None,
        "note": "encoder-only TS transformer — deps missing"},
    "patchtst": {
        "family": "deep", "kind": "forecasting",
        "deps": ["torch"], "factory": None,
        "note": "PatchTST — deps missing; checkpoint licence must be "
                "verified before use"},
    "nbeats": {
        "family": "deep", "kind": "forecasting",
        "deps": ["torch"], "factory": None,
        "note": "N-BEATS — deps missing"},
    "deepar": {
        "family": "deep", "kind": "forecasting",
        "deps": ["torch", "gluonts"], "factory": None,
        "note": "DeepAR probabilistic forecast — deps missing"},
    # ---- foundation models ----
    "chronos": {
        "family": "foundation", "kind": "forecasting",
        "deps": ["chronos"], "factory": None,
        "note": "Amazon Chronos — adapter in apex.ml.foundation "
                "(chronos_forecast/evaluate_foundation); univariate, "
                "not a panel model; Apache-2.0 weights"},
    "timesfm": {
        "family": "foundation", "kind": "forecasting",
        "deps": ["timesfm"], "factory": None,
        "note": "Google TimesFM — adapter pending; licence check "
                "required at weight-download time"},
    # ---- graph ----
    "gcn": {
        "family": "graph", "kind": "classification",
        "deps": ["torch", "torch_geometric"], "factory": None,
        "note": "GNN over relationship graph — relationship data "
                "coverage too sparse to justify yet"},
    "graphsage": {
        "family": "graph", "kind": "classification",
        "deps": ["torch", "torch_geometric"], "factory": None,
        "note": "GraphSAGE — same data-coverage blocker as gcn"},
    # ---- reinforcement learning ----
    "ppo_portfolio": {
        "family": "rl", "kind": "allocation",
        "deps": ["torch", "stable_baselines3"], "factory": None,
        "note": "PPO for allocation research only — never live trading; "
                "deps missing; needs env + reward spec first"},
    "a2c_portfolio": {
        "family": "rl", "kind": "allocation",
        "deps": ["torch", "stable_baselines3"], "factory": None,
        "note": "A2C variant — same gating as ppo_portfolio"},
}

FAMILIES = ["classical", "tree", "deep", "foundation", "graph", "rl"]


def _deps_available(deps: list[str]) -> bool:
    for d in deps:
        try:
            importlib.import_module(d)
        except ImportError:
            return False
    return True


def zoo_status() -> dict[str, Any]:
    """Capability map: every registered model with runnability."""
    out: dict[str, Any] = {"families": {}}
    for fam in FAMILIES:
        entries = {n: s for n, s in ZOO.items() if s["family"] == fam}
        runnable = [n for n, s in entries.items()
                    if s.get("factory") and _deps_available(s["deps"])]
        blocked = [n for n, s in entries.items()
                   if not (s.get("factory") and _deps_available(s["deps"]))]
        out["families"][fam] = {
            "n_registered": len(entries),
            "runnable": sorted(runnable),
            "blocked_or_stub": sorted(blocked),
        }
    out["n_total"] = len(ZOO)
    return out


def get_model(name: str) -> dict[str, Any]:
    spec = ZOO.get(name)
    if spec is None:
        raise KeyError(f"unknown model {name!r}; registered: "
                       f"{sorted(ZOO)}")
    if spec.get("factory") is None:
        raise RuntimeError(
            f"{name} has no factory ({spec.get('note', 'stub')}); "
            f"deps={spec['deps']}")
    if not _deps_available(spec["deps"]):
        raise RuntimeError(f"{name} deps missing: {spec['deps']}")
    return spec


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------


def _xy_arrays(ds: dict[str, Any]):
    """Extract feature matrix + label vector from a build_dataset dict.

    ``ds["X"]`` and ``ds["y"]`` are DataFrames carrying ``date``/``symbol``
    key columns; we inner-join on them so feature/label rows align exactly.
    Returns (X ndarray, y ndarray, feature_names).
    """
    import pandas as pd

    Xdf, ydf = ds["X"], ds["y"]
    keys = [k for k in ("date", "symbol") if k in Xdf.columns]
    if keys and all(k in ydf.columns for k in keys):
        ycol = [c for c in ydf.columns if c not in keys]
        if ycol:
            m = Xdf.merge(ydf[keys + [ycol[0]]], on=keys, how="inner")
            feat_cols = [c for c in Xdf.columns if c not in keys]
            Xdf = m[keys + feat_cols]
            y = m[ycol[0]].to_numpy(dtype=float)
        else:
            y = ydf.iloc[:, -1].to_numpy(dtype=float)
    else:
        y = pd_to_numeric(ydf)
    feat_cols = [c for c in Xdf.columns
                 if c not in ("date", "symbol")]
    X = Xdf[feat_cols].select_dtypes(include=[np.number]) \
        .to_numpy(dtype=float)
    return X, y, feat_cols


def evaluate_regressor(
    model_factory: Any,
    X: Any,
    y: Any,
    *,
    model_name: str,
    features: list[str] | None = None,
    target: str = "forward_return",
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Time-split regression evaluation — mirrors evaluate_classifier
    but with regression metrics (RMSE/MAE/R² + directional accuracy)."""
    import pandas as pd

    X, y = ev._as_arrays(X, y)
    n = len(y)
    if n < 60:
        return {"error": f"need >=60 samples, have {n}"}
    if np.all(np.isfinite(y)) is False:
        mask = np.isfinite(y)
        X, y = X[mask], y[mask]
        n = len(y)
        if n < 60:
            return {"error": "too few finite labels after NaN drop"}
    splits = ev.time_split(n, train_frac=train_frac, val_frac=val_frac)
    factory = model_factory() if callable(model_factory) else model_factory
    try:
        factory.fit(X[splits["train"]], y[splits["train"]])
    except Exception as exc:  # noqa: BLE001
        return {"error": f"fit failed: {exc}"}

    def _m(idx):
        pred = np.asarray(factory.predict(X[idx]), dtype=float)
        yt = y[idx]
        rmse = float(np.sqrt(np.mean((pred - yt) ** 2)))
        mae = float(np.mean(np.abs(pred - yt)))
        ss_res = float(((pred - yt) ** 2).sum())
        ss_tot = float(((yt - yt.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else None
        # directional accuracy: sign(pred - train_mean) vs sign(yt)
        baseline = float(y[splits["train"]].mean())
        dir_acc = float(np.mean(
            (pred > baseline) == (yt > baseline))) if yt.size else None
        return {"rmse": round(rmse, 6), "mae": round(mae, 6),
                "r2": round(r2, 4) if r2 is not None else None,
                "directional_acc": round(dir_acc, 4)
                if dir_acc is not None else None,
                "n": int(len(idx))}

    out = {
        "model": model_name, "task": "regression", "target": target,
        "n_samples": n,
        "split": {"method": "contiguous_time",
                  "train_frac": train_frac, "val_frac": val_frac,
                  "sizes": {k: int(len(v)) for k, v in splits.items()}},
        "train": _m(splits["train"]), "val": _m(splits["val"]),
        "test": _m(splits["test"]),
    }
    _register_zoo(model_name=model_name, kind="regression",
                  features=features, results=out, seed=seed,
                  status="evaluated")
    out["caveat"] = ("contiguous time split; walk-forward and purged "
                     "CV still pending — treat test metrics as one draw")
    return out


def _date_groups(ds: dict[str, Any]) -> np.ndarray | None:
    """Per-row cross-section group ids (dates) aligned with _xy_arrays.

    Replicates the same inner-join so group ids line up row-for-row
    with the (X, y) arrays ``_xy_arrays`` returns.
    """
    import pandas as pd

    Xdf, ydf = ds["X"], ds["y"]
    keys = [k for k in ("date", "symbol") if k in Xdf.columns]
    ycol = [c for c in ydf.columns if c not in keys]
    if not (keys and ycol and all(k in ydf.columns for k in keys)):
        return None
    m = Xdf[keys].merge(ydf[keys + [ycol[0]]], on=keys, how="inner")
    # same inner-join _xy_arrays performs → row order identical
    return pd.factorize(m["date"].astype(str))[0]


def _group_sizes(g: np.ndarray) -> list[int]:
    """Run-length group sizes — rows must be group-contiguous."""
    sizes: list[int] = []
    for gv in pd_unique_runs(g):
        sizes.append(int((g == gv).sum()))
    return sizes


def pd_unique_runs(g: np.ndarray):
    """Unique values in order of first appearance (groups contiguous)."""
    seen: dict[Any, None] = {}
    for v in g:
        seen.setdefault(v, None)
    return list(seen)


def evaluate_ranker(
    model_factory: Any,
    X: Any,
    y: Any,
    *,
    groups: np.ndarray,
    model_name: str,
    features: list[str] | None = None,
    target: str = "ltr",
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Learning-to-rank evaluation — LambdaRank with per-date groups.

    ``y`` is treated as a relevance score in [0,1] (e.g. task A_rank
    cross-sectional pctile) and graded to int relevance 0-3 per row —
    ordering within each date group is what lambdarank consumes.
    Metrics: mean per-date Spearman rank IC on the held-out tail.
    """
    import pandas as pd

    X, y = ev._as_arrays(X, y)
    groups = np.asarray(groups)
    n = len(y)
    if n < 60 or len(groups) != n:
        return {"error": f"need >=60 aligned rows, have {n} "
                         f"(groups={len(groups)})"}
    mask = np.isfinite(y)
    X, y, groups = X[mask], y[mask], groups[mask]
    n = len(y)
    if n < 60:
        return {"error": "too few finite labels after NaN drop"}
    # groups must be contiguous runs or lambdarank silently mis-groups
    runs = _group_sizes(groups)
    if sum(runs) != n or len(runs) == 0:
        return {"error": "degenerate groups"}
    # verify contiguity: each unique id appears in exactly one run
    seen: set[Any] = set()
    prev = object()
    contiguous = True
    for gv in groups:
        if gv != prev:
            if gv in seen:
                contiguous = False
                break
            seen.add(gv)
            prev = gv
    if not contiguous:
        return {"error": "groups not contiguous — sort by date first"}

    splits = ev.time_split(n, train_frac=train_frac, val_frac=val_frac)
    # relevance grades: monotone map of y into {0,1,2,3}
    grades = np.clip((y * 4).astype(int), 0, 3)

    def _fit_predict(idx_tr, idx_ev):
        factory = model_factory() if callable(model_factory) \
            else model_factory
        gtr = groups[idx_tr]
        sizes = []
        cur = gtr[0]
        c = 0
        for gv in gtr:
            if gv == cur:
                c += 1
            else:
                sizes.append(c)
                cur, c = gv, 1
        sizes.append(c)
        try:
            factory.fit(X[idx_tr], grades[idx_tr], group=sizes)
        except Exception as exc:  # noqa: BLE001
            return None, f"fit failed: {exc}"
        return factory.predict(X[idx_ev]), None

    pred_te, err = _fit_predict(splits["train"], splits["test"])
    if err:
        return {"error": err}
    # per-date rank IC on test rows (groups within test split)
    ics = []
    gte = groups[splits["test"]]
    yte = y[splits["test"]]
    pte = np.asarray(pred_te, dtype=float)
    for gv in pd_unique_runs(gte):
        m = gte == gv
        if m.sum() >= 10 and np.std(yte[m]) > 0:
            try:
                from scipy.stats import spearmanr
                ics.append(float(spearmanr(pte[m], yte[m]).statistic))
            except Exception:  # noqa: BLE001
                pass
    mean_ic = float(np.mean(ics)) if ics else None
    out = {
        "model": model_name, "task": "ranking", "target": target,
        "n_samples": n, "n_groups": len(runs),
        "label_transform": "relevance grade = int(4*y) clipped to "
                            "{0..3}; assumes y in [0,1]",
        "split": {"method": "contiguous_time",
                  "train_frac": train_frac, "val_frac": val_frac,
                  "sizes": {k: int(len(v)) for k, v in splits.items()}},
        "test": {"mean_rank_ic": round(mean_ic, 4)
                 if mean_ic is not None else None,
                 "n_ic_groups": len(ics),
                 "n": int(len(splits["test"]))},
        "caveat": ("single contiguous split; per-date IC needs >=10 "
                   "members per date — small universes yield few groups"),
    }
    _register_zoo(model_name=model_name, kind="ranking",
                  features=features or [], results=out, seed=seed,
                  status="evaluated")
    return out


def train_eval(
    model_name: str,
    dataset: dict[str, Any],
    *,
    kind: str | None = None,
) -> dict[str, Any]:
    """Train + evaluate one zoo model on a build_dataset() result.

    Routes to evaluate_classifier (binary labels) or evaluate_regressor
    by label kind — caller can override with ``kind``.
    """
    spec = get_model(model_name)
    X, y, feat_cols = _xy_arrays(dataset)
    label_kind = kind or spec["kind"]
    target = f"{dataset.get('task', '?')}_{dataset.get('horizon', '')}"
    feats = feat_cols or list(dataset.get("feature_names") or [])
    if label_kind in ("classification",):
        # binarize non-binary labels defensively
        yv = np.asarray(y, dtype=float)
        uniq = np.unique(yv[np.isfinite(yv)])
        if len(uniq) > 2:
            med = np.nanmedian(yv)
            yv = (yv > med).astype(float)
        return ev.evaluate_classifier(
            spec["factory"], X, yv, model_name=model_name,
            features=feats, target=target, task="classification")
    if label_kind == "ranking":
        groups = _date_groups(dataset)
        if groups is None:
            return {"error": "ranking kind needs date+symbol keys in "
                             "dataset X/y"}
        return evaluate_ranker(
            spec["factory"], X, y, groups=groups, model_name=model_name,
            features=feats, target=target)
    if label_kind in ("regression", "quantile", "volatility",
                      "state_space", "regime", "allocation", "forecasting",
                      "anomaly"):
        return evaluate_regressor(
            spec["factory"], X, y, model_name=model_name,
            features=feats, target=target)
    raise ValueError(f"unhandled kind {label_kind!r} for {model_name}")


_METRIC_PREFERENCE = ["directional_acc", "auc", "accuracy", "r2",
                      "pos_f1", "rmse"]


def compare(results: list[dict[str, Any]],
            metric: str | None = None) -> list[dict[str, Any]]:
    """Rank evaluation results by test-split metric (higher better,
    except rmse/mae).

    ``metric=None`` auto-picks the first metric in _METRIC_PREFERENCE
    present in the results — so mixed classification/regression boards
    still rank sensibly.
    """
    if metric is None:
        for cand in _METRIC_PREFERENCE:
            if any(isinstance((r.get("test") or {}).get(cand),
                              (int, float)) for r in results):
                metric = cand
                break
        else:
            return []
    lower_better = {"rmse", "mae", "log_loss", "brier"}
    rows = []
    for r in results:
        test = r.get("test") or {}
        val = test.get(metric)
        if val is None:
            # try top-level metrics from classifier harness
            val = test.get(metric)
        rows.append({"model": r.get("model"), "metric": metric,
                     "value": val, "test": test})
    valid = [r for r in rows if isinstance(r["value"], (int, float))]
    valid.sort(key=lambda r: r["value"],
               reverse=(metric not in lower_better))
    for i, r in enumerate(valid):
        r["rank"] = i + 1
    return valid


# ---------------------------------------------------------------------------
# Lifecycle persistence (model_registry table)
# ---------------------------------------------------------------------------


def _register_zoo(*, model_name: str, kind: str,
                  features: list[str] | None,
                  results: dict[str, Any], seed: int,
                  status: str) -> dict[str, Any]:
    rec = {
        "id": uuid.uuid4().hex[:12],
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_name": model_name,
        "kind": kind, "features": features or [], "seed": seed,
        "status": status, "results": results,
    }
    from apex.ml.evaluate import REGISTRY_PATH
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY_PATH.open("a", encoding="utf-8") as f:
        f.write(__import__("json").dumps(rec, default=str) + "\n")
    return rec


def promote(model_name: str, version: str = "v1",
            kind: str = "classifier",
            params: dict | None = None,
            metrics: dict | None = None,
            status: str = "shadow") -> dict[str, Any]:
    """Register/persist a model lifecycle state in the DB table."""
    from apex.db import SessionLocal
    from apex.models import ModelRegistry

    allowed = {"candidate", "shadow", "production", "retired"}
    if status not in allowed:
        raise ValueError(f"status must be one of {sorted(allowed)}")
    with SessionLocal() as s:
        row = s.execute(
            __import__("sqlalchemy").select(ModelRegistry).where(
                ModelRegistry.name == model_name,
                ModelRegistry.version == version)).scalar_one_or_none()
        if row is None:
            row = ModelRegistry(name=model_name, version=version,
                                kind=kind)
            s.add(row)
        row.status = status
        if params is not None:
            row.params = params
        if metrics is not None:
            row.metrics = metrics
        s.commit()
        return {"name": model_name, "version": version,
                "status": row.status, "kind": row.kind}


def registry_rows(status: str | None = None) -> list[dict[str, Any]]:
    from sqlalchemy import select

    from apex.db import SessionLocal
    from apex.models import ModelRegistry

    with SessionLocal() as s:
        q = select(ModelRegistry)
        if status:
            q = q.where(ModelRegistry.status == status)
        rows = s.execute(q).scalars().all()
        return [{"name": r.name, "version": r.version, "kind": r.kind,
                 "status": r.status, "metrics": r.metrics,
                 "created_at": str(r.created_at)} for r in rows]


__all__ = [
    "ZOO", "FAMILIES", "zoo_status", "get_model", "train_eval",
    "evaluate_regressor", "compare", "promote", "registry_rows",
]
