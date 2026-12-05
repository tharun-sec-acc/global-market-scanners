"""ML model evaluation harness — dependency-free by design.

The venv does not ship sklearn/scipy; this harness therefore accepts ANY
estimator implementing ``fit(X, y)`` + ``predict_proba(X)`` (or
``predict``) and implements all metrics in numpy. sklearn estimators,
gradient boosting, or a hand-rolled logistic all plug in identically.

What it enforces (spec Part 5/7/13):
- **Time-aware split**: contiguous train → validation → test blocks;
  NO shuffling (shuffling time series leaks the future into training).
- Metrics: accuracy, macro precision/recall/F1, log-loss, Brier,
  AUC (Mann-Whitney), plus a calibration table.
- Every run is appended to ``data/model_registry.jsonl`` — model family,
  version, features, target, split methodology, seed, metrics, and known
  limitations. Failed runs are recorded too.

Laws: an estimator that cannot produce probabilities gets log-loss/Brier
as null — never imputed. AUC is only reported with both classes present.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from apex.config import SETTINGS

REGISTRY_PATH = SETTINGS.data_dir / "model_registry.jsonl"


def _as_arrays(X: Any, y: Any):
    """Accept lists/arrays/DataFrames → float matrix + int labels."""
    import pandas as pd

    if isinstance(X, pd.DataFrame):
        X = X.to_numpy(dtype=float)
    else:
        X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    return X, y


def time_split(
    n: int, *, train_frac: float = 0.6, val_frac: float = 0.2,
) -> dict[str, np.ndarray]:
    """Contiguous time-ordered split — indices, never shuffled."""
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return {
        "train": np.arange(0, n_train),
        "val": np.arange(n_train, n_train + n_val),
        "test": np.arange(n_train + n_val, n),
    }


def _proba(model: Any, X: np.ndarray) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
        p = np.asarray(p)
        return p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p
    if hasattr(model, "decision_function"):
        d = np.asarray(model.decision_function(X), dtype=float)
        # squash to (0,1) via logistic — documented approximation
        return 1.0 / (1.0 + np.exp(-d))
    return None


def _metrics(y_true: np.ndarray, y_pred: np.ndarray,
             proba: np.ndarray | None) -> dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    n = len(y_true)
    out: dict[str, Any] = {"n": int(n)}
    if n == 0:
        return out
    out["accuracy"] = round(float((y_true == y_pred).mean()), 4)
    # per-class precision/recall/f1 (binary)
    for cls, name in ((1, "pos"), (0, "neg")):
        tp = int(((y_true == cls) & (y_pred == cls)).sum())
        fp = int(((y_true != cls) & (y_pred == cls)).sum())
        fn = int(((y_true == cls) & (y_pred != cls)).sum())
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        f1 = (2 * prec * rec / (prec + rec)
              if prec is not None and rec is not None and (prec + rec)
              else None)
        out[f"{name}_precision"] = round(prec, 4) if prec is not None else None
        out[f"{name}_recall"] = round(rec, 4) if rec is not None else None
        out[f"{name}_f1"] = round(f1, 4) if f1 is not None else None
    if proba is not None and set(y_true) == {0, 1}:
        p = np.clip(np.asarray(proba, dtype=float), 1e-9, 1 - 1e-9)
        out["log_loss"] = round(float(
            -(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)).mean()), 4)
        out["brier"] = round(float(((p - y_true) ** 2).mean()), 4)
        # AUC via Mann-Whitney rank statistic
        order = np.argsort(p)
        ranks = np.empty(n, dtype=float)
        ranks[order] = np.arange(1, n + 1)
        # average ranks for ties
        _, inv, counts = np.unique(p, return_inverse=True,
                                   return_counts=True)
        if (counts > 1).any():
            sums = np.zeros(len(counts))
            np.add.at(sums, inv, ranks)
            avg = sums / counts
            ranks = avg[inv]
        n_pos = int(y_true.sum())
        n_neg = n - n_pos
        if n_pos and n_neg:
            auc = (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) \
                / (n_pos * n_neg)
            out["auc"] = round(float(auc), 4)
        # calibration table (10 bins)
        bins = np.linspace(0, 1, 11)
        cal = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
            if m.sum() >= 5:
                cal.append({"bin": f"{lo:.1f}-{hi:.1f}",
                            "n": int(m.sum()),
                            "mean_pred": round(float(p[m].mean()), 3),
                            "actual_rate": round(float(y_true[m].mean()), 3)})
        out["calibration"] = cal
    else:
        out["log_loss"] = None
        out["brier"] = None
        out["auc"] = None
        out["note"] = "probabilities unavailable or single-class labels"
    return out


def evaluate_classifier(
    model_factory: Any,
    X: Any,
    y: Any,
    *,
    model_name: str,
    features: list[str] | None = None,
    target: str = "binary_outcome",
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
    task: str = "classification",
) -> dict[str, Any]:
    """Time-split evaluation of a classifier factory.

    ``model_factory``: callable() -> estimator, OR an already-fitted-style
    estimator instance (we clone by calling it if callable-with-no-args is
    impossible — for sklearn use ``lambda: LogisticRegression()``).
    Returns metrics on train/val/test plus a registry record.
    """
    X, y = _as_arrays(X, y)
    n = len(y)
    if n < 30:
        return {"error": f"need >=30 samples for a meaningful split, have {n}"}
    classes = set(np.unique(y).tolist())
    if classes - {0, 1}:
        return {"error": f"binary {target} expected, got classes {classes}"}
    if len(classes) < 2:
        return {"error": "single-class labels — nothing to evaluate"}

    splits = time_split(n, train_frac=train_frac, val_frac=val_frac)
    factory = model_factory() if callable(model_factory) else model_factory
    try:
        factory.fit(X[splits["train"]], y[splits["train"]])
    except Exception as exc:  # noqa: BLE001
        rec = _register(model_name=model_name, features=features,
                        target=target, task=task, seed=seed,
                        results={"error": f"fit failed: {exc}"},
                        status="failed")
        return {"error": f"fit failed: {exc}", "experiment_id": rec["id"]}

    out: dict[str, Any] = {
        "model": model_name, "task": task, "target": target,
        "n_samples": n,
        "split": {"method": "contiguous_time", "train_frac": train_frac,
                  "val_frac": val_frac,
                  "sizes": {k: int(len(v)) for k, v in splits.items()}},
        "seed": seed,
    }
    for part in ("train", "val", "test"):
        idx = splits[part]
        if len(idx) == 0:
            out[part] = {"error": "empty split"}
            continue
        proba = _proba(factory, X[idx])
        if proba is None:
            pred = np.asarray(factory.predict(X[idx]))
        else:
            pred = (proba >= 0.5).astype(int)
        out[part] = _metrics(y[idx], pred, proba)

    # registry record — test metrics are what count; val used for selection
    rec = _register(
        model_name=model_name, features=features, target=target,
        task=task, seed=seed,
        results={"train": out["train"], "val": out["val"],
                 "test": out["test"], "split": out["split"]},
        status="evaluated",
        notes="probabilities via predict_proba" if _proba(factory, X[:1]) \
            is not None else "no predict_proba — proba metrics null",
    )
    out["registry_id"] = rec["id"]
    out["caveat"] = ("single contiguous split; walk-forward CV and "
                     "purged/embargoed CV are not yet implemented — treat "
                     "test metrics as one draw, not a distribution")
    return out


def _register(*, model_name: str, features: list[str] | None,
              target: str, task: str, seed: int,
              results: dict[str, Any], status: str,
              notes: str = "") -> dict[str, Any]:
    rec = {
        "id": uuid.uuid4().hex[:12],
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_family": model_name.split(":")[0],
        "model_name": model_name,
        "task": task, "target": target,
        "features": features or [],
        "seed": seed,
        "validation_method": "contiguous_time_split_60_20_20",
        "status": status,
        "results": results,
        "known_limitations": notes or (
            "no calibration guarantee; single split; feature drift unchecked"),
    }
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REGISTRY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    # canonical experiment log (model_runs table) — best-effort; a DB
    # failure must not break evaluation
    try:
        from apex.ml import contracts as _contracts
        run = _contracts.record_run(
            model_name=model_name, task=task,
            kind="classification" if task == "classification"
            else "regression",
            features=features or [], seed=seed,
            metrics=results,
            status="completed" if status == "evaluated" else status,
            notes=notes or rec["known_limitations"])
        if run.get("run_id"):
            rec["run_id"] = run["run_id"]
    except Exception:  # noqa: BLE001
        pass
    return rec


def list_registry(limit: int = 100) -> list[dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return []
    lines = REGISTRY_PATH.read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines[-limit:]:
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    out = list(reversed(out))
    # the JSONL is an append-only eval log — the same model is often
    # re-evaluated; the registry view should show each model once,
    # keeping its most recent evaluation
    seen: set[tuple] = set()
    deduped = []
    for rec in out:
        key = (rec.get("model_name"), rec.get("kind"),
               (rec.get("results") or {}).get("task"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(rec)
    return deduped


def available_estimators() -> dict[str, Any]:
    """Report which optional ML deps are importable — honest capability map."""
    try:
        import sklearn  # noqa: F401
        harness = ("numpy baselines built-in; sklearn available — "
                   "use factories in apex.ml.models")
    except ImportError:
        harness = "dependency-free (numpy only)"
    out: dict[str, Any] = {"harness": harness}
    for mod in ("sklearn", "scipy", "statsmodels", "xgboost", "lightgbm",
                "arch", "shap"):
        try:
            __import__(mod)
            out[mod] = "available"
        except ImportError:
            out[mod] = "not installed"
    return out
