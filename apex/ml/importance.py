"""Feature importance — permutation + model-native.

Permutation importance is the honest default: shuffle each feature on
the *test* fold and measure metric degradation. Model-native
(feature_importances_) is reported too when the estimator exposes it,
but permutation is what survives correlated-feature cheating.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from apex.ml import zoo
from apex.logging import get_logger

log = get_logger("apex.ml.feature_importance")


def permutation_importance(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    kind: str = "classification",
    n_repeats: int = 5,
    seed: int = 42,
    metric: str | None = None,
) -> dict[str, Any]:
    """Fit on first 70% (time order assumed upstream), permute on rest.

    Returns per-feature importance = mean(metric drop) across repeats,
    plus std. Positive = feature helps; negative = hurts (noise).
    """
    rng = np.random.default_rng(seed)
    spec = zoo.get_model(model_name)
    n = len(y)
    split = int(n * 0.7)
    Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]

    est = spec["factory"]()
    est.fit(Xtr, ytr)

    def score(Xa, ya):
        if kind == "classification":
            if hasattr(est, "predict_proba"):
                p = est.predict_proba(Xa)
                pos = list(est.classes_).index(1) \
                    if 1 in list(est.classes_) else -1
                pred = (p[:, pos] > 0.5).astype(int) if pos >= 0 \
                    else est.predict(Xa)
            else:
                pred = est.predict(Xa)
            acc = float(np.mean(pred == ya))
            return acc
        pred = est.predict(Xa)
        return float(1.0 - np.mean(np.abs(pred - ya)
                                   / (np.std(ya) + 1e-9)))

    baseline = score(Xte, yte)
    rows = []
    for j, fname in enumerate(feature_names):
        drops = []
        for _ in range(n_repeats):
            Xp = Xte.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(baseline - score(Xp, yte))
        rows.append({
            "feature": fname,
            "importance": round(float(np.mean(drops)), 5),
            "std": round(float(np.std(drops)), 5),
        })
    rows.sort(key=lambda r: r["importance"], reverse=True)
    native = None
    if hasattr(est, "feature_importances_"):
        native = sorted(
            [{"feature": feature_names[i],
              "importance": round(float(v), 5)}
             for i, v in enumerate(est.feature_importances_)],
            key=lambda r: r["importance"], reverse=True)
    return {
        "model": model_name, "kind": kind,
        "baseline_metric": round(baseline, 5),
        "metric": "accuracy" if kind == "classification"
                  else "1 - scaled_MAE",
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "permutation": rows,
        "native_importance": native,
        "note": ("permutation importance on the held-out tail; "
                 "near-zero/negative values mean the feature adds "
                 "nothing out-of-sample for this model"),
    }


__all__ = ["permutation_importance"]
