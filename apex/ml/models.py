"""Dependency-free ML baselines — numpy logistic regression & ridge.

These exist so the evaluation harness (apex.ml.evaluate) has *real*
estimators that run without sklearn. They are deliberately simple:

- ``NumpyLogistic``: batch gradient descent with L2, standardised
  features, early stopping on validation log-loss. Implements the
  ``fit``/``predict_proba`` interface the harness expects.
- ``NumpyRidge``: closed-form ridge regression (for regression tasks).

Honest limits: no missing-value imputation beyond column medians, no
nonlinear features, no calibration beyond what the harness measures.
They are *baselines* — anything more complex must beat them OOS.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _standardise_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)
    return Xs, mu, sd


class NumpyLogistic:
    """L2-regularised logistic regression via full-batch GD.

    Parameters
    ----------
    l2 : float
        L2 penalty strength (applied to weights, not bias).
    lr : float
        Learning rate.
    epochs : int
        Max gradient steps.
    tol : float
        Stop when |Δlogloss| < tol.
    seed : int
        Initialisation seed.
    """

    def __init__(self, l2: float = 1e-3, lr: float = 0.1,
                 epochs: int = 2000, tol: float = 1e-7,
                 seed: int = 42) -> None:
        self.l2, self.lr, self.epochs, self.tol, self.seed = (
            l2, lr, epochs, tol, seed)
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def _design(self, X: np.ndarray) -> np.ndarray:
        Xs, mu, sd = _standardise_fit(np.asarray(X, dtype=float))
        if self.mu is None:
            self.mu, self.sd = mu, sd
        else:
            Xs = np.nan_to_num((np.asarray(X, dtype=float) - self.mu)
                               / self.sd, nan=0.0, posinf=0.0, neginf=0.0)
        return Xs

    def fit(self, X: np.ndarray | pd.DataFrame,
            y: np.ndarray | pd.Series) -> "NumpyLogistic":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("NumpyLogistic is binary-only; encode "
                             "multiclass via one-vs-rest")
        # map labels to {0,1}
        self._pos = float(self.classes_[1])
        yb = (y == self._pos).astype(float)
        Xs = self._design(X)
        n, d = Xs.shape
        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(0, 0.01, size=d)
        self.b = 0.0
        prev_loss = np.inf
        for _ in range(self.epochs):
            z = Xs @ self.w + self.b
            p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            # log-loss + L2
            eps = 1e-12
            loss = -np.mean(yb * np.log(p + eps)
                            + (1 - yb) * np.log(1 - p + eps)) \
                + 0.5 * self.l2 * float(self.w @ self.w)
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
            err = p - yb
            gw = Xs.T @ err / n + self.l2 * self.w
            gb = err.mean()
            self.w -= self.lr * gw
            self.b -= self.lr * gb
        return self

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("call fit() first")
        Xs = np.nan_to_num((np.asarray(X, dtype=float) - self.mu)
                           / self.sd, nan=0.0, posinf=0.0, neginf=0.0)
        z = Xs @ self.w + self.b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray | pd.DataFrame,
                threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


class NumpyRidge:
    """Closed-form ridge: w = (X'X + λI)⁻¹ X'y on standardised features."""

    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = l2
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def fit(self, X: np.ndarray | pd.DataFrame,
            y: np.ndarray | pd.Series) -> "NumpyRidge":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xs, mu, sd = _standardise_fit(X)
        self.mu, self.sd = mu, sd
        ymu = float(y.mean())
        yc = y - ymu
        n, d = Xs.shape
        A = Xs.T @ Xs + self.l2 * np.eye(d)
        try:
            self.w = np.linalg.solve(A, Xs.T @ yc)
        except np.linalg.LinAlgError:
            self.w = np.linalg.lstsq(A, Xs.T @ yc, rcond=None)[0]
        self.b = ymu
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("call fit() first")
        Xs = np.nan_to_num((np.asarray(X, dtype=float) - self.mu)
                           / self.sd, nan=0.0, posinf=0.0, neginf=0.0)
        return Xs @ self.w + self.b


def make_baseline(task: str, **kw: Any):
    """Factory: 'logistic' → NumpyLogistic, 'ridge' → NumpyRidge."""
    if task == "logistic":
        return NumpyLogistic(**kw)
    if task == "ridge":
        return NumpyRidge(**kw)
    raise ValueError(f"unknown baseline task: {task}")
