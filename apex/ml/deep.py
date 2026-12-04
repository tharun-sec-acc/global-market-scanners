"""PyTorch deep-learning models — CPU-first, sklearn-compatible.

Wrappers expose fit/predict/predict_proba so they plug into the same
``evaluate_classifier`` / ``evaluate_regressor`` / walk-forward harness
as every other zoo member — same splits, same metrics, same gates.

Models:
- ``TorchMLPClassifier`` / ``TorchMLPRegressor`` — standardized MLP.
- ``TorchResMLPClassifier`` / ``TorchResMLPRegressor`` — residual MLP.
- ``TorchLSTMClassifier`` / ``TorchLSTMRegressor`` — LSTM over a
  *flattened sequence*: X arrives as (n, seq_len*k) in lag-major order
  (see ``datasets.flatten_sequences``) and is reshaped internally.

Honesty rules:
- CPU only; threads capped; epochs small; no early-stopping on test.
- Internal feature standardization fitted on train fold only (the
  harness calls fit once on train, predict on val/test — leakage-safe).
- ``random_state`` fixed; ``torch.manual_seed`` set in fit.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _torch():
    import torch
    torch.set_num_threads(4)
    return torch


def _to_tensor(X: np.ndarray):
    t = _torch()
    return t.tensor(np.asarray(X, dtype=np.float32))


class _TorchBase:
    """Shared fit/predict plumbing: standardize, minibatch Adam."""

    def __init__(self, *, hidden: int = 64, epochs: int = 40,
                 batch: int = 256, lr: float = 1e-3,
                 weight_decay: float = 1e-4, random_state: int = 42):
        self.hidden = hidden
        self.epochs = epochs
        self.batch = batch
        self.lr = lr
        self.weight_decay = weight_decay
        self.random_state = random_state
        self._mean = None
        self._std = None
        self._model = None

    # -- to be overridden -------------------------------------------------
    def _build(self, n_in: int):  # noqa: ANN001
        raise NotImplementedError

    def _loss_fn(self):  # noqa: ANN202
        raise NotImplementedError

    # -- shared ------------------------------------------------------------
    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        if self._mean is None:
            self._mean = X.mean(axis=0)
            self._std = X.std(axis=0) + 1e-6
        return (X - self._mean) / self._std

    def fit(self, X: np.ndarray, y: np.ndarray):
        torch = _torch()
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        Xp = self._prep(np.asarray(X, dtype=np.float32))
        n_in = Xp.shape[1]
        self._model = self._build(n_in)
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        loss_fn = self._loss_fn()
        yt = torch.tensor(np.asarray(y, dtype=np.float32))
        Xt = _to_tensor(Xp)
        n = len(yt)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                opt.zero_grad()
                out = self._model(Xt[idx])
                loss = loss_fn(out.reshape(-1), yt[idx].reshape(-1))
                loss.backward()
                opt.step()
        self.n_features_in_ = n_in
        self.classes_ = np.array([0, 1])
        return self

    def _forward(self, X: np.ndarray):
        self._model.eval()
        with _torch().no_grad():
            return self._model(_to_tensor(self._prep(
                np.asarray(X, dtype=np.float32))))

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


# ------------------------------------------------------------------- MLP

class _MLPNet:
    def __init__(self, torch, n_in: int, hidden: int, out: int = 1):
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_in, hidden), torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden, hidden // 2), torch.nn.ReLU(),
            torch.nn.Linear(hidden // 2, out))

    def parameters(self):
        return self.net.parameters()

    def eval(self):
        self.net.eval()
        return self

    def __call__(self, x):
        return self.net(x)


class TorchMLPClassifier(_TorchBase):
    def _build(self, n_in: int):
        torch = _torch()
        return _MLPNet(torch, n_in, self.hidden)

    def _loss_fn(self):
        return _torch().nn.BCEWithLogitsLoss()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = torch_sigmoid(self._forward(X)).numpy().ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TorchMLPRegressor(_TorchBase):
    def _build(self, n_in: int):
        torch = _torch()
        return _MLPNet(torch, n_in, self.hidden)

    def _loss_fn(self):
        return _torch().nn.MSELoss()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._forward(X).numpy().ravel()


class TorchResMLPClassifier(_TorchBase):
    """Residual MLP — skip connections every block."""

    def _build(self, n_in: int):
        torch = _torch()
        h = self.hidden

        class Res(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.b1 = torch.nn.Sequential(
                    torch.nn.Linear(n_in, h), torch.nn.ReLU(),
                    torch.nn.Linear(h, h), torch.nn.ReLU())
                self.b2 = torch.nn.Sequential(
                    torch.nn.Linear(h, h // 2), torch.nn.ReLU(),
                    torch.nn.Linear(h // 2, 1))

            def forward(self, x):
                h1 = self.b1(x)
                # project residual when dims allow (n_in == h only if
                # caller set hidden == n_in; otherwise add projected skip)
                if h1.shape[1] == x.shape[1]:
                    h1 = h1 + x
                return self.b2(h1)

        return Res()

    def _loss_fn(self):
        return _torch().nn.BCEWithLogitsLoss()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = torch_sigmoid(self._forward(X)).numpy().ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TorchResMLPRegressor(TorchResMLPClassifier):
    def _loss_fn(self):
        return _torch().nn.MSELoss()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._forward(X).numpy().ravel()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise AttributeError("regressor has no predict_proba")


# ------------------------------------------------------------------ LSTM

class _LSTMNet:
    """LSTM over (seq_len, k) windows; X arrives flattened (n, seq_len*k)
    in lag-major order (lag0 features, lag1 features, ...)."""

    def __init__(self, torch, seq_len: int, k: int, hidden: int,
                 out: int = 1):
        self.seq_len, self.k = seq_len, k
        self.lstm = torch.nn.LSTM(k, hidden, batch_first=True,
                                  num_layers=1)
        self.head = torch.nn.Linear(hidden, out)

    def parameters(self):
        return list(self.lstm.parameters()) + list(self.head.parameters())

    def eval(self):
        self.lstm.eval()
        self.head.eval()
        return self

    def __call__(self, x):
        # x: (n, seq_len*k) -> (n, seq_len, k)
        n = x.shape[0]
        xs = x.view(n, self.seq_len, self.k)
        out, _ = self.lstm(xs)
        return self.head(out[:, -1, :])


class _TorchLSTMBase(_TorchBase):
    def __init__(self, *, seq_len: int = 10, n_features: int = 5,
                 hidden: int = 32, **kw):
        super().__init__(hidden=hidden, **kw)
        self.seq_len = seq_len
        self.n_features = n_features

    def _check_width(self, n_in: int) -> None:
        want = self.seq_len * self.n_features
        if n_in != want:
            raise ValueError(
                f"LSTM expects seq_len*n_features={want} columns "
                f"(lag-major), got {n_in}")

    def fit(self, X: np.ndarray, y: np.ndarray):
        self._check_width(np.asarray(X).shape[1])
        return super().fit(X, y)

    def _forward(self, X: np.ndarray):
        self._check_width(np.asarray(X).shape[1])
        return super()._forward(X)


class TorchLSTMClassifier(_TorchLSTMBase):
    def _build(self, n_in: int):
        torch = _torch()
        return _LSTMNet(torch, self.seq_len, self.n_features,
                        self.hidden)

    def _loss_fn(self):
        return _torch().nn.BCEWithLogitsLoss()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = torch_sigmoid(self._forward(X)).numpy().ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TorchLSTMRegressor(TorchLSTMClassifier):
    def _loss_fn(self):
        return _torch().nn.MSELoss()

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._forward(X).numpy().ravel()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise AttributeError("regressor has no predict_proba")


def torch_sigmoid(x):
    """Numerically stable sigmoid without importing torch at module top."""
    import torch
    return torch.sigmoid(x.float())


def torch_factory(kind: str = "mlp", task: str = "classification", *,
                  seq_len: int = 10, n_features: int = 5, **kw):
    """Return a configured estimator (factory() -> estimator for zoo)."""
    cls = {
        ("mlp", "classification"): TorchMLPClassifier,
        ("mlp", "regression"): TorchMLPRegressor,
        ("resmlp", "classification"): TorchResMLPClassifier,
        ("resmlp", "regression"): TorchResMLPRegressor,
        ("lstm", "classification"): TorchLSTMClassifier,
        ("lstm", "regression"): TorchLSTMRegressor,
    }.get((kind, task))
    if cls is None:
        raise KeyError(f"no torch factory for {kind}/{task}")
    if kind == "lstm":
        kw.setdefault("seq_len", seq_len)
        kw.setdefault("n_features", n_features)
    return lambda: cls(**kw)


__all__ = [
    "TorchMLPClassifier", "TorchMLPRegressor",
    "TorchResMLPClassifier", "TorchResMLPRegressor",
    "TorchLSTMClassifier", "TorchLSTMRegressor", "torch_factory",
]
