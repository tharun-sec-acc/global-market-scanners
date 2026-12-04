"""Per-series statistical model runners — ARIMA/SARIMA, GARCH/EGARCH,
Kalman local-level, and (if hmmlearn is installable) Gaussian HMM.

These are *univariate* models: they fit one price/return series at a
time, not the cross-sectional panel. They exist to answer a different
question than the zoo — "what does this series' own dynamics imply for
the next h sessions?" — and to serve as honest baselines that any
panel model must beat.

Every runner:
- takes a bar DataFrame (date/open/high/low/close/volume),
- uses log returns (ARIMA/Kalman/HMM) or raw returns (GARCH),
- refits on the trailing window only (no lookahead),
- returns a forecast dict: point path, interval where available,
  fitted params, diagnostics, and a plain-language regime note.

Failures are returned as ``{"error": ...}`` — never raised — so a
single bad series can't kill a universe scan.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.logging import get_logger

log = get_logger("apex.ml.statistical")

MIN_BARS = 120


def _returns(df: pd.DataFrame) -> pd.Series:
    """Log returns indexed by date; NaNs dropped."""
    close = pd.to_numeric(df["close"], errors="coerce").dropna()
    ret = np.log(close / close.shift(1)).dropna()
    return ret


def _frame(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
    return d.sort_values("date").reset_index(drop=True)


def _ok(series: pd.Series) -> bool:
    return len(series.dropna()) >= MIN_BARS and series.std() > 0


# ---------------------------------------------------------------- ARIMA

def run_arima(df: pd.DataFrame, *, order: tuple[int, int, int] = (1, 0, 1),
              horizon: int = 20, window: int | None = None,
              seasonal: tuple[int, int, int, int] | None = None
              ) -> dict[str, Any]:
    """ARIMA (or SARIMA when ``seasonal=(P,D,Q,s)``) on log returns.

    Forecast is in *return* space; price path = last_close * cumprod.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError:
        return {"error": "statsmodels not installed"}
    d = _frame(df)
    ret = _returns(d)
    if window:
        ret = ret.iloc[-window:]
    if not _ok(ret):
        return {"error": f"need >={MIN_BARS} clean returns"}
    try:
        if seasonal:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            model = SARIMAX(ret, order=order, seasonal_order=seasonal,
                            enforce_stationarity=False,
                            enforce_invertibility=False)
        else:
            model = ARIMA(ret, order=order)
        fit = model.fit()
        fc = fit.get_forecast(steps=horizon)
        mean = np.asarray(fc.predicted_mean)
        ci = np.asarray(fc.conf_int(alpha=0.10))
        last_close = float(d["close"].iloc[-1])
        cum = np.cumprod(1.0 + mean)
        path = [round(last_close * float(c), 4) for c in cum]
        return {
            "model": "sarima" if seasonal else "arima",
            "order": order, "seasonal": seasonal,
            "n_obs": int(len(ret)),
            "aic": round(float(fit.aic), 2),
            "params": {k: round(float(v), 6)
                       for k, v in fit.params.items()},
            "forecast_returns_mean": [round(float(x), 6)
                                      for x in mean[:10]],
            "forecast_price_path": path,
            "interval_90_price": [
                round(last_close * float(np.prod(1.0 + ci[:, 0])), 4),
                round(last_close * float(np.prod(1.0 + ci[:, 1])), 4),
            ],
            "horizon": horizon,
            "note": ("return-space forecast; price path assumes "
                     "independent compounding of mean returns"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


# ---------------------------------------------------------------- GARCH

def run_garch(df: pd.DataFrame, *, model: str = "GARCH",
              horizon: int = 20, window: int | None = None
              ) -> dict[str, Any]:
    """GARCH(1,1) / EGARCH(1,1) volatility forecast on returns.

    Returns the *volatility* path (annualised %) and the last fitted
    conditional sigma — not a price direction call.
    """
    try:
        from arch import arch_model
    except ImportError:
        return {"error": "arch package not installed"}
    d = _frame(df)
    close = pd.to_numeric(d["close"], errors="coerce").dropna()
    ret = close.pct_change().dropna() * 100.0  # arch expects %-scale
    if window:
        ret = ret.iloc[-window:]
    if not _ok(ret / 100.0) or len(ret) < 200:
        return {"error": "need >=200 clean returns for GARCH"}
    ret.index = pd.RangeIndex(len(ret))  # arch dislikes DatetimeIndex gaps
    try:
        am = arch_model(ret, vol=model, p=1, q=1,
                        dist="normal", rescale=False)
        fit = am.fit(disp="off", show_warning=False)
        fc = fit.forecast(horizon=horizon, reindex=False)
        var = np.asarray(fc.variance.iloc[-1].values, dtype=float)
        sigma_path = np.sqrt(np.maximum(var, 0.0))
        params = fit.params
        out = {
            "model": f"{model}(1,1)",
            "n_obs": int(len(ret)),
            "aic": round(float(fit.aic), 2),
            "params": {k: round(float(v), 6)
                       for k, v in params.items()},
            "vol_forecast_ann_pct": [round(float(s) * np.sqrt(252), 3)
                                     for s in sigma_path],
            "last_cond_vol_ann_pct": round(
                float(np.sqrt(fit.conditional_volatility.iloc[-1] ** 2)
                      * np.sqrt(252)), 3),
            "persistence": round(
                float(params.get("alpha[1]", np.nan))
                + float(params.get("beta[1]", np.nan)), 4)
                if not np.isnan(params.get("alpha[1]", np.nan)) else None,
            "horizon": horizon,
            "note": ("volatility forecast only — GARCH says nothing "
                     "about direction; use alongside a return model"),
        }
        if model.upper() == "EGARCH":
            out["leverage_gamma"] = round(
                float(params.get("gamma[1]", np.nan)), 4) \
                if "gamma[1]" in params else None
        return out
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


# ---------------------------------------------------------------- KALMAN

def run_kalman(df: pd.DataFrame, *, horizon: int = 20,
               window: int | None = None) -> dict[str, Any]:
    """Local-level state-space model on log prices.

    State = (level, trend); observation = log close. The filtered
    level at 'now' is the model's best estimate of fair value; the
    forecast is level + drift*horizon with growing bands.
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        return {"error": "statsmodels not installed"}
    d = _frame(df)
    close = pd.to_numeric(d["close"], errors="coerce").dropna()
    if window:
        close = close.iloc[-window:]
    if len(close) < MIN_BARS:
        return {"error": f"need >={MIN_BARS} clean closes"}
    y = np.log(close.values)
    try:
        mod = sm.tsa.UnobservedComponents(
            y, level="local linear trend")
        fit = mod.fit(disp=False)
        fc = fit.get_forecast(steps=horizon)
        mean = np.asarray(fc.predicted_mean)
        ci = np.asarray(fc.conf_int(alpha=0.10))
        last_level = float(fit.filtered_state[0, -1])
        last_close = float(close.iloc[-1])
        path = [round(float(np.exp(m)), 4) for m in mean]
        return {
            "model": "kalman_local_linear_trend",
            "n_obs": int(len(y)),
            "aic": round(float(fit.aic), 2),
            "filtered_level_log": round(last_level, 6),
            "level_vs_close_pct": round(
                (np.exp(last_level) / last_close - 1) * 100, 3),
            "forecast_price_path": path,
            "interval_90_price": [
                round(float(np.exp(ci[0, 0])), 4),
                round(float(np.exp(ci[-1, -1])), 4),
            ],
            "horizon": horizon,
            "note": ("level-vs-close gap is a mean-reversion hint, not "
                     "a signal; bands widen ~sqrt(h)"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


# ------------------------------------------------------------------ HMM

def run_hmm(df: pd.DataFrame, *, n_states: int = 2, horizon: int = 20,
            window: int | None = None) -> dict[str, Any]:
    """Gaussian HMM on (return, |return|) — 2-3 regime model.

    Reports the current regime, per-state mean/vol, and transition
    matrix. Regime persistence is the useful output; point forecasts
    from HMMs are weak and we say so.
    """
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError:
        return {"error": "hmmlearn not installed (no cp314 wheel)"}
    d = _frame(df)
    ret = _returns(d)
    if window:
        ret = ret.iloc[-window:]
    if not _ok(ret):
        return {"error": f"need >={MIN_BARS} clean returns"}
    X = np.column_stack([ret.values, np.abs(ret.values)])
    try:
        model = GaussianHMM(n_components=n_states, covariance_type="diag",
                            n_iter=100, random_state=42)
        model.fit(X)
        states = model.predict(X)
        cur = int(states[-1])
        means = model.means_[:, 0]
        vols = np.sqrt(model.covars_[:, 0, 0])
        trans = model.transmat_
        order = np.argsort(means)  # state 0 = lowest mean return
        regime_name = {int(order[0]): "low/negative drift",
                       int(order[-1]): "high drift"}
        for i in range(len(order)):
            regime_name.setdefault(int(order[i]), f"state {i}")
        return {
            "model": "gaussian_hmm",
            "n_states": n_states,
            "n_obs": int(len(ret)),
            "current_state": cur,
            "current_regime": regime_name.get(cur, f"state {cur}"),
            "state_means_ret": {int(i): round(float(means[i]), 6)
                                for i in range(n_states)},
            "state_vols_ret": {int(i): round(float(vols[i]), 6)
                               for i in range(n_states)},
            "transition_matrix": [[round(float(x), 4) for x in row]
                                  for row in trans],
            "expected_duration_days": {
                int(i): (round(1.0 / max(1e-6, 1 - trans[i, i]), 1)
                        if trans[i, i] < 1 else None)
                for i in range(n_states)},
            "horizon": horizon,
            "note": ("regime classification only — HMM point forecasts "
                     "on daily returns are not reliable; use the "
                     "transition matrix for regime-persistence odds"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def run_gmm(df: pd.DataFrame, *, n_states: int = 2,
            horizon: int = 20, window: int | None = None
            ) -> dict[str, Any]:
    """Gaussian-mixture regime clustering on (return, |return|).

    Honest alternative to HMM while hmmlearn is unavailable: a GMM
    captures *contemporaneous* regime structure but has NO temporal
    transition model — regime persistence must be estimated separately
    (we report empirical stay-probabilities instead).
    """
    try:
        from sklearn.mixture import GaussianMixture
    except ImportError:
        return {"error": "sklearn not installed"}
    d = _frame(df)
    ret = _returns(d)
    if window:
        ret = ret.iloc[-window:]
    if not _ok(ret):
        return {"error": f"need >={MIN_BARS} clean returns"}
    X = np.column_stack([ret.values, np.abs(ret.values)])
    try:
        gm = GaussianMixture(n_components=n_states, covariance_type="diag",
                             n_init=3, random_state=42,
                             max_iter=200).fit(X)
        states = gm.predict(X)
        cur = int(states[-1])
        means = gm.means_[:, 0]
        vols = np.sqrt(np.asarray(gm.covariances_)[:, 0])
        order = np.argsort(means)
        names = {int(order[0]): "low/negative drift",
                 int(order[-1]): "high drift"}
        for i in range(len(order)):
            names.setdefault(int(order[i]), f"state {i}")
        # empirical persistence: P(stay) per state
        stay = {}
        for i in range(n_states):
            seq = states == i
            if seq.sum() > 1:
                trans = np.mean(states[1:][seq[:-1]] == i) \
                    if seq[:-1].any() else None
                stay[int(i)] = round(float(trans), 3) \
                    if trans is not None else None
        return {
            "model": "gaussian_mixture_regime",
            "n_states": n_states, "n_obs": int(len(ret)),
            "current_state": cur,
            "current_regime": names.get(cur, f"state {cur}"),
            "state_means_ret": {int(i): round(float(means[i]), 6)
                                for i in range(n_states)},
            "state_vols_ret": {int(i): round(float(vols[i]), 6)
                               for i in range(n_states)},
            "empirical_stay_prob": stay,
            "weights": [round(float(w), 4) for w in gm.weights_],
            "horizon": horizon,
            "note": ("GMM regime clustering — no temporal transition "
                     "model (unlike HMM); stay-probs are empirical "
                     "frequencies, not structural persistence"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


RUNNERS = {"arima": run_arima, "sarima": lambda df, **kw: run_arima(
    df, seasonal=(1, 0, 1, 5), **kw), "garch": run_garch,
    "egarch": lambda df, **kw: run_garch(df, model="EGARCH", **kw),
    "kalman": run_kalman, "hmm": run_hmm, "gmm": run_gmm}


def run_series(df: pd.DataFrame, model: str, **kw) -> dict[str, Any]:
    """Dispatch by name; unknown names return an error dict."""
    fn = RUNNERS.get(model)
    if fn is None:
        return {"error": f"unknown statistical model {model!r}; "
                         f"choices: {sorted(RUNNERS)}"}
    return fn(df, **kw)


__all__ = ["run_arima", "run_garch", "run_kalman", "run_hmm",
           "run_gmm", "run_series", "RUNNERS"]
