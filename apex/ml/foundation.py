"""Time-series foundation model adapters — Chronos, TimesFM.

Honest evaluation contract (directive §8.6):
- These are *univariate* forecasters. A good price forecast does NOT
  imply a good stock picker — we evaluate forecast accuracy vs naive
  and statistical baselines, then (separately) whether forecast
  features improve cross-sectional ranking.
- Every run records model id, checkpoint, licence note, inference
  latency, and metrics vs naive/drift baselines on the SAME holdout.
- CPU-only; model download happens once via HF hub (Apache-2.0 for
  Chronos-T5; TimesFM licence must be rechecked at weight-download
  time — noted in output).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from apex.logging import get_logger

log = get_logger("apex.ml.foundation")

MODELS = {
    "amazon/chronos-t5-small": {
        "hf_id": "amazon/chronos-t5-small",
        "license": "Apache-2.0",
        "params_m": 46,
        "context": 512,
        "backend": "chronos",
    },
    "amazon/chronos-t5-base": {
        "hf_id": "amazon/chronos-t5-base",
        "license": "Apache-2.0",
        "params_m": 200,
        "context": 512,
        "backend": "chronos",
    },
    "timesfm-2.5-200m": {
        "hf_id": "google/timesfm-2.5-200m-pytorch",
        "license": "Apache-2.0 (verify at weight download)",
        "params_m": 200,
        "context": 16_384,
        "backend": "timesfm",
    },
}


def _chronos_pipeline(model_id: str = "amazon/chronos-t5-small"):
    from chronos import ChronosPipeline
    return ChronosPipeline.from_pretrained(model_id, device_map="cpu")


def _timesfm_forecast(series: np.ndarray, prediction_length: int
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Return (median_path, (q10, q90)) from TimesFM 2.5 torch."""
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch()
    point, quant = model.forecast(
        horizon=prediction_length, inputs=[series.astype(np.float32)])
    # timesfm returns (point[h], quantiles[h,10]) for q in .1..9
    point = np.asarray(point).ravel()
    quant = np.asarray(quant)
    if quant.ndim == 2 and quant.shape[0] == prediction_length:
        q10, q90 = quant[:, 0], quant[:, -1]
    else:
        q10 = q90 = point
    return point, np.column_stack([q10, q90])


def chronos_forecast(
    series: pd.Series | np.ndarray,
    *,
    prediction_length: int = 20,
    model_id: str = "amazon/chronos-t5-small",
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> dict[str, Any]:
    """Zero-shot quantile forecast of a univariate series.

    ``series`` = prices or returns (caller decides; document which).
    Returns median path + quantile bands + inference latency.
    """
    try:
        import torch  # noqa: F401
        from chronos import ChronosPipeline  # noqa: F401
    except ImportError as exc:
        return {"error": f"chronos deps missing: {exc}"}
    s = np.asarray(series, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    if len(s) < 32:
        return {"error": f"need >=32 obs, have {len(s)}"}
    t0 = time.time()
    try:
        pipe = _chronos_pipeline(model_id)
        ctx = torch.tensor(s[-512:], dtype=torch.float32)
        fc = pipe.predict(ctx, prediction_length=prediction_length,
                          quantile_levels=list(quantiles))
        # fc: (1, prediction_length, n_quantiles)
        arr = fc[0].numpy() if hasattr(fc, "numpy") else np.asarray(fc[0])
        qidx = {q: i for i, q in enumerate(quantiles)}
        med = arr[:, qidx.get(0.5, len(quantiles) // 2)]
        lo = arr[:, qidx.get(0.1, 0)]
        hi = arr[:, qidx.get(0.9, -1)]
        return {
            "model": model_id,
            "license": MODELS.get(model_id.split("/")[-1], {}).get(
                "license", "see HF model card"),
            "n_context": int(min(len(s), 512)),
            "prediction_length": prediction_length,
            "median": [round(float(x), 6) for x in med],
            "q10": [round(float(x), 6) for x in lo],
            "q90": [round(float(x), 6) for x in hi],
            "latency_s": round(time.time() - t0, 2),
            "note": ("zero-shot univariate forecast; scale is whatever "
                     "the input series was (returns vs prices changes "
                     "everything — pass log returns for stationarity)"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def foundation_forecast(
    series: pd.Series | np.ndarray,
    *,
    prediction_length: int = 20,
    model_id: str = "amazon/chronos-t5-small",
) -> dict[str, Any]:
    """Dispatch to the right foundation backend by model_id."""
    spec = MODELS.get(model_id, {})
    backend = spec.get("backend", "chronos")
    s = np.asarray(series, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    if len(s) < 32:
        return {"error": f"need >=32 obs, have {len(s)}"}
    t0 = time.time()
    try:
        if backend == "timesfm":
            point, bands = _timesfm_forecast(s, prediction_length)
            return {
                "model": model_id, "backend": "timesfm",
                "license": spec.get("license"),
                "n_context": int(len(s)),
                "prediction_length": prediction_length,
                "median": [round(float(x), 6) for x in point],
                "q10": [round(float(x), 6) for x in bands[:, 0]],
                "q90": [round(float(x), 6) for x in bands[:, 1]],
                "latency_s": round(time.time() - t0, 2),
            }
        # chronos path
        import torch
        pipe = _chronos_pipeline(model_id)
        ctx = torch.tensor(s[-512:], dtype=torch.float32)
        fc = pipe.predict(ctx, prediction_length=prediction_length,
                          num_samples=20)
        arr = fc.numpy() if hasattr(fc, "numpy") else np.asarray(fc)
        # chronos returns (batch, num_samples, horizon); single series
        # -> squeeze batch, keep (samples, horizon)
        if arr.ndim == 3:
            arr = arr[0]
        arr = np.asarray(arr, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] != 20 and arr.shape[1] == 20:
            arr = arr.T  # defensive: ensure samples x horizon
        # samples axis -> quantiles over samples
        q10 = np.quantile(arr, 0.1, axis=0)
        med = np.quantile(arr, 0.5, axis=0)
        q90 = np.quantile(arr, 0.9, axis=0)
        return {
            "model": model_id, "backend": "chronos",
            "license": spec.get("license", "Apache-2.0"),
            "n_context": int(min(len(s), 512)),
            "prediction_length": prediction_length,
            "num_samples": int(arr.shape[0]),
            "median": [round(float(x), 6) for x in med],
            "q10": [round(float(x), 6) for x in q10],
            "q90": [round(float(x), 6) for x in q90],
            "latency_s": round(time.time() - t0, 2),
            "note": ("zero-shot univariate forecast; pass log returns "
                     "for stationarity — price levels are non-stationary"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def evaluate_foundation(
    series: pd.Series | np.ndarray,
    *,
    prediction_length: int = 20,
    model_id: str = "amazon/chronos-t5-small",
    n_eval_windows: int = 3,
) -> dict[str, Any]:
    """Rolling-origin backtest of a foundation forecast vs baselines.

    For each of the last ``n_eval_windows`` origins, forecast
    ``prediction_length`` ahead and score RMSE/MAE against naive
    (persistence) and drift (mean-return) baselines on the same window.
    This is the honest §8.6 comparison — no claims without numbers.
    """
    s = pd.Series(np.asarray(series, dtype=float)).dropna().reset_index(
        drop=True)
    n = len(s)
    if n < prediction_length * (n_eval_windows + 2) + 60:
        return {"error": "series too short for rolling evaluation"}

    # origins: last n_eval_windows non-overlapping-ish windows
    origins = [n - prediction_length * (i + 1)
               for i in range(n_eval_windows)]
    origins = sorted(o for o in origins if o > 60)

    def _metrics(fore: np.ndarray, act: np.ndarray) -> dict:
        rmse = float(np.sqrt(np.mean((fore - act) ** 2)))
        mae = float(np.mean(np.abs(fore - act)))
        return {"rmse": round(rmse, 6), "mae": round(mae, 6)}

    rows = []
    for origin in origins[-n_eval_windows:]:
        hist = s.iloc[:origin].values
        act = s.iloc[origin:origin + prediction_length].values
        # foundation forecast on history (level space — document caveat)
        fc = foundation_forecast(hist, prediction_length=prediction_length,
                                 model_id=model_id)
        if "error" in fc:
            return fc
        med = np.asarray(fc["median"], dtype=float)
        naive = np.full(prediction_length, hist[-1])
        drift = hist[-1] * (1 + np.mean(np.diff(hist) / hist[:-1])) \
            ** np.arange(1, prediction_length + 1)
        rows.append({
            "origin_idx": int(origin),
            "origin_date": str(getattr(s.index[origin], "date", "")),
            "foundation": _metrics(med, act),
            "naive": _metrics(naive, act),
            "drift": _metrics(drift, act),
        })
    if not rows:
        return {"error": "no valid evaluation windows"}
    agg = {}
    for key in ("foundation", "naive", "drift"):
        agg[key] = {
            "rmse": round(float(np.mean([r[key]["rmse"] for r in rows])), 6),
            "mae": round(float(np.mean([r[key]["mae"] for r in rows])), 6),
        }
    return {
        "model": model_id,
        "series_len": int(n),
        "horizon": prediction_length,
        "n_windows": len(rows),
        "windows": rows,
        "aggregate": agg,
        "verdict": _verdict(agg),
        "caveat": ("level-space forecast on prices is non-stationary — "
                   "interpret as pipeline validation, not tradable "
                   "signal; rerun on log returns for real eval"),
    }


def _verdict(agg: dict) -> str:
    c = agg["foundation"]["rmse"]
    best_name, best = min(
        (("naive", agg["naive"]["rmse"]), ("drift", agg["drift"]["rmse"])),
        key=lambda kv: kv[1])
    if c < best * 0.98:
        return f"foundation beats best baseline ({best_name}) on RMSE"
    if c > best * 1.02:
        return (f"foundation does NOT beat best baseline ({best_name}) "
                f"— expected for daily returns")
    return f"foundation ~ best baseline ({best_name}, within 2%)"


__all__ = ["chronos_forecast", "evaluate_foundation", "MODELS"]
