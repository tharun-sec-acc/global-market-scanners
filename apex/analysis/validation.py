"""Scientific validation toolkit — spec Part 7.

Implements the pieces that decide whether a backtest result means anything:

- ``deflated_sharpe``: Bailey & López de Prado deflated Sharpe ratio —
  adjusts the observed Sharpe for the number of trials (selection bias)
  and non-normality (skew/kurtosis).
- ``bootstrap_ci``: stationary-block bootstrap CI on mean return / Sharpe —
  accounts for serial dependence better than iid bootstrap.
- ``multiple_testing``: Bonferroni + Benjamini-Hochberg on a family of
  p-values (e.g. "we tried 23 strategies — which survive?").
- ``walk_forward`` / ``expanding_window`` / ``rolling_window``: split
  index generators for time-series validation — the splitter used by
  callers that re-fit per window.
- ``purged_cv``: combinatorial purged k-fold indices with embargo —
  drops train samples whose label window overlaps the test window.

All functions are pure index/array math — no model fitting, no I/O.
"""
from __future__ import annotations

import math
from typing import Any, Iterator

import numpy as np


def _clean(r) -> np.ndarray:
    a = np.asarray(r, dtype=float)
    return a[np.isfinite(a)]


# ---------------------------------------------------------------------------
# Deflated Sharpe Ratio (Bailey & LdP 2014)
# ---------------------------------------------------------------------------

def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _norm_ppf(p: float) -> float:
    # Acklam's approximation — accurate to ~1e-9, no scipy needed
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q
                + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q
                 + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r
            + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r
                           + b[4]) * r + 1)


def _sharpe_ann(r: np.ndarray, ppy: float) -> float | None:
    sd = r.std(ddof=1) if r.size > 1 else 0.0
    return float(r.mean() / sd * math.sqrt(ppy)) if sd > 0 else None


def deflated_sharpe(
    returns: list[float] | np.ndarray,
    *,
    n_trials: int,
    periods_per_year: float = 252.0,
    benchmark_sharpe: float = 0.0,
) -> dict[str, Any]:
    """Deflated Sharpe Ratio — probability the observed Sharpe exceeds the
    expected-max Sharpe under the null given ``n_trials`` attempts.

    ``benchmark_sharpe`` is the Sharpe of the return stream under the null
    (usually 0 for a strategy, or the benchmark's for relative evaluation).
    Reports both the DSR probability and the expected-max Sharpe threshold.
    """
    r = _clean(returns)
    n = r.size
    if n < 30:
        return {"error": f"need >=30 obs, have {n}"}
    sd = r.std(ddof=1)
    if sd <= 0:
        return {"error": "zero variance"}
    sr_pp = float(r.mean() / sd)              # per-period Sharpe
    sr_ann = sr_pp * math.sqrt(periods_per_year)
    skew = float(((r - r.mean()) ** 3).mean() / sd ** 3)
    kurt = float(((r - r.mean()) ** 4).mean() / sd ** 4)  # non-excess
    # Expected-max per-period Sharpe under the null across n_trials
    # (Bailey & López de Prado 2014, eq. for E[max SR]).
    euler = 0.5772156649
    if n_trials <= 1:
        sr0_pp = benchmark_sharpe / math.sqrt(periods_per_year)
    else:
        z1 = _norm_ppf(1 - 1.0 / n_trials)
        z2 = _norm_ppf(1 - 1.0 / (n_trials * math.e))
        sr0_pp = (benchmark_sharpe / math.sqrt(periods_per_year)
                  + math.sqrt(1.0 / n) * ((1 - euler) * z1 + euler * z2))
    # DSR = Φ( (SR − SR0)·√(T−1) / √(1 − γ3·SR + (γ4−1)/4·SR²) )
    denom = math.sqrt(max(1e-12,
                          1 - skew * sr_pp + (kurt - 1) / 4 * sr_pp ** 2))
    z = (sr_pp - sr0_pp) * math.sqrt(n - 1) / denom
    p = _norm_cdf(z)
    return {
        "sharpe_observed": round(sr_ann, 4),
        "sharpe_per_period": round(sr_pp, 5),
        "n_trials": int(n_trials),
        "expected_max_sharpe_null_ann":
            round(sr0_pp * math.sqrt(periods_per_year), 4),
        "deflated_sharpe_prob": round(float(p), 4),
        "skew": round(skew, 3), "kurtosis": round(kurt, 3),
        "n_obs": n,
        "interpretation": (
            "DSR>0.95: survives multiple-testing at 5%" if p > 0.95
            else "DSR<=0.95: could be a lucky pick among "
                 f"{n_trials} trials"),
        "caveat": "approximation assumes ~iid returns; autocorrelation "
                  "and regime shifts degrade it",
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals (stationary block bootstrap)
# ---------------------------------------------------------------------------

def bootstrap_ci(
    returns: list[float] | np.ndarray,
    *,
    stat: str = "mean",
    n_boot: int = 1000,
    block_len: int | None = None,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Block-bootstrap CI for mean return or Sharpe.

    ``block_len`` defaults to ~n^(1/3) (standard rule). Blocks preserve
    short-range serial dependence that iid bootstrap destroys.
    """
    r = _clean(returns)
    n = r.size
    if n < 30:
        return {"error": f"need >=30 obs, have {n}"}
    if block_len is None:
        block_len = max(5, int(round(n ** (1 / 3))))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    n_blocks = int(math.ceil(n / block_len))
    for b in range(n_boot):
        starts = rng.integers(0, n - block_len + 1, size=n_blocks)
        sample = np.concatenate([r[s:s + block_len] for s in starts])[:n]
        if stat == "mean":
            stats[b] = sample.mean()
        elif stat == "sharpe":
            sd = sample.std(ddof=1)
            stats[b] = sample.mean() / sd * math.sqrt(252) if sd > 0 else np.nan
        else:
            return {"error": f"unknown stat {stat!r}"}
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return {"error": "bootstrap produced no finite stats"}
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(stats, [alpha, 1 - alpha])
    point = (float(r.mean()) if stat == "mean"
             else _sharpe_ann(r, 252.0))
    return {
        "stat": stat, "point_estimate": point,
        "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6),
        "ci_level": ci, "n_boot": int(stats.size),
        "block_len": int(block_len), "seed": seed,
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


# ---------------------------------------------------------------------------
# Multiple-testing correction
# ---------------------------------------------------------------------------

def multiple_testing(
    pvalues: dict[str, float], *, alpha: float = 0.05,
) -> dict[str, Any]:
    """Bonferroni + Benjamini-Hochberg over a family of p-values.

    ``pvalues``: {name: p}. Returns per-name verdicts plus the count that
    survives each method — the honest answer to "we tried N things".
    """
    items = [(k, float(v)) for k, v in pvalues.items()
             if v is not None and 0 <= v <= 1]
    n = len(items)
    if n == 0:
        return {"error": "no valid p-values"}
    out: dict[str, Any] = {"n_tests": n, "alpha": alpha, "results": {}}
    # Bonferroni
    bonf = alpha / n
    # BH: sort p, find largest k with p_(k) <= k/n * alpha
    order = sorted(items, key=lambda t: t[1])
    bh_cut = -1
    for k, (_, p) in enumerate(order, start=1):
        if p <= k / n * alpha:
            bh_cut = k
    bh_threshold = order[bh_cut - 1][1] if bh_cut > 0 else None
    for name, p in items:
        out["results"][name] = {
            "p": p,
            "bonferroni_pass": p <= bonf,
            "bh_pass": (bh_threshold is not None and p <= bh_threshold),
        }
    out["bonferroni_threshold"] = round(bonf, 6)
    out["bh_significant_count"] = sum(
        1 for v in out["results"].values() if v["bh_pass"])
    out["bonferroni_significant_count"] = sum(
        1 for v in out["results"].values() if v["bonferroni_pass"])
    return out


# ---------------------------------------------------------------------------
# CV splitters (index generators — callers re-fit per fold)
# ---------------------------------------------------------------------------

def walk_forward(
    n: int, *, train_size: int, test_size: int, step: int | None = None,
) -> Iterator[dict[str, np.ndarray]]:
    """Anchored-origin walk-forward: each fold trains on [0, t) and tests
    on the next ``test_size`` bars. ``step`` defaults to test_size."""
    step = step or test_size
    t = train_size
    while t + test_size <= n:
        yield {"train": np.arange(0, t),
               "test": np.arange(t, t + test_size)}
        t += step


def expanding_window(
    n: int, *, initial: int, test_size: int,
    step: int | None = None,
) -> Iterator[dict[str, np.ndarray]]:
    """Expanding train window with fixed test size — same as walk_forward
    with train growing; kept as named alias for readability at call sites."""
    yield from walk_forward(n, train_size=initial, test_size=test_size,
                            step=step)


def rolling_window(
    n: int, *, train_size: int, test_size: int,
    step: int | None = None,
) -> Iterator[dict[str, np.ndarray]]:
    """Fixed-size rolling train window — older data drops out."""
    step = step or test_size
    start = 0
    while start + train_size + test_size <= n:
        yield {"train": np.arange(start, start + train_size),
               "test": np.arange(start + train_size,
                                 start + train_size + test_size)}
        start += step


def purged_cv(
    n: int, *, k: int = 5, embargo: int = 0,
    label_span: int = 0,
) -> Iterator[dict[str, np.ndarray]]:
    """Purged k-fold: for each test fold, drop train samples within
    ``label_span + embargo`` bars of the test boundaries — prevents label
    overlap leakage (LdP Ch.7).

    ``label_span`` = how many bars ahead each label looks (e.g. horizon).
    """
    fold_size = int(math.ceil(n / k))
    for i in range(k):
        test_lo = i * fold_size
        test_hi = min((i + 1) * fold_size, n)
        if test_lo >= n:
            break
        test = np.arange(test_lo, test_hi)
        # purge: exclude train points whose label window [j, j+label_span]
        # intersects [test_lo - embargo, test_hi + embargo]
        keep = []
        for j in range(n):
            if test_lo <= j < test_hi:
                continue
            label_end = j + label_span
            if label_end >= test_lo - embargo and j <= test_hi + embargo:
                continue
            keep.append(j)
        yield {"train": np.array(keep, dtype=int), "test": test}
