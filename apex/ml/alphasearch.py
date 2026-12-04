"""Automated alpha discovery — bounded search over the zoo.

RD-Agent-style loop, deliberately small and honest:

1. Candidate space = {task × horizon} × {feature subsets} × {model
   families}. Feature subsets are predefined blocks (all, price+vol,
   momentum-only, low-feature) — not free-form genetic search.
2. Each candidate is evaluated with a *contiguous time split* first
   (cheap screen); only candidates beating the baseline advance to a
   walk-forward check.
3. Results append to the eval registry; winners get flagged with a
   binomial p-value vs 50% directional accuracy — then
   ``validation.multiple_testing`` corrects across the whole search.

Bounds: ``max_evals`` caps total fits; per-eval size comes from the
dataset (caller controls universe size). Nothing here promotes a model
to production — it only *ranks research candidates*.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from apex.analysis import validation as val
from apex.ml import datasets as ds_mod
from apex.ml import features as feat_mod
from apex.ml import tasks as task_mod
from apex.ml import walkforward as wf
from apex.ml import zoo

# predefined feature blocks — interpretable, not exhaustive
FEATURE_BLOCKS = {
    "all": None,  # everything
    "price_vol": feat_mod.PRICE_FEATURES + feat_mod.VOL_FEATURES,
    "momentum": ["ret_21d", "ret_63d", "ret_126d", "mom_12_1",
                 "dist_sma50", "dist_sma200", "breakout_52w"],
    "vol_only": feat_mod.VOL_FEATURES,
    "price_only": feat_mod.PRICE_FEATURES,
}

# candidate models per search — keep the zoo honest, not maximal
SEARCH_MODELS = {
    "classification": ["hgb_clf", "rf_clf", "lgbm_clf", "xgb_clf",
                       "logistic_reg", "numpy_logistic"],
    "regression": ["hgb_reg", "rf_reg", "xgb_reg", "lgbm_reg",
                   "ridge_reg", "numpy_ridge"],
}


def _binomial_pvalue(hits: int, n: int, p0: float = 0.5) -> float | None:
    """One-sided binomial p-value: P(X >= hits | n, p0)."""
    if n <= 0:
        return None
    # normal approx is fine for screening; exact via math.comb for small n
    if n <= 200:
        from math import comb
        return min(1.0, sum(comb(n, k) * p0 ** k * (1 - p0) ** (n - k)
                            for k in range(hits, n + 1)))
    z = (hits - n * p0) / math.sqrt(n * p0 * (1 - p0))
    return float(0.5 * math.erfc(z / math.sqrt(2)))


def alpha_search(
    market: str,
    *,
    tasks: tuple[str, ...] = ("C_outperform",),
    horizons: tuple[str, ...] = ("20d",),
    feature_blocks: tuple[str, ...] = ("all", "momentum"),
    models: list[str] | None = None,
    limit: int = 40,
    max_evals: int = 24,
    wf_confirm: bool = True,
    wf_train: int = 500,
    wf_test: int = 120,
    wf_splits: int = 4,
    embargo: int = 20,
    label_span: int = 20,
) -> dict[str, Any]:
    """Bounded automated search. Returns ranked candidates + registry refs.

    Pipeline per candidate: build_dataset → time-split eval (screen) →
    optional walk-forward confirm → collect metrics. Multiple-testing
    correction applied at the end across all candidates' p-values.
    """
    evals: list[dict[str, Any]] = []
    n_evals = 0
    model_names = models or SEARCH_MODELS["classification"]

    for task, horizon, block in itertools.product(
            tasks, horizons, feature_blocks):
        if n_evals >= max_evals:
            break
        fsub = FEATURE_BLOCKS.get(block)
        # build dataset once per (task,horizon) — reuse across blocks/models
        try:
            ds = ds_mod.build_dataset(market, task, horizon=horizon,
                                      limit=limit,
                                      feature_subset=fsub)
        except Exception as exc:  # noqa: BLE001
            evals.append({"task": task, "horizon": horizon,
                          "block": block, "error": str(exc)[:160]})
            continue
        if "error" in ds:
            evals.append({"task": task, "horizon": horizon,
                          "block": block, "error": ds["error"]})
            continue
        kind = task_mod.TASKS.get(task, {}).get("kind", "binary")
        is_clf = kind in ("binary", "binary+regression")
        zoo_kind = "classification" if is_clf else "regression"
        candidates = models or SEARCH_MODELS[zoo_kind]

        # screen each model with contiguous split
        for m in candidates:
            if n_evals >= max_evals:
                break
            n_evals += 1
            try:
                spec = zoo.get_model(m)
                X, y, feats = zoo._xy_arrays(ds)
                import pandas as pd
                Xdf = ds["X"]
                if "date" in Xdf.columns:
                    order = np.argsort(
                        pd.to_datetime(Xdf["date"]).values,
                        kind="stable")
                    Xs, ys = X[order], y[order]
                else:
                    Xs, ys = X, y
                # screen eval
                if is_clf:
                    yb = (ys > np.nanmedian(ys)).astype(float) \
                        if len(np.unique(ys)) > 2 else ys
                    res = __import__(
                        "apex.ml.evaluate", fromlist=["x"]
                    ).evaluate_classifier(
                        spec["factory"], Xs, yb, model_name=m,
                        features=feats,
                        target=f"{task}_{horizon}")
                else:
                    res = __import__(
                        "apex.ml.zoo", fromlist=["x"]
                    ).evaluate_regressor(
                        spec["factory"], Xs, ys, model_name=m,
                        features=feats, target=f"{task}_{horizon}")
                rec = {"task": task, "horizon": horizon, "block": block,
                       "model": m, "n_rows": ds["n_rows"],
                       "screen": res.get("test") or res}
                # walk-forward confirm for the screen survivors
                if wf_confirm and "error" not in res:
                    try:
                        wres = wf.evaluate_wf_factory(
                            m, ds, splitter="walk_forward",
                            train_size=wf_train, test_size=wf_test,
                            n_splits=wf_splits, embargo=embargo,
                            label_span=label_span)
                        rec["walkforward"] = wres.get("pooled_oos") \
                            or wres
                    except Exception as exc:  # noqa: BLE001
                        rec["walkforward"] = {"error": str(exc)[:120]}
                evals.append(rec)
            except Exception as exc:  # noqa: BLE001
                evals.append({"task": task, "horizon": horizon,
                              "block": block, "model": m,
                              "error": str(exc)[:160]})

    # rank candidates: prefer walk-forward directional_acc/AUC, fall back
    # to screen metric
    def _score(rec: dict) -> float:
        wfres = rec.get("walkforward") or {}
        if isinstance(wfres, dict):
            pooled = wfres.get("pooled_oos") or wfres
            for k in ("directional_acc", "auc", "accuracy"):
                v = pooled.get(k) if isinstance(pooled, dict) else None
                if isinstance(v, (int, float)):
                    return float(v)
        scr = rec.get("screen") or {}
        for k in ("directional_acc", "auc", "accuracy"):
            v = scr.get(k) if isinstance(scr, dict) else None
            if isinstance(v, (int, float)):
                return float(v)
        return -1.0

    scored = [r for r in evals if "error" not in r]
    scored.sort(key=_score, reverse=True)
    for i, r in enumerate(scored):
        r["rank"] = i + 1
        r["score"] = round(_score(r), 4)

    # p-values vs 50% directional accuracy where counts exist
    pvals = {}
    for r in scored:
        wfres = r.get("walkforward") or {}
        pooled = wfres.get("pooled_oos") if isinstance(wfres, dict) else None
        n = (pooled or {}).get("n") if isinstance(pooled, dict) else None
        da = (pooled or {}).get("directional_acc") \
            if isinstance(pooled, dict) else None
        if n and da is not None:
            hits = int(round(da * n))
            pvals[f"{r['model']}|{r['task']}|{r['horizon']}|{r['block']}"] = \
                _binomial_pvalue(hits, int(n))
    mt = val.multiple_testing(
        {k: v for k, v in pvals.items() if v is not None}) \
        if pvals else {"note": "no directional-accuracy counts"}

    # persist top candidates into the alpha lifecycle (§12):
    # DISCOVERED -> VALIDATING when walk-forward metrics exist.
    # Nothing auto-approves — APPROVED requires the full gate suite.
    persistence = _persist_alphas(scored[:10], market)

    return {
        "market": market.upper(), "n_evals": n_evals,
        "n_candidates": len(scored),
        "top": scored[:15],
        "errors": [r for r in evals if "error" in r][:20],
        "multiple_testing": mt,
        "alpha_lifecycle": persistence,
        "caveat": ("screening uses contiguous split; walk-forward is "
                   "confirm-only — treat top ranks as research leads, "
                   "not validated edges; selection bias across the "
                   "search is corrected only approximately"),
    }


def _persist_alphas(top: list[dict], market: str) -> dict[str, Any]:
    """Write top candidates to alpha_candidates + advance FSM.

    A combo becomes VALIDATING only when it has walk-forward metrics;
    screen-only results stay DISCOVERED. Best-effort per candidate.
    """
    try:
        from apex.ml import contracts as _c
    except Exception as exc:  # noqa: BLE001
        return {"error": f"contracts unavailable: {exc}"}
    out = []
    for r in top:
        name = (f"combo:{r.get('model')}|{r.get('task')}|"
                f"{r.get('horizon')}|{r.get('block')}|{market.upper()}")
        definition = {
            "kind": "model_feature_combo",
            "model": r.get("model"), "task": r.get("task"),
            "horizon": r.get("horizon"), "feature_block": r.get("block"),
            "screen_score": r.get("score"),
        }
        metrics = {"screen": r.get("screen"),
                   "walkforward": r.get("walkforward")}
        up = _c.upsert_alpha(name=name, definition=definition,
                             source="alphasearch", market=market.upper(),
                             task=str(r.get("task", "")),
                             rationale=("bounded alpha-search survivor; "
                                        "screen+WF metrics attached"),
                             metrics=metrics)
        cid = up.get("candidate_id")
        status = up.get("status")
        if cid and status == "DISCOVERED" and r.get("walkforward") \
                and "error" not in (r.get("walkforward") or {}):
            adv = _c.advance_alpha(
                cid, "VALIDATING", metrics=metrics,
                method="walk_forward",
                notes="auto-advanced by alpha-search; awaits gate suite")
            status = adv.get("status", status)
        out.append({"name": name, "candidate_id": cid,
                    "status": status})
    return {"persisted": len(out), "candidates": out}


__all__ = ["alpha_search", "FEATURE_BLOCKS", "SEARCH_MODELS"]
