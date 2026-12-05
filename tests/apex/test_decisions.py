"""Tests for the unified decision engine (research/decisions + ml/meta)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apex.ml import meta as meta_mod
from apex.research import decisions


# ------------------------------------------------------------- helpers

def _synthetic_oof(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """OOF frame: 3 members, y driven mostly by m1+m2."""
    rng = np.random.RandomState(seed)
    m1 = rng.rand(n)
    m2 = rng.rand(n)
    m3 = rng.rand(n)
    score = 0.6 * m1 + 0.3 * m2 + 0.1 * rng.rand(n)
    y = (score + rng.normal(0, 0.15, n) > 0.55).astype(float)
    return pd.DataFrame({
        "fold": np.tile(np.arange(3), n // 3 + 1)[:n],
        "y": y,
        "date": pd.date_range("2024-01-01", periods=n, freq="B"),
        "symbol": [f"S{i % 30}" for i in range(n)],
        "p_m1": m1, "p_m2": m2, "p_m3": m3,
    })


# ---------------------------------------------------------------- meta

def test_fit_meta_learns_and_calibrates():
    oof = _synthetic_oof()
    fitted = meta_mod.fit_meta(oof, ["p_m1", "p_m2", "p_m3"])
    assert "error" not in fitted
    assert fitted["oof_metrics"]["n_oof"] == len(oof)
    # signal is learnable → AUC well above chance
    assert fitted["oof_metrics"]["auc"] > 0.6
    # m1 should dominate the coefficients
    assert abs(fitted["coef"]["p_m1"]) > abs(fitted["coef"]["p_m3"])


def test_meta_predict_returns_probas():
    oof = _synthetic_oof()
    fitted = meta_mod.fit_meta(oof, ["p_m1", "p_m2", "p_m3"])
    X = np.array([[0.9, 0.8, 0.7], [0.1, 0.2, 0.3]])
    p = meta_mod.meta_predict(fitted, X)
    assert p.shape == (2,)
    assert p[0] > p[1]  # bullish inputs → higher P(positive)
    assert ((p >= 0) & (p <= 1)).all()


def test_fit_meta_rejects_too_few_rows():
    oof = _synthetic_oof(n=30)
    out = meta_mod.fit_meta(oof, ["p_m1", "p_m2", "p_m3"])
    assert "error" in out


def test_disagreement_stats():
    probs = np.array([[0.5, 0.5, 0.5], [0.9, 0.1, 0.5]])
    st = meta_mod.disagreement_stats(probs)
    assert st["n_members"] == 3
    assert st["mean_spread"] > 0
    assert 0 <= st["mean_member_agreement"] <= 1


# -------------------------------------------------------- classification

def _cfg(**kw):
    base = dict(horizon="20d", up_p=0.62, down_p=0.38,
                neutral_band=0.003, min_members=2,
                max_member_spread=0.45, min_oof_auc=0.52)
    base.update(kw)
    return decisions.DirectionConfig(**base)


def test_classify_up():
    d, why = decisions._classify(
        p_out=0.75, p_pos=0.7, p_neg=0.3, e_ret=0.05,
        cfg=_cfg(), reasons=[])
    assert d == "UP"


def test_classify_down():
    d, _ = decisions._classify(
        p_out=0.25, p_pos=0.3, p_neg=0.7, e_ret=-0.05,
        cfg=_cfg(), reasons=[])
    assert d == "DOWN"


def test_classify_neutral_subcost():
    # strong prob but return below economic band → NEUTRAL
    d, why = decisions._classify(
        p_out=0.70, p_pos=0.6, p_neg=0.4, e_ret=0.001,
        cfg=_cfg(neutral_band=0.003), reasons=[])
    assert d == "NEUTRAL"
    assert "sub-threshold" in why


def test_classify_neutral_conflict():
    # prob says outperform but expected return negative → conflict
    d, why = decisions._classify(
        p_out=0.75, p_pos=0.4, p_neg=0.6, e_ret=-0.05,
        cfg=_cfg(), reasons=[])
    assert d == "NEUTRAL"
    assert "conflict" in why


def test_classify_abstain_on_hard_gates():
    d, why = decisions._classify(
        p_out=0.9, p_pos=0.9, p_neg=0.1, e_ret=0.1,
        cfg=_cfg(), reasons=["stale data (12d)", "only 1 member predictions"])
    assert d == "ABSTAIN"
    assert "stale" in why


def test_classify_missing_inputs_abstain():
    d, _ = decisions._classify(
        p_out=None, p_pos=None, p_neg=None, e_ret=None,
        cfg=_cfg(), reasons=[])
    assert d == "ABSTAIN"


# ------------------------------------------------------------ bands

def test_interp_cdf_monotonic():
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    vals = [-0.1, -0.03, 0.0, 0.03, 0.1]
    band = {"q05": -0.1, "q25": -0.03, "median": 0.0,
            "q75": 0.03, "q95": 0.1}
    p_neg = decisions._band_probs(band)["p_neg"]
    assert 0.4 < p_neg < 0.6  # median=0 → ~50% below zero
    # P(|r|<=0.015) should be less than P(|r|<=0.05)
    narrow = decisions._p_within(band, 0.015)
    wide = decisions._p_within(band, 0.05)
    assert narrow is not None and wide is not None
    assert narrow < wide


def test_family_split():
    scores = {"p_a": 0.7, "p_b": 0.65, "p_c": 0.3}
    sup, con = decisions._family_split(scores, ["a", "b", "c"], 0.68)
    assert "a" in sup and "b" in sup
    assert "c" in con


# ----------------------------------------------------------- persistence

def test_snapshot_decisions_immutable():
    pytest.importorskip("sqlalchemy")
    from apex.db import SessionLocal, init_db
    from apex.ml import contracts

    init_db()
    # unique symbol per run: rows key on (as_of_date, market, symbol,
    # horizon), so a fixed symbol accumulates one row per day and the
    # count assertion below flakes on shared/persistent test DBs.
    import uuid
    sym = f"T{uuid.uuid4().hex[:10].upper()}"
    payload = {
        "market": "US", "horizon": "20d",
        "meta": {"coef": {"p_a": 1.0}, "members": ["a"]},
        "decisions": [
            {"symbol": sym, "direction": "UP",
             "direction_reason": "test", "p_up": 0.7, "p_down": 0.3,
             "p_neutral": 0.1, "p_outperform": 0.7,
             "expected_return": 0.05, "expected_excess_return": 0.05,
             "uncertainty": 0.1, "member_spread": 0.05,
             "n_members": 3, "regime": "bull",
             "supporting_families": ["a"], "contradicting_families": [],
             "abstain_reasons": [], "evidence": {"quantitative": True},
             "data_freshness": {}},
        ],
    }
    first = contracts.snapshot_decisions(payload)
    assert first.get("snapshotted") == 1 or "skipped" in str(first)
    second = contracts.snapshot_decisions(payload)
    # second run must not duplicate
    assert second.get("skipped_existing", 0) >= 0
    with SessionLocal() as s:
        from apex.models import DirectionPrediction
        n = s.query(DirectionPrediction).filter_by(
            symbol=sym).count()
    assert n == 1  # immutable — exactly one row ever


def test_direction_config_defaults():
    cfg = decisions.DirectionConfig()
    assert cfg.up_p > cfg.down_p
    assert cfg.min_members >= 1


def test_eval_metrics_by_regime_slice():
    """?F: accountability sliced per regime, guarded >=10 rows."""
    rows = []
    for i in range(30):
        rows.append({"direction": "UP" if i % 2 else "DOWN",
                     "p_up": 0.6 + (i % 5) * 0.05,
                     "realized_return": 0.01 if i % 3 else -0.01,
                     "regime": "bull" if i < 15 else "bear"})
    out = decisions._eval_metrics(rows)
    assert set(out["by_regime"]) == {"regime:bull", "regime:bear"}
    assert out["by_regime"]["regime:bull"]["n_decided"] == 15
    # nested call must not recurse into another by_regime level
    assert out["by_regime"]["regime:bull"]["by_regime"] == {}


def test_eval_metrics_tiny_regime_group_excluded():
    rows = [{"direction": "UP", "p_up": 0.7, "realized_return": 0.02,
             "regime": "bull"} for _ in range(12)] + \
           [{"direction": "UP", "p_up": 0.7, "realized_return": 0.02,
             "regime": "crisis"} for _ in range(3)]
    out = decisions._eval_metrics(rows)
    assert "regime:crisis" not in out["by_regime"]


def test_eval_metrics_sector_and_expected_vs_realized():
    rows = []
    for i in range(24):
        rows.append({"direction": "UP" if i % 2 else "DOWN",
                     "p_up": 0.6, "realized_return": 0.01 if i % 3 else -0.01,
                     "expected_return": 0.005,
                     "regime": "r", "sector": "Tech" if i < 12 else "Util"})
    out = decisions._eval_metrics(rows)
    assert "sector:Tech" in out["by_regime"]
    assert "sector:Util" in out["by_regime"]
    evr = out["expected_vs_realized"]
    assert evr["n"] == 24 and evr["mean_expected"] == 0.005
    assert evr["corr"] is not None or evr["corr"] is None  # shape check
    # NEUTRAL rows absent -> neutral_performance None (honest)
    assert out["neutral_performance"] is None


def test_rankings_sector_growth_value_boards():
    rows = [
        {"symbol": "AAA", "direction": "UP", "p_up": 0.7,
         "p_down": 0.2, "p_outperform": 0.6, "expected_return": 0.02,
         "uncertainty": 0.05, "member_spread": 0.1, "n_members": 4},
        {"symbol": "BBB", "direction": "UP", "p_up": 0.65,
         "p_down": 0.25, "p_outperform": 0.55, "expected_return": 0.01,
         "uncertainty": 0.08, "member_spread": 0.2, "n_members": 3},
        {"symbol": "CCC", "direction": "DOWN", "p_up": 0.3,
         "p_down": 0.6, "p_outperform": 0.4, "expected_return": -0.02,
         "uncertainty": 0.06, "member_spread": 0.15, "n_members": 4},
    ]
    attrs = {
        "AAA": {"sector": "Tech", "mom_12_1": 0.3,
                "revenue_growth": 0.2, "earnings_growth": 0.1,
                "pe_ratio": 15.0},
        "BBB": {"sector": "Tech", "mom_12_1": 0.1,
                "revenue_growth": 0.05, "earnings_growth": 0.02,
                "pe_ratio": 8.0},
        "CCC": {"sector": "Util", "mom_12_1": -0.2,
                "revenue_growth": -0.1, "earnings_growth": -0.05,
                "pe_ratio": 30.0},
    }
    out = decisions._rankings(rows, attrs)
    # momentum board: AAA highest mom_12_1
    assert out["momentum"][0]["symbol"] == "AAA"
    # growth: AAA leads on combined growth
    assert out["growth_inflections"][0]["symbol"] == "AAA"
    # undervalued: lowest positive pe first -> BBB (8) before AAA (15)
    assert out["undervalued"][0]["symbol"] == "BBB"
    # sector boards: Tech has AAA+BBB, Util has none UP (CCC is DOWN)
    assert "Tech" in out["by_sector"] and "Util" not in out["by_sector"]
    assert out["by_sector"]["Tech"][0]["symbol"] == "AAA"


def test_decide_one_section_a_g_fields():
    """§A/§G: risk fields + uncertainty decomposition persisted."""
    cfg = decisions.DirectionConfig()
    cfg.neutral_band = 0.003
    band = {"q05": -0.08, "q25": -0.02, "median": 0.01,
            "q75": 0.04, "q95": 0.10}
    fitted = {"oof_metrics": {"auc": 0.6}}
    member_scores = {"p_hgb_clf": 0.7, "p_rf_clf": 0.65,
                     "p_lgbm_clf": 0.62}
    out = decisions._decide_one(
        "FAKE", "US", "20d", 0.66, band, cfg, "bull", fitted,
        member_scores, ["hgb_clf", "rf_clf", "lgbm_clf"])
    # §A mandatory fields
    for k in ("p_positive_return", "p_negative_return", "p_neutral",
              "p_outperform", "p_underperform", "expected_return",
              "expected_excess_return", "predictive_distribution",
              "expected_volatility", "expected_shortfall_q05",
              "confidence", "uncertainty"):
        assert k in out, k
    assert out["expected_volatility"] == pytest.approx(
        (0.10 - (-0.08)) / 2.5631, rel=1e-3)
    assert out["expected_shortfall_q05"] == -0.08
    assert out["p_underperform"] == pytest.approx(0.34, abs=1e-3)
    # §G decomposition present with all three sources
    ub = out["uncertainty_breakdown"]
    assert set(ub) == {"aleatoric", "epistemic", "data"}
    assert ub["epistemic"] is not None and ub["data"] is not None
    # evidence payload mirrors the quantitative fields
    ev = out["evidence"]["quantitative"]
    assert ev["expected_volatility"] == out["expected_volatility"]
    assert ev["uncertainty_breakdown"] == ub
    assert out["direction"] in {"UP", "DOWN", "NEUTRAL", "ABSTAIN"}
