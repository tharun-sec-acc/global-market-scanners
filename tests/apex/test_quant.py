"""Tests for the quantitative layer: screens, risk, portfolio, event
studies, factor research, ML evaluation harness."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _price_df(n=300, seed=3, drift=0.0004) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.012, n)))
    return pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=n),
        "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": 1e6,
    })


def _metrics(**kw) -> dict:
    base = dict(pe_ratio=12.0, pb_ratio=1.5, debt_equity=0.4,
                current_ratio=2.0, roe=0.18, roa=0.10, profit_margin=0.15,
                operating_margin=0.20, revenue_growth=0.15,
                earnings_growth=0.20, market_cap=5e10, fcf=1e9,
                net_income_ttm=2e9, dividend_yield=0.01)
    base.update(kw)
    return base


# ---------------------------------------------------------------------------
# screens.py
# ---------------------------------------------------------------------------

def test_lynch_fast_grower():
    from apex.analysis import screens
    r = screens.lynch_classify(_metrics(revenue_growth=0.35,
                                        earnings_growth=0.30))
    assert r["category"] == "fast_grower"


def test_lynch_turnaround_on_losses():
    from apex.analysis import screens
    r = screens.lynch_classify(_metrics(net_income_ttm=-1e9,
                                        profit_margin=-0.05))
    assert r["category"] == "turnaround_candidate"


def test_lynch_asset_play():
    from apex.analysis import screens
    r = screens.lynch_classify(_metrics(pe_ratio=None, pb_ratio=0.6,
                                        debt_equity=0.3, revenue_growth=0.02,
                                        earnings_growth=0.01,
                                        net_income_ttm=1e8))
    assert r["category"] == "asset_play_candidate"


def test_garp_pass_and_fail_reasons():
    from apex.analysis import screens
    ok = screens.garp_screen(_metrics(earnings_growth=0.25, pe_ratio=20.0))
    assert ok["passes"] is True
    bad = screens.garp_screen(_metrics(earnings_growth=0.02, pe_ratio=40.0,
                                       debt_equity=2.5))
    assert bad["passes"] is False
    assert len(bad["reasons"]) >= 2


def test_garp_missing_data_not_pass():
    from apex.analysis import screens
    r = screens.garp_screen(_metrics(pe_ratio=None, earnings_growth=None,
                                     revenue_growth=None))
    assert r["passes"] is False  # checks are None, not True


def test_magic_formula_ranking():
    from apex.analysis import screens
    cands = [
        {"symbol": "A", "roc": 0.30, "earnings_yield": 0.10},
        {"symbol": "B", "roc": 0.10, "earnings_yield": 0.15},
        {"symbol": "C", "roc": 0.20, "earnings_yield": 0.12},
        {"symbol": "D"},  # missing -> skipped
    ]
    r = screens.magic_formula_rank(cands, top_frac=0.34)
    assert r["skipped"] == 1
    assert r["universe_size"] == 4
    assert set(r["selected"]) == {"A"}  # best combined rank
    # A has roc_rank=1, ey_rank=3 -> combined 4; C: 2+2=4 tie... check top
    top = r["ranked"][0]
    assert top["symbol"] in {"A", "C"}


def test_magic_formula_min_filters():
    from apex.analysis import screens
    cands = [{"symbol": "X", "roc": 0.01, "earnings_yield": 0.20},
             {"symbol": "Y", "roc": 0.30, "earnings_yield": 0.02}]
    r = screens.magic_formula_rank(cands, min_roc=0.1, min_ey=0.05)
    # both get +10000 penalty -> still ranked but 'selected' arbitrary;
    # verify penalty applied
    assert all(x["combined_rank"] >= 10000 for x in r["ranked"])


def test_quality_score_coverage_and_grade():
    from apex.analysis import screens
    full = screens.quality_score(_metrics())
    assert full["coverage"] == 1.0 or full["coverage"] >= 0.99
    assert full["grade"] in {"A", "B", "C"}
    sparse = screens.quality_score({"roe": 0.2})
    assert sparse["coverage"] < 0.5
    assert sparse["composite"] is not None


# ---------------------------------------------------------------------------
# risk.py
# ---------------------------------------------------------------------------

def test_beta_alpha_recovers_known_beta():
    from apex.analysis import risk
    rng = np.random.default_rng(0)
    b = rng.normal(0.001, 0.01, 300)
    a = 0.0005 + 1.5 * b + rng.normal(0, 0.002, 300)
    r = risk.beta_alpha(a, b)
    assert r["beta"] == pytest.approx(1.5, abs=0.15)
    assert r["n_obs"] == 300


def test_beta_alpha_insufficient_data():
    from apex.analysis import risk
    assert "error" in risk.beta_alpha([0.01] * 5, [0.01] * 5)


def test_var_cvar_historical():
    from apex.analysis import risk
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.02, 500)
    out = risk.var_cvar(r, 0.95, method="historical")
    assert out["historical"]["var_per_period"] > 0
    assert out["historical"]["cvar_per_period"] >= \
        out["historical"]["var_per_period"]
    outp = risk.var_cvar(r, 0.95, method="parametric")
    pv = outp["parametric_normal"]
    assert pv["cvar_per_period"] >= pv["var_per_period"] > 0


def test_var_cvar_too_few():
    from apex.analysis import risk
    assert "error" in risk.var_cvar([0.01] * 10)


def test_performance_metrics_known():
    from apex.analysis import risk
    # constant +2%/period -> sharpe infinite-ish, cagr high
    r = [0.02] * 100
    out = risk.performance(r)
    assert out["total_return"] == pytest.approx(1.02 ** 100 - 1, abs=0.01)
    assert out["sharpe"] is None  # zero vol -> None, not inf
    # volatile series
    rng = np.random.default_rng(2)
    r2 = rng.normal(0.001, 0.02, 250)
    out2 = risk.performance(r2)
    assert out2["n_obs"] == 250
    assert out2["max_drawdown"] <= 0


def test_correlation_min_periods():
    from apex.analysis import risk
    df = pd.DataFrame({
        "a": np.random.default_rng(0).normal(0, 1, 40),
        "b": list(np.random.default_rng(1).normal(0, 1, 10)) + [np.nan] * 30,
    })
    corr = risk.correlation_matrix(df, min_obs=30)
    assert np.isnan(corr.loc["a", "b"]) or np.isnan(corr.loc["b", "a"])


# ---------------------------------------------------------------------------
# portfolio.py
# ---------------------------------------------------------------------------

def test_equal_and_cap_weights():
    from apex.analysis import portfolio
    assert portfolio.equal_weight(["A", "B"]) == {"A": 0.5, "B": 0.5}
    w = portfolio.market_cap_weight({"A": 30, "B": 10, "C": 0, "D": None})
    assert w == pytest.approx({"A": 0.75, "B": 0.25})


def test_inverse_vol_prefers_stable():
    from apex.analysis import portfolio
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "stable": rng.normal(0, 0.005, 100),
        "wild": rng.normal(0, 0.05, 100),
    })
    w = portfolio.inverse_vol_weight(df, min_obs=60)
    assert w["stable"] > w["wild"]


def test_min_variance_and_concentration():
    from apex.analysis import portfolio
    rng = np.random.default_rng(0)
    # two assets: one low-vol, one high-vol, low correlation
    df = pd.DataFrame({
        "low": rng.normal(0, 0.005, 200),
        "high": rng.normal(0, 0.05, 200),
    })
    mv = portfolio.min_variance_weights(df, shrinkage=0.2, min_obs=60)
    assert "weights" in mv
    assert mv["weights"]["low"] > mv["weights"]["high"]
    c = portfolio.concentration(mv["weights"])
    assert c["top1_weight"] > 0.5
    assert c["effective_positions"] < 2.0


def test_min_variance_insufficient():
    from apex.analysis import portfolio
    df = pd.DataFrame({"a": [0.01] * 10, "b": [0.02] * 10})
    r = portfolio.min_variance_weights(df, min_obs=60)
    assert "error" in r


def test_turnover():
    from apex.analysis import portfolio
    t = portfolio.turnover({"A": 0.5, "B": 0.5}, {"B": 0.5, "C": 0.5})
    assert t["one_way_turnover"] == pytest.approx(0.5)
    assert t["names_changed"] == ["C"]
    assert t["names_dropped"] == ["A"]


def test_compare_weightings_end_to_end():
    from apex.analysis import portfolio
    rng = np.random.default_rng(0)
    df = pd.DataFrame({s: rng.normal(0.0005, 0.01, 150)
                       for s in ["A", "B", "C", "D"]})
    out = portfolio.compare_weightings(["A", "B", "C", "D"], df,
                                       caps={"A": 40, "B": 30, "C": 20, "D": 10})
    assert "equal_weight" in out["schemes"]
    assert "min_variance" in out["schemes"]
    eq = out["schemes"]["equal_weight"]
    assert "sharpe" in eq


# ---------------------------------------------------------------------------
# event_study.py
# ---------------------------------------------------------------------------

def test_event_study_basic():
    from apex.analysis import event_study
    sec = _price_df(200, seed=5)
    bench = _price_df(200, seed=9, drift=0.0002)
    # event at bar 100
    ev_date = sec["date"].iloc[100]
    out = event_study.event_study(sec, bench, [ev_date, "not-a-date"],
                                  pre=5, post=10)
    assert out["n_events"] == 1
    assert out["n_skipped"] == 1
    assert "mean_car_window" in out
    assert out["events"][0]["car_window"] is not None


def test_event_study_no_data():
    from apex.analysis import event_study
    out = event_study.event_study(pd.DataFrame(), _price_df(50), ["2024-01-01"])
    assert "error" in out


def test_event_study_dict_events():
    from apex.analysis import event_study
    sec = _price_df(150, seed=7)
    bench = _price_df(150, seed=11)
    d = str(sec["date"].iloc[80].date())
    out = event_study.event_study(
        sec, bench, [{"published_at": d, "headline": "Test event"}],
        pre=3, post=5)
    assert out["n_events"] == 1
    assert out["events"][0]["event"] == "Test event"


# ---------------------------------------------------------------------------
# factor_research.py
# ---------------------------------------------------------------------------

def test_decile_spread_monotonic():
    from apex.analysis import factor_research as fr
    rng = np.random.default_rng(0)
    n = 60
    factor = pd.Series(rng.normal(0, 1, n))
    # forward returns = factor + noise -> top should beat bottom
    fwd = pd.Series(factor.values * 0.05 + rng.normal(0, 0.01, n))
    out = fr.factor_decile_spread(factor, fwd, q=0.2)
    assert out["spread"] > 0
    assert out["top_mean"] > out["bottom_mean"]


def test_decile_spread_small_universe():
    from apex.analysis import factor_research as fr
    out = fr.factor_decile_spread(pd.Series(range(5)), pd.Series(range(5)))
    assert "error" in out


def test_cross_sectional_ic():
    from apex.analysis import factor_research as fr
    rng = np.random.default_rng(0)
    n = 50
    f = pd.DataFrame({
        "good": rng.normal(0, 1, n),
        "noise": rng.normal(0, 1, n),
    })
    fwd = pd.Series(f["good"].values * 0.1 + rng.normal(0, 0.01, n))
    ics = fr.cross_sectional_ic(f, fwd)
    assert ics["good"]["ic"] > 0.5
    assert abs(ics["noise"]["ic"]) < 0.5


def test_ic_series_on_synthetic_panel():
    from apex.analysis import factor_research as fr
    rng = np.random.default_rng(0)
    # returns panel: 20 assets x 300 days
    dates = pd.bdate_range("2023-01-01", periods=300)
    cols = [f"S{i}" for i in range(20)]
    rets = pd.DataFrame(rng.normal(0.0005, 0.01, (300, 20)),
                        index=dates, columns=cols)
    # factor panel: momentum = past return -> should positively predict
    formation = [dates[100], dates[150], dates[200]]
    factor_panel = {}
    for fname in ("momentum",):
        rows = []
        for fd in formation:
            pos = dates.get_loc(fd)
            past = (1 + rets.iloc[pos - 60:pos]).prod() - 1
            rows.append(past)
        factor_panel[fname] = pd.DataFrame(rows, index=formation,
                                           columns=cols)
    out = fr.ic_series(rets, factor_panel, horizon=21, step=21)
    assert "momentum" in out
    assert out["momentum"]["n_periods"] >= 1


def test_build_factor_series_shapes():
    from apex.analysis import factor_research as fr
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2023-01-01", periods=400)
    cols = ["AAA", "BBB"]
    rets = pd.DataFrame(rng.normal(0.0005, 0.01, (400, 2)),
                        index=dates, columns=cols)
    metrics = {
        "AAA": {"pe_ratio": 10, "market_cap": 1e10, "roe": 0.2,
                "profit_margin": 0.2, "revenue_growth": 0.1,
                "earnings_growth": 0.15, "total_debt": 1e9,
                "total_cash": 5e8, "ebitda": 2e9},
        "BBB": {"pe_ratio": 30, "market_cap": 5e9, "roe": 0.05,
                "profit_margin": 0.05, "revenue_growth": 0.02,
                "earnings_growth": 0.03, "total_debt": 5e9,
                "total_cash": 1e8, "ebitda": 5e8},
    }
    panels = fr.build_factor_series(metrics, rets,
                                    [dates[300], dates[350]])
    assert set(panels) == {"value", "momentum", "quality", "low_vol",
                           "size"}
    # AAA cheaper (higher EY) -> higher value z-score than BBB
    assert panels["value"].loc[dates[300], "AAA"] > \
        panels["value"].loc[dates[300], "BBB"]


# ---------------------------------------------------------------------------
# ml/evaluate.py
# ---------------------------------------------------------------------------

class _DummyClassifier:
    """Trivial threshold classifier — proves the harness needs no sklearn."""

    def __init__(self, thresh=0.0):
        self.thresh = thresh
        self.w = None

    def fit(self, X, y):
        # "learn": positive class when feature0 mean > overall mean
        self.w = float(X[y == 1, 0].mean() - X[y == 0, 0].mean()) \
            if len(set(y)) == 2 else 0.0
        self.bias = float(X[:, 0].mean())
        return self

    def predict_proba(self, X):
        z = 1.0 / (1.0 + np.exp(-(X[:, 0] - self.bias) *
                                 (10 * self.w if self.w else 1)))
        return np.column_stack([1 - z, z])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def test_ml_eval_harness_end_to_end():
    from apex.ml import evaluate as ml
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(0, 1, (n, 3))
    # label depends on x0 — learnable signal
    y = (x[:, 0] + rng.normal(0, 0.5, n) > 0).astype(int)
    out = ml.evaluate_classifier(
        _DummyClassifier, x, y, model_name="test:dummy",
        features=["x0", "x1", "x2"], target="direction")
    assert "test" in out
    assert out["test"]["n"] == pytest.approx(
        out["split"]["sizes"]["test"], abs=0)
    assert out["test"]["accuracy"] > 0.6  # learnable signal
    assert out["test"]["auc"] is not None
    assert out["registry_id"]


def test_ml_eval_rejects_single_class():
    from apex.ml import evaluate as ml
    X = np.random.default_rng(0).normal(size=(50, 2))
    y = np.zeros(50, dtype=int)
    out = ml.evaluate_classifier(_DummyClassifier, X, y,
                                 model_name="test:bad")
    assert "error" in out


def test_ml_eval_too_few():
    from apex.ml import evaluate as ml
    out = ml.evaluate_classifier(_DummyClassifier,
                                 np.random.rand(10, 2),
                                 np.random.randint(0, 2, 10),
                                 model_name="test:tiny")
    assert "error" in out


def test_time_split_contiguous():
    from apex.ml import evaluate as ml
    s = ml.time_split(100)
    assert s["train"][-1] < s["val"][0] < s["test"][0]
    assert len(s["test"]) == 20


def test_metrics_perfect_and_random():
    from apex.ml.evaluate import _metrics
    y = np.array([0, 1] * 50)
    perfect = _metrics(y, y.copy(), np.array([0.01, 0.99] * 50))
    assert perfect["accuracy"] == 1.0
    assert perfect["auc"] == 1.0
    coin = _metrics(y, np.random.default_rng(0).integers(0, 2, 100),
                    np.random.default_rng(1).random(100))
    assert 0.3 < coin["accuracy"] < 0.7
