"""Tests for the second quantitative batch: validation, forensics,
valuation extensions, pairs, stress, portfolio schemes, ML baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apex.analysis import validation as val
from apex.analysis import forensics as fore
from apex.analysis import pairs, stress
from apex.analysis import portfolio as pf
from apex.analysis import valuation as vv
from apex.ml import models as mlm


def _rets(n=300, seed=0, vol=0.02, drift=0.0004):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(drift, vol, n),
                     index=pd.date_range("2020-01-01", periods=n))


def _prices(n=300, seed=1):
    return (1 + _rets(n, seed)).cumprod() * 100


# ------------------------------------------------------- validation.py

def test_bootstrap_ci_mean():
    r = _rets(400, seed=3).values
    out = val.bootstrap_ci(r, stat="mean", n_boot=300, seed=1)
    assert out["ci_low"] < out["ci_high"]
    assert out["point_estimate"] is not None
    assert out["n_boot"] <= 300


def test_bootstrap_rejects_short():
    out = val.bootstrap_ci(_rets(10).values, n_boot=50)
    assert "error" in out


def test_bootstrap_sharpe():
    r = _rets(400, seed=7, drift=0.001).values
    out = val.bootstrap_ci(r, stat="sharpe", n_boot=200, seed=1)
    assert "ci_low" in out and "ci_high" in out


def test_deflated_sharpe():
    r = _rets(500, seed=4, drift=0.001).values
    out = val.deflated_sharpe(r, n_trials=10)
    for k in ("sharpe_observed", "deflated_sharpe_prob",
              "expected_max_sharpe_null_ann", "n_trials"):
        assert k in out
    assert 0 <= out["deflated_sharpe_prob"] <= 1


def test_deflated_sharpe_short():
    out = val.deflated_sharpe(_rets(10).values, n_trials=5)
    assert "error" in out


def test_multiple_testing_bonferroni_bh():
    out = val.multiple_testing(
        {"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.2, "e": 0.5})
    assert out["n_tests"] == 5
    # Bonferroni threshold = 0.05/5 = 0.01 → only 'a' passes
    assert out["results"]["a"]["bonferroni_pass"] is True
    assert out["results"]["b"]["bonferroni_pass"] is False
    assert out["bonferroni_significant_count"] == 1


def test_walk_forward_no_overlap():
    folds = list(val.walk_forward(500, train_size=200, test_size=50,
                                  step=50))
    assert len(folds) >= 3
    for f in folds:
        assert f["train"][-1] < f["test"][0]
        assert len(f["test"]) == 50
        assert f["train"][0] == 0  # anchored origin — train grows


def test_rolling_window_fixed_train():
    folds = list(val.rolling_window(400, train_size=100, test_size=50,
                                    step=50))
    assert len(folds) >= 2
    for f in folds:
        assert len(f["train"]) == 100


def test_purged_cv_embargo():
    folds = list(val.purged_cv(300, k=4, embargo=5, label_span=10))
    assert len(folds) == 4
    for f in folds:
        # every train idx must be outside test fold ± (label_span+embargo)
        t_lo, t_hi = f["test"][0], f["test"][-1]
        for j in f["train"]:
            assert not (j + 10 >= t_lo - 5 and j <= t_hi + 5)


# -------------------------------------------------------- forensics.py

def _frame(items):
    """Build a factors.py-style statement frame: index=line items,
    columns=fiscal years (most recent first)."""
    years = ["FY2024", "FY2023"]
    return pd.DataFrame({y: [items.get(k, [None])[i] for k in items]
                         for y in years} if False else
                        {years[i]: [v[i] for v in items.values()]
                         for i in range(len(years))},
                        index=list(items.keys()))


def _stmt_frame(vals):
    """vals: {line_item: [fy_latest, fy_prior]} → index=line items,
    columns=fiscal years most-recent-first (yfinance convention)."""
    return pd.DataFrame(vals, index=["FY2024", "FY2023"]).T


def test_forensic_report_basic():
    income = _stmt_frame({
        "Net Income": [100.0, 85.0],
        "Total Revenue": [800.0, 760.0],
        "Operating Income": [150.0, 130.0],
        "Interest Expense": [20.0, 18.0],
    })
    balance = _stmt_frame({
        "Total Assets": [1000.0, 950.0],
        "Total Debt": [200.0, 220.0],
        "Cash And Cash Equivalents": [50.0, 40.0],
        "Net Receivables": [120.0, 100.0],
        "Inventory": [80.0, 70.0],
        "Goodwill": [50.0, 50.0],
    })
    cashflow = _stmt_frame({
        "Net Cash from Operating": [90.0, 80.0],
        "Capital Expenditure": [-40.0, -35.0],
        "Free Cash Flow": [50.0, 45.0],
    })
    out = fore.forensic_report(income, balance, cashflow, ebitda=150.0)
    r = out["ratios"]
    # Sloan accruals = (100-90)/1000 = 0.01
    assert r["sloan_accruals"] == pytest.approx(0.01, abs=0.005)
    assert r["interest_coverage"] == pytest.approx(7.5, abs=0.01)
    # net debt = 200-50=150; /EBITDA 150 = 1.0
    assert r["net_debt_to_ebitda"] == pytest.approx(1.0, abs=0.01)
    assert r["receivables_growth"] == pytest.approx(0.2, abs=0.01)
    assert r["revenue_growth"] == pytest.approx(800/760 - 1, abs=0.01)
    assert 0 <= out["coverage"] <= 1
    assert "caveat" in out


def test_forensic_flags_high_accruals():
    income = _stmt_frame({"Net Income": [100.0, 80.0]})
    balance = _stmt_frame({"Total Assets": [1000.0, 900.0]})
    cashflow = _stmt_frame({"Net Cash from Operating": [-20.0, 15.0]})
    # accruals = (100 - (-20))/1000 = 0.12 > 0.10 threshold
    out = fore.forensic_report(income, balance, cashflow)
    assert any("accrual" in f for f in out["flags"])


def test_forensic_missing_data_no_crash():
    out = fore.forensic_report(None, None, None)
    assert out["coverage"] == 0.0
    assert out["ratios"]["sloan_accruals"] is None


# ------------------------------------------------- valuation extensions

def test_fcfe_basic():
    out = vv.dcf_fcfe(fcf_ttm=None, net_income_ttm=100.0,
                      dep_ttm=30.0, capex_ttm=40.0, net_debt_change=10.0,
                      beta=1.0, shares_out=50.0,
                      growth_5y=0.08, terminal_growth=0.02)
    assert out["fcfe_ttm"] == pytest.approx(80.0)
    assert out["per_share"] is not None and out["per_share"] > 0
    assert "equity_value" in out


def test_fcfe_requires_ni():
    out = vv.dcf_fcfe(fcf_ttm=None, net_income_ttm=None,
                      dep_ttm=None, capex_ttm=None, net_debt_change=None,
                      beta=None)
    assert "error" in out


def test_residual_income_premium():
    out = vv.residual_income(book_value_per_share=50.0, roe=0.15,
                             required_return=0.10, growth_fade_years=10,
                             terminal_roe=0.10)
    assert out["value_per_share"] > 50.0
    assert out["premium_to_book"] > 0


def test_residual_income_missing():
    out = vv.residual_income(book_value_per_share=None, roe=0.15,
                             required_return=0.10)
    assert "error" in out


def test_reverse_dcf_recovers_growth():
    # value a firm at g=8%, then reverse should recover ~8%
    wacc, tg = 0.10, 0.02
    fcf = 10.0
    # replicate ev_at
    f = fcf
    pv = 0.0
    for y in range(1, 6):
        f *= 1.08
        pv += f / (1 + wacc) ** y
    tv = f * (1 + tg) / (wacc - tg)
    ev = pv + tv / (1 + wacc) ** 5
    out = vv.reverse_dcf(market_cap=ev, fcf_ttm=fcf, wacc=wacc,
                         terminal_growth=tg, explicit_years=5)
    assert out["implied_growth"] == pytest.approx(0.08, abs=0.01)


def test_reverse_dcf_no_solution():
    out = vv.reverse_dcf(market_cap=1e12, fcf_ttm=1.0, wacc=0.10)
    assert "error" in out


def test_relative_comps_median():
    subject = {"trailing_eps": 5.0, "pe_ratio": 18.0}
    peers = [{"pe_ratio": 10.0, "trailing_eps": 1.0},
             {"pe_ratio": 20.0, "trailing_eps": 1.0},
             {"pe_ratio": 30.0, "trailing_eps": 1.0},
             {"pe_ratio": 40.0, "trailing_eps": 1.0}]
    out = vv.relative_comps(subject, peers)
    m = out["metrics"]["pe_ratio"]
    assert m["peer_median"] == pytest.approx(25.0)
    assert m["implied_value_at_median"] == pytest.approx(125.0)


def test_relative_comps_too_few_peers():
    out = vv.relative_comps({}, [{"pe_ratio": 15.0}, {"pe_ratio": 20.0}])
    assert "error" in out["metrics"]["pe_ratio"]


def test_net_net_screen():
    out = vv.net_net_screen(current_assets=500.0, inventory=200.0,
                            total_liabilities=300.0, market_cap=150.0,
                            haircut_inventory=0.5)
    # NCAV = 500 - 200*0.5 - 300 = 100 → market cap 150 > NCAV → not net-net
    assert out["ncav"] == pytest.approx(100.0)
    assert out["net_net"] is False
    out2 = vv.net_net_screen(current_assets=500.0, inventory=100.0,
                             total_liabilities=200.0, market_cap=100.0)
    # NCAV = 500-50-200=250 > 100 → net-net
    assert out2["net_net"] is True


def test_net_net_missing():
    out = vv.net_net_screen(None, None, 100.0, 50.0)
    assert "error" in out


# -------------------------------------------------------------- pairs.py

def test_fit_hedge_recovers_ratio():
    n = 250
    x = _prices(n, seed=10)
    y = x ** 1.5
    out = pairs.fit_hedge(y, x)
    assert "hedge_ratio" in out
    assert out["hedge_ratio"] == pytest.approx(1.5, abs=0.3)
    assert out["r_squared"] > 0.9


def test_fit_hedge_short():
    out = pairs.fit_hedge(_prices(10), _prices(10, seed=2))
    assert "error" in out


def test_half_life_stationary_vs_random_walk():
    rng = np.random.default_rng(0)
    ar = pd.Series(np.convolve(rng.normal(0, 1, 400), [0.9, 0.1], "same"))
    out_ar = pairs.half_life(ar)
    out_rw = pairs.half_life(pd.Series(np.cumsum(
        rng.normal(0, 1, 400))))
    assert out_ar["verdict"] in ("fast_mr", "moderate_mr", "slow_mr",
                                "oscillatory_no_mr")
    # random walk should be more persistent than the stationary AR
    # (either flagged non-stationary or a much longer half-life)
    ar_hl = out_ar["half_life_periods"]
    rw_hl = out_rw["half_life_periods"]
    if out_rw["verdict"] == "non_stationary" or rw_hl is None:
        pass
    elif ar_hl is not None:
        assert rw_hl > ar_hl


def test_spread_zscore_and_diagnostics():
    n = 250
    x = _prices(n, seed=20)
    noise = pd.Series(np.random.default_rng(3).normal(0, 0.001, n),
                      index=x.index)
    y = x * (1 + noise).cumprod()
    out = pairs.pairs_diagnostics(y, x, window=60)
    assert "hedge" in out and "half_life" in out
    assert "caveat" in out


def test_pair_signal_entry():
    assert pairs.pair_signal_entry(2.5) == -1
    assert pairs.pair_signal_entry(-2.5) == 1
    assert pairs.pair_signal_entry(0.2, exit_z=0.5) == 0


# -------------------------------------------------------------- stress.py

def test_monte_carlo_shape():
    r = _rets(300, seed=5).values
    out = stress.monte_carlo(r, horizon_days=126, n_sims=300, seed=1)
    assert out["terminal_median"] > 0
    assert 0 <= out["prob_loss"] <= 1
    assert out["var_95"] >= 0
    assert out["cvar_95"] >= out["var_95"] - 1e-9
    assert out["n_sims"] == 300


def test_monte_carlo_short():
    out = stress.monte_carlo(_rets(20).values, n_sims=50)
    assert "error" in out


def test_historical_stress():
    idx = pd.date_range("2020-01-01", periods=300)
    df = pd.DataFrame({"A": _rets(300, 1).values,
                       "B": _rets(300, 2).values}, index=idx)
    out = stress.historical_stress(df, {"A": 0.5, "B": 0.5},
                                   window=20, n_scenarios=3)
    assert out["n_scenarios"] <= 3
    assert out["worst_case"] < 0.5


def test_scenario_shock():
    out = stress.scenario_shock({"A": 0.6, "B": 0.4},
                                {"A": -0.20, "B": -0.10})
    assert out["portfolio_impact"] == pytest.approx(-0.16, abs=1e-4)
    assert out["n_shocked"] == 2


# ------------------------------------------------- portfolio additions

def _two_asset_df():
    idx = pd.date_range("2020-01-01", periods=200)
    return pd.DataFrame({
        "LOW": np.random.default_rng(1).normal(0.0005, 0.005, 200),
        "HIGH": np.random.default_rng(2).normal(0.0005, 0.03, 200),
    }, index=idx)


def test_risk_parity_weights():
    out = pf.risk_parity_weights(_two_asset_df())
    assert "weights" in out
    assert out["symbols_evaluated"] == 2
    assert abs(sum(out["weights"].values()) - 1) < 0.01
    assert out["weights"]["LOW"] > out["weights"]["HIGH"]


def test_vol_target_weights():
    out = pf.vol_target_weights(_two_asset_df(), target_vol=0.15,
                                max_leverage=2.0)
    assert "weights" in out
    assert "expected_vol" in out


def test_max_diversification_weights():
    out = pf.max_diversification_weights(_two_asset_df())
    assert "weights" in out
    assert abs(sum(out["weights"].values()) - 1) < 0.01


# ----------------------------------------------------------- ml models

def test_numpy_logistic_separates():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    m = mlm.NumpyLogistic(epochs=500, lr=0.5)
    m.fit(X, y)
    p = m.predict_proba(X)[:, 1]
    acc = ((p > 0.5).astype(int) == y).mean()
    assert acc > 0.9


def test_numpy_logistic_predict_before_fit():
    with pytest.raises(RuntimeError):
        mlm.NumpyLogistic().predict_proba(np.ones((2, 3)))


def test_numpy_logistic_multiclass_rejected():
    X = np.random.default_rng(0).normal(size=(50, 2))
    y = np.array([0, 1, 2] * 16 + [0, 1])
    with pytest.raises(ValueError):
        mlm.NumpyLogistic().fit(X, y)


def test_numpy_ridge_recovers_linear():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(0, 0.1, 300)
    m = mlm.NumpyRidge(l2=0.1).fit(X, y)
    pred = m.predict(X)
    assert np.corrcoef(pred, y)[0, 1] > 0.95


def test_make_baseline():
    assert isinstance(mlm.make_baseline("logistic"), mlm.NumpyLogistic)
    assert isinstance(mlm.make_baseline("ridge"), mlm.NumpyRidge)
    with pytest.raises(ValueError):
        mlm.make_baseline("xgboost")
