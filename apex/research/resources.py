"""Research knowledge base — structured resource registry.

Each entry maps a methodology source to what APEX actually implemented,
with status and limitations. This is a *working* registry: ``module``
points at real code, ``status`` reflects verified implementation, not
aspiration. Concepts come from public methodology descriptions and
independently implemented formulas — no copyrighted text is stored.
"""
from __future__ import annotations

from typing import Any

RESOURCES: list[dict[str, Any]] = [
    {
        "id": "graham-intelligent-investor",
        "title": "The Intelligent Investor", "author": "Benjamin Graham",
        "type": "book", "concepts": ["margin_of_safety", "defensive_screen",
                                      "financial_strength"],
        "methodology": "Graham defensive criteria: PE/PB limits, current "
                       "ratio > 2, debt < equity, earnings/dividend history",
        "module": "apex.analysis.valuation.graham_defensive",
        "status": "partial — price/structure subset implemented; 10y "
                  "earnings + 20y dividend tests unevaluable from snapshots",
        "limitations": "needs long history; sector-blind",
    },
    {
        "id": "graham-dodd-security-analysis",
        "title": "Security Analysis", "author": "Graham & Dodd",
        "type": "book", "concepts": ["balance_sheet", "earnings_power",
                                      "asset_value", "solvency"],
        "methodology": "asset-based valuation + solvency analysis",
        "module": "apex.analysis.factors (partial), apex.analysis.valuation",
        "status": "partial — balance-sheet metrics exist; no dedicated "
                  "net-net/asset-value model yet",
        "limitations": "net-net screen not implemented",
    },
    {
        "id": "greenblatt-little-book",
        "title": "The Little Book That Beats the Market",
        "author": "Joel Greenblatt", "type": "book",
        "concepts": ["roc", "earnings_yield", "magic_formula"],
        "methodology": "ROC = EBIT/IC; EY = EBIT/EV; rank sum",
        "module": "apex.analysis.factors.greenblatt + "
                  "apex.analysis.screens.magic_formula_rank",
        "status": "implemented — ROC/EY inputs + cross-sectional rank-sum "
                  "screen; universe-level IN vs US evaluation still pending",
        "limitations": "IC proxy is approximate; universe completeness "
                       "is the caller's responsibility",
    },
    {
        "id": "piotroski-value-investing",
        "title": "Value Investing: The Use of Historical Accounting Data",
        "author": "Joseph Piotroski", "type": "paper",
        "concepts": ["f_score", "financial_strength", "value_conditioning"],
        "methodology": "9 binary tests over 3y statements",
        "module": "apex.analysis.factors.piotroski_fscore",
        "status": "implemented + tested (9-test synthetic case, missing-data "
                  "handling); live-verified on AAPL",
        "limitations": "not PIT; yfinance labels vary by market",
    },
    {
        "id": "altman-1968",
        "title": "Financial Ratios, Discriminant Analysis and the Prediction "
                 "of Corporate Bankruptcy", "author": "Edward Altman",
        "type": "paper", "concepts": ["z_score", "distress"],
        "methodology": "Z = 1.2WC/TA + 1.4RE/TA + 3.3EBIT/TA + 0.6MVE/TL "
                       "+ 1.0S/TA",
        "module": "apex.analysis.valuation.altman_z",
        "status": "implemented (manufacturing form; partial-coverage flag)",
        "limitations": "bank/insurer variants need different inputs; "
                       "private-firm Z'' not implemented",
    },
    {
        "id": "beneish-1999",
        "title": "The Detection of Earnings Manipulation",
        "author": "Messod Beneish", "type": "paper",
        "concepts": ["m_score", "accruals", "earnings_quality"],
        "methodology": "8 weighted indices; M > -1.78 flag",
        "module": "apex.analysis.valuation.beneish_m",
        "status": "implemented; depends on yfinance row-label matching — "
                  "coverage reported per index",
        "limitations": "label fragility; needs 2 full fiscal years",
    },
    {
        "id": "damodaran-valuation",
        "title": "Investment Valuation / Narrative and Numbers",
        "author": "Aswath Damodaran", "type": "book+site",
        "url": "https://pages.stern.nyu.edu/~adamodar/",
        "concepts": ["dcf", "fcff", "wacc", "terminal_value",
                      "relative_valuation", "scenario"],
        "methodology": "two-stage FCFF DCF + sensitivity; DDM; EV multiples",
        "module": "apex.analysis.valuation.dcf_fcff / gordon_ddm",
        "status": "implemented core; no Monte-Carlo, no bank-specific "
                  "FCFE template yet",
        "limitations": "WACC is caller-supplied — no estimation engine",
    },
    {
        "id": "chan-backtesting",
        "title": "Algorithmic Trading / Quantitative Trading",
        "author": "Ernest Chan", "type": "book",
        "concepts": ["walk_forward", "backtest_discipline", "mean_reversion",
                      "momentum"],
        "methodology": "PIT evaluation, costs, benchmark comparison",
        "module": "apex.analysis.backtest",
        "status": "implemented — trailing-window rules, next-open entry, "
                  "cost model, metric suite",
        "limitations": "~1y bars; no walk-forward refits yet",
    },
    {
        "id": "lopez-prado-ml",
        "title": "Advances in Financial Machine Learning",
        "author": "Marcos López de Prado", "type": "book",
        "concepts": ["purged_cv", "embargo", "triple_barrier",
                      "meta_labeling", "deflated_sharpe"],
        "methodology": "leakage-safe CV for financial ML",
        "module": "(not yet implemented — design noted)",
        "status": "not implemented",
        "limitations": "requires ML training pipeline first",
    },
    {
        "id": "fama-french",
        "title": "Common risk factors in returns / five-factor model",
        "author": "Fama & French", "type": "paper",
        "url": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
        "concepts": ["factor_model", "value", "momentum", "profitability",
                      "investment"],
        "methodology": "cross-sectional factor sorts",
        "module": "apex.analysis.factor_research (IC, decile spread, "
                  "ICIR, factor panels)",
        "status": "implemented — factor research engine computes rank IC, "
                  "quintile spreads, IC decay; FF factor return data not "
                  "ingested",
        "limitations": "US factor definitions don't transfer unchanged to IN",
    },
    {
        "id": "jegadeesh-titman-momentum",
        "title": "Returns to Buying Winners and Selling Losers",
        "author": "Jegadeesh & Titman", "type": "paper",
        "concepts": ["momentum", "cross_sectional"],
        "methodology": "J/K-month formation/holding sorts",
        "module": "apex.analysis.backtest.mom_12_1_signal",
        "status": "implemented as eval rule; not yet validated OOS",
        "limitations": "needs >=278 bars — currently unevaluable on 1y data",
    },
    {
        "id": "minervini-sepa",
        "title": "Trade Like a Stock Market Wizard / Think & Trade Like",
        "author": "Mark Minervini", "type": "book",
        "concepts": ["trend_template", "relative_strength", "volatility_contraction"],
        "methodology": "8-criteria trend template + RS percentile",
        "module": "screener criteria 'mark_minervini' + apex technical pillars",
        "status": "screen exists via vendored screener; APEX RS uses "
                  "63d relative strength heuristic",
        "limitations": "full SEPA template not replicated in apex/",
    },
    {
        "id": "buffett-quality",
        "title": "Essays of Warren Buffett / The Warren Buffett Way",
        "author": "Cunningham / Hagstrom", "type": "book",
        "concepts": ["moat", "roic", "capital_allocation", "owner_earnings"],
        "methodology": "durable economics + capital allocation quality",
        "module": "apex.analysis.scoring (quality/governance pillars)",
        "status": "partial — proxies only; no moat scoring (needs "
                  "qualitative data)",
        "limitations": "moat is not measurable from price/fundamentals alone",
    },
    {
        "id": "lynch-one-up-on-wall-street",
        "title": "One Up On Wall Street / Beating the Street",
        "author": "Peter Lynch", "type": "book",
        "concepts": ["garp", "peg", "business_understanding",
                      "growth_categories"],
        "methodology": "PEG ratio, growth categories, GARP screen",
        "module": "apex.analysis.screens (lynch_classify, garp_screen, "
                  "peg_ratio)",
        "status": "implemented + tested; live-verified on AAPL",
        "limitations": "heuristic categories; uses trailing growth; "
                       "scuttlebutt research cannot be automated",
    },
    {
        "id": "cunningham-quality-investing",
        "title": "Quality Investing / The Essays of Warren Buffett",
        "author": "Cunningham, Eide & Hargreaves", "type": "book",
        "concepts": ["quality_factor", "durable_advantage",
                      "financial_consistency"],
        "methodology": "profitability + financial strength + consistency "
                       "composite",
        "module": "apex.analysis.screens.quality_score",
        "status": "implemented — fixed-band composite with coverage "
                  "reporting",
        "limitations": "fixed bands not sector-relative; moat quality "
                       "still needs qualitative input",
    },
    {
        "id": "lopez-prado-purged-cv",
        "title": "purged/embargoed cross-validation",
        "author": "López de Prado", "type": "method",
        "concepts": ["purged_cv", "embargo", "triple_barrier"],
        "methodology": "leakage-safe CV for overlapping labels",
        "module": "(not implemented — contiguous split only in "
                  "apex.ml.evaluate)",
        "status": "not implemented",
        "limitations": "single contiguous split leaks less but still "
                       "allows serial-correlation leakage",
    },
]


def by_concept(concept: str) -> list[dict[str, Any]]:
    c = concept.lower()
    return [r for r in RESOURCES
            if c in {x.lower() for x in r["concepts"]}]


def implemented() -> list[dict[str, Any]]:
    return [r for r in RESOURCES if not r["status"].startswith("not implemented")]
