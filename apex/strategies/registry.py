"""Strategy registry — one catalog for every strategy/screen APEX can run.

Two sources feed the common ``Signal`` schema (spec Phase 8):

- ``screener:*`` — criteria executed by the vendored ``screener`` CLI via
  ``apex.integrations.screener_bridge``. These are *screens*: they rank a
  universe, they are not calibrated predictors.
- ``apex:*`` — deterministic analyzers inside APEX (technical pillars,
  momentum, event materiality, growth inflection, unusual activity, regime).

Every entry declares family, markets, required data, parameters, known
limitations and the benchmark it should be judged against. A strategy is
NOT considered validated until the hypothesis/validation engine has
out-of-sample evidence — see ``apex/models.py::Hypothesis``.
"""
from __future__ import annotations

from typing import Any

# Common metadata keys: family, source, markets, required_data, params,
# limitations, benchmark, validation (hypothesis status or "unvalidated").

SCREENER_STRATEGIES: dict[str, dict[str, Any]] = {
    # --- trend / momentum family ---
    "ema": {
        "family": "trend", "source": "screener", "markets": ["US", "IN"],
        "required_data": "daily OHLCV (TradingView/yfinance)",
        "params": "EMA stack alignment (9/21/50/200 typical)",
        "limitations": "trend filter only; no entry/exit edge by itself; "
                       "rank output is ordinal not probabilistic",
        "benchmark": "equal-weight universe / buy-and-hold index",
        "validation": "unvalidated",
    },
    "ema_breakout": {
        "family": "breakout", "source": "screener", "markets": ["US", "IN"],
        "required_data": "daily OHLCV",
        "params": "EMA stack + Donchian/channel breakout",
        "limitations": "breakout whipsaws in ranges; needs regime filter",
        "benchmark": "universe median return over same horizon",
        "validation": "unvalidated",
    },
    "breakout": {
        "family": "breakout", "source": "screener", "markets": ["US", "IN"],
        "required_data": "daily OHLCV",
        "params": "price/channel breakout",
        "limitations": "as above; false breakouts common in high-vol regimes",
        "benchmark": "universe median",
        "validation": "unvalidated",
    },
    "near_52_high": {
        "family": "momentum", "source": "screener", "markets": ["US", "IN"],
        "required_data": "daily OHLCV (>= 252 bars)",
        "params": "distance to 52w high within band",
        "limitations": "proximity != breakout; extended names can revert",
        "benchmark": "universe median",
        "validation": "unvalidated",
    },
    "momentum_12_1": {
        "family": "momentum", "source": "screener", "markets": ["US", "IN"],
        "required_data": "daily OHLCV (>= ~300 bars)",
        "params": "12-1 month price momentum",
        "limitations": "well-documented factor; crashes in reversals; "
                       "needs volatility scaling for fair comparison",
        "benchmark": "market index + random-selection control",
        "validation": "unvalidated",
    },
    "momentum_12_1_ema10": {
        "family": "momentum", "source": "screener", "markets": ["US", "IN"],
        "required_data": "daily OHLCV",
        "params": "12-1 momentum gated by 10d EMA trend",
        "limitations": "adds trend gate; lag on entries",
        "benchmark": "momentum_12_1 alone (ablation)",
        "validation": "unvalidated",
    },
    "intraday_momentum": {
        "family": "momentum", "source": "screener", "markets": ["US", "IN"],
        "required_data": "intraday bars",
        "params": "intraday momentum pattern",
        "limitations": "requires intraday data — APEX store is EOD only; "
                       "expect limited coverage",
        "benchmark": "EOD momentum baseline",
        "validation": "unvalidated",
    },
    "intraday_breakout": {
        "family": "breakout", "source": "screener", "markets": ["US", "IN"],
        "required_data": "intraday bars",
        "params": "intraday breakout",
        "limitations": "same intraday-data limitation",
        "benchmark": "EOD breakout baseline",
        "validation": "unvalidated",
    },
    "above_avg_volume": {
        "family": "activity", "source": "screener", "markets": ["US", "IN"],
        "required_data": "daily volume",
        "params": "volume above N-day average",
        "limitations": "volume alone is not directional evidence",
        "benchmark": "random same-liquidity names",
        "validation": "unvalidated",
    },
    # --- value / quality / growth family ---
    "value": {
        "family": "value", "source": "screener", "markets": ["US", "IN"],
        "required_data": "fundamentals (P/E, P/B, EV/EBITDA)",
        "params": "valuation thresholds",
        "limitations": "value traps; sector-relative needed",
        "benchmark": "sector median valuation",
        "validation": "unvalidated",
    },
    "cheap_quality": {
        "family": "value+quality", "source": "screener", "markets": ["US", "IN"],
        "required_data": "fundamentals",
        "params": "low valuation + profitability filters",
        "limitations": "fundamentals freshness varies by market",
        "benchmark": "value-only and quality-only ablations",
        "validation": "unvalidated",
    },
    "quality": {
        "family": "quality", "source": "screener", "markets": ["US", "IN"],
        "required_data": "fundamentals (ROE, margins, leverage)",
        "params": "profitability/leverage thresholds",
        "limitations": "quality factor is slow-moving; low turnover",
        "benchmark": "market index",
        "validation": "unvalidated",
    },
    "momentum_value": {
        "family": "momentum+value", "source": "screener", "markets": ["US", "IN"],
        "required_data": "daily OHLCV + fundamentals",
        "params": "momentum gated by valuation",
        "limitations": "two-factor interaction needs interaction-term test",
        "benchmark": "each factor alone",
        "validation": "unvalidated",
    },
    "undervalued": {
        "family": "value", "source": "screener", "markets": ["US", "IN"],
        "required_data": "fundamentals",
        "params": "proprietary undervaluation score",
        "limitations": "model internals should be reviewed before trusting",
        "benchmark": "sector median",
        "validation": "unvalidated",
    },
    "dividend": {
        "family": "income", "source": "screener", "markets": ["US", "IN"],
        "required_data": "fundamentals (yield, payout)",
        "params": "dividend yield/payout thresholds",
        "limitations": "India dividend data coverage thinner than US",
        "benchmark": "yield-index / sector peers",
        "validation": "unvalidated",
    },
    "mark_minervini": {
 "family": "trend-template", "source": "screener", "markets": ["US"],
        "required_data": "daily OHLCV (SEPA template)",
        "params": "Minervini Trend Template (8 criteria)",
        "limitations": "US-centric rules; India applicability untested",
        "benchmark": "trend-only baseline",
        "validation": "unvalidated",
    },
}

APEX_STRATEGIES: dict[str, dict[str, Any]] = {
    "technical_setup": {
        "family": "trend+structure", "source": "apex:analysis.scoring",
        "markets": ["US", "IN"],
        "required_data": ">= 210 daily bars in parquet store",
        "params": "score_technical() — SMA200/50 stack, EMA stack, "
                  "12-1 momentum, RSI band, vol contraction, Donchian",
        "limitations": "composite heuristic, weights in "
                       "scoring_weights.json are priors not fitted",
        "benchmark": "equal-weight universe",
        "validation": "unvalidated — predictions ledger accumulating",
    },
    "momentum": {
        "family": "momentum", "source": "apex:analysis.scoring",
        "markets": ["US", "IN"],
        "required_data": "daily OHLCV",
        "params": "score_momentum() — ret_21d/ret_63d/rs_63d blend",
        "limitations": "relative strength needs reliable benchmark series",
        "benchmark": "index + factor baseline",
        "validation": "unvalidated",
    },
    "event_quality": {
        "family": "event-driven", "source": "apex:analysis.scoring",
        "markets": ["US", "IN"],
        "required_data": "classified events linked to security",
        "params": "score_event() — materiality*confidence + direction",
        "limitations": "depends on upstream LLM classification quality; "
                       "confidence is tier-capped, not calibrated",
        "benchmark": "no-event control group",
        "validation": "unvalidated",
    },
    "growth_inflection": {
        "family": "fundamental-change", "source": "apex:analysis.growth",
        "markets": ["US", "IN"],
        "required_data": "quarterly fundamentals (yfinance current statements)",
        "params": "revenue/profit acceleration, margin expansion, "
                  "cash conversion",
        "limitations": "pit=False — current statements, not point-in-time; "
                       "restatements invisible",
        "benchmark": "sector growth median",
        "validation": "unvalidated",
    },
    "unusual_activity": {
        "family": "activity/anomaly", "source": "apex:analysis.anomaly",
        "markets": ["US", "IN"],
        "required_data": "daily OHLCV in parquet store",
        "params": "RVOL>=3, |move|>=3xATR, 52w-high, volume z>=3, OBV div",
        "limitations": "observations not intent; flags are contemporaneous "
                       "— no forward-return evidence yet",
        "benchmark": "non-flagged matched-liquidity names",
        "validation": "unvalidated",
    },
    "market_regime": {
        "family": "context", "source": "apex:analysis.regime",
        "markets": ["US", "IN"],
        "required_data": "benchmark index bars (GIFT Nifty / SPY proxy)",
        "params": "regime classify() — trend/vol/breadth heuristics",
        "limitations": "heuristic labels; used as a gate not a signal",
        "benchmark": "n/a — context input",
        "validation": "unvalidated",
    },
    "garp_screen": {
        "family": "growth-at-reasonable-price",
        "source": "apex:analysis.screens",
        "markets": ["US", "IN"],
        "required_data": "fundamentals snapshot (PE, growth, D/E, margin)",
        "params": "max_peg=1.5, min_growth=0.10, max_debt_equity=1.0",
        "limitations": "Lynch heuristic; PEG uses trailing growth — "
                       "forward estimates would be better but are not PIT",
        "benchmark": "growth-only and value-only ablations",
        "validation": "unvalidated",
    },
    "magic_formula": {
        "family": "value+quality", "source": "apex:analysis.screens",
        "markets": ["US", "IN"],
        "required_data": "cross-sectional ROC + earnings yield "
                         "(EBIT/IC and EBIT/EV per candidate)",
        "params": "top_frac=0.2, optional min_roc/min_ey filters",
        "limitations": "needs a defined universe; rank-sum is only as "
                       "good as universe completeness; India IC data thinner",
        "benchmark": "equal-weight universe + EY-only / ROC-only ablations",
        "validation": "unvalidated — evaluate IN vs US separately",
    },
    "quality_composite": {
        "family": "quality", "source": "apex:analysis.screens",
        "markets": ["US", "IN"],
        "required_data": "fundamentals snapshot",
        "params": "fixed-band 0-100 components: profitability, "
                  "financial strength, consistency",
        "limitations": "fixed reference bands — not sector-relative; "
                       "bands are priors, not fitted",
        "benchmark": "sector median quality",
        "validation": "unvalidated",
    },
    "forensic_flags": {
        "family": "risk", "source": "apex:analysis.valuation",
        "markets": ["US", "IN"],
        "required_data": "3y annual statements (yfinance)",
        "params": "Altman Z (mfg), Beneish M-Score, Sloan accruals proxy",
        "limitations": "Beneish/Altman are US-calibrated; India accounting "
                       "labels differ — coverage flags must be respected",
        "benchmark": "n/a — risk screen, not return predictor",
        "validation": "unvalidated",
    },
    "cross_market_transmission": {
        "family": "event-driven", "source": "apex:intelligence.cross_market",
        "markets": ["US", "IN"],
        "required_data": "seeded relationships + material events",
        "params": "mechanism-tagged US->IN / IN->US exposure map",
        "limitations": "8 seeded relationships only; coverage is narrow "
                       "and editorial, not exhaustive",
        "benchmark": "unaffected-sector control",
        "validation": "unvalidated",
    },
    "zscore_mean_reversion": {
        "family": "statistical-arbitrage",
        "source": "apex:analysis.backtest:zscore_mr_signal",
        "markets": ["US", "IN"],
        "required_data": "daily OHLCV",
        "params": "window=20, entry_z=2.0",
        "limitations": "fails in trending regimes; no exit logic in "
                       "signal (flat inside band only)",
        "benchmark": "buy-and-hold same window",
        "validation": "unvalidated",
    },
    "bollinger_mean_reversion": {
        "family": "statistical-arbitrage",
        "source": "apex:analysis.backtest:bollinger_mr_signal",
        "markets": ["US", "IN"],
        "required_data": "daily OHLCV",
        "params": "window=20, k=2.0",
        "limitations": "band-touch entry has no edge by itself; needs "
                       "exit + cost model",
        "benchmark": "buy-and-hold",
        "validation": "unvalidated",
    },
    "rsi_reversion": {
        "family": "statistical-arbitrage",
        "source": "apex:analysis.backtest:rsi_reversion_signal",
        "markets": ["US", "IN"],
        "required_data": "daily close",
        "params": "window=14, oversold=30",
        "limitations": "RSI thresholds are convention not evidence; "
                       "no regime conditioning",
        "benchmark": "buy-and-hold",
        "validation": "unvalidated",
    },
    "vol_adj_momentum": {
        "family": "momentum",
        "source": "apex:analysis.backtest:vol_adj_momentum_signal",
        "markets": ["US", "IN"],
        "required_data": "daily OHLCV",
        "params": "lookback=126, skip=21, vol_win=63, top-quartile gate",
        "limitations": "single-asset adaptive threshold; not "
                       "cross-sectionally ranked",
        "benchmark": "raw momentum ablation",
        "validation": "unvalidated",
    },
    "time_series_momentum": {
        "family": "momentum",
        "source": "apex:analysis.backtest:tsmom_signal",
        "markets": ["US", "IN"],
        "required_data": "daily OHLCV",
        "params": "lookback=126, vol_win=63, thresh=0",
        "limitations": "sign-of-Sharpe rule; whipsaws in ranges; "
                       "no vol targeting in signal",
        "benchmark": "always-long",
        "validation": "unvalidated",
    },
    "donchian_breakout": {
        "family": "trend-following",
        "source": "apex:analysis.backtest:donchian_breakout_signal",
        "markets": ["US", "IN"],
        "required_data": "daily OHLCV",
        "params": "window=55",
        "limitations": "entry-only signal; turtle exits not modelled",
        "benchmark": "buy-and-hold",
        "validation": "unvalidated",
    },
    "dual_momentum": {
        "family": "momentum",
        "source": "apex:analysis.backtest:dual_momentum_signal",
        "markets": ["US", "IN"],
        "required_data": "daily OHLCV + benchmark series",
        "params": "lookback=126, skip=21",
        "limitations": "bench alignment is positional not calendar-"
                       "exact; absolute-momentum fallback documented",
        "benchmark": "absolute momentum ablation",
        "validation": "unvalidated",
    },
    "pairs_trading": {
        "family": "statistical-arbitrage",
        "source": "apex:analysis.pairs",
        "markets": ["US", "IN"],
        "required_data": "two aligned price series",
        "params": "OLS log-hedge, rolling z window=60, OU half-life",
        "limitations": "diagnostics only — no two-leg backtest engine; "
                       "cointegration does not persist",
        "benchmark": "n/a — research diagnostic",
        "validation": "unvalidated",
    },
    "portfolio_schemes": {
        "family": "portfolio-construction",
        "source": "apex:analysis.portfolio",
        "markets": ["US", "IN"],
        "required_data": "return matrix",
        "params": "equal/cap/inv-vol/min-var/risk-parity/vol-target/"
                  "max-diversification",
        "limitations": "estimation error in cov/mu dominates; optimiser "
                       "output is only as good as inputs",
        "benchmark": "equal_weight",
        "validation": "unvalidated",
    },
}

STRATEGIES: dict[str, dict[str, Any]] = {
    **{f"screener:{k}": {**v, "strategy_id": f"screener:{k}"}
       for k, v in SCREENER_STRATEGIES.items()},
    **{f"apex:{k}": {**v, "strategy_id": f"apex:{k}"}
       for k, v in APEX_STRATEGIES.items()},
}


def get(strategy_id: str) -> dict[str, Any] | None:
    return STRATEGIES.get(strategy_id)


def by_family(family: str) -> list[dict[str, Any]]:
    return [s for s in STRATEGIES.values() if s["family"] == family]


def registry_summary() -> dict[str, Any]:
    families: dict[str, int] = {}
    for s in STRATEGIES.values():
        families[s["family"]] = families.get(s["family"], 0) + 1
    return {
        "total": len(STRATEGIES),
        "screener": len(SCREENER_STRATEGIES),
        "apex_native": len(APEX_STRATEGIES),
        "families": families,
        "validated": sum(
            1 for s in STRATEGIES.values()
            if not str(s["validation"]).startswith("unvalidated")
        ),
    }
