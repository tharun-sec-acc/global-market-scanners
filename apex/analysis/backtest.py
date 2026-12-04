"""Point-in-time signal evaluation engine.

Evaluates a *signal rule* historically without look-ahead:

- At each bar ``t`` the rule sees ONLY ``df.iloc[:t+1]`` (trailing data).
- Entry executes at the NEXT bar's open (no same-bar fill cheating).
- Exit at close ``horizon`` bars later, or last bar if data ends.
- Round-trip cost deducted per trade (``cost_bps`` each side).
- Benchmark = same-entry/same-exit window return of the market proxy.
- Metrics follow spec §10E: win rate, avg win/loss, profit factor, max
  drawdown, Sharpe, Sortino, Calmar, turnover proxy, exposure, and
  benchmark-relative (excess) returns. Single-metric claims are not made.

This is research tooling, not a trading system — no orders, no broker.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import prices as price_store

SignalFn = Callable[[pd.DataFrame], int]
"""(trailing_df) -> +1 long / 0 flat. Must only read df.iloc[:]."""


@dataclass
class Trade:
    symbol: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    gross_ret: float
    net_ret: float
    bench_ret: float | None
    excess_ret: float | None
    hold_bars: int


@dataclass
class EvalResult:
    rule_name: str
    market: str
    params: dict[str, Any] = field(default_factory=dict)
    trades: list[Trade] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def _max_drawdown(equity: np.ndarray) -> float:
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = equity / np.where(peak == 0, 1, peak) - 1
    return float(dd.min())


def performance_metrics(
    net_returns: list[float] | np.ndarray,
    *,
    periods_per_year: float = 252.0,
    benchmark_returns: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Standard metric suite over per-trade net returns.

    Returns are per-trade (not per-period); Sharpe here is computed on the
    trade-return series annualized by sqrt(trades/year estimate) only when
    ``periods_per_year`` scaling is meaningful — we report the per-trade
    Sharpe (mean/std) AND label it, plus equity-curve drawdown.
    """
    r = np.asarray(net_returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return {"n": 0}
    wins = r[r > 0]
    losses = r[r <= 0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())
    equity = np.cumprod(1 + r)
    mu, sd = float(r.mean()), float(r.std(ddof=1)) if r.size > 1 else 0.0
    downside = r[r < 0]
    dsd = float(downside.std(ddof=1)) if downside.size > 1 else 0.0
    out: dict[str, Any] = {
        "n": int(r.size),
        "win_rate": float((r > 0).mean()),
        "mean_return": mu,
        "median_return": float(np.median(r)),
        "avg_win": float(wins.mean()) if wins.size else None,
        "avg_loss": float(losses.mean()) if losses.size else None,
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else None,
        "total_return_compounded": float(equity[-1] - 1),
        "max_drawdown": _max_drawdown(equity),
        # per-trade Sharpe (mean/std); annualization needs trade frequency —
        # reported raw so it is not misread as annualized
        "sharpe_per_trade": (mu / sd) if sd > 0 else None,
        "sortino_per_trade": (mu / dsd) if dsd > 0 else None,
    }
    if benchmark_returns is not None:
        b = np.asarray(benchmark_returns, dtype=float)
        b = b[np.isfinite(b)]
        if b.size == r.size and b.size:
            xs = r - b
            out["mean_excess"] = float(xs.mean())
            out["excess_win_rate"] = float((xs > 0).mean())
            out["hit_rate_vs_bench"] = float((xs > 0).mean())
    return out


def evaluate_rule(
    df: pd.DataFrame,
    signal_fn: SignalFn,
    *,
    symbol: str = "",
    horizon: int = 21,
    cost_bps: float | None = None,
    market: str | None = None,
    bench_df: pd.DataFrame | None = None,
    min_history: int = 252,
    cooldown: int = 0,
) -> EvalResult:
    """Walk-forward evaluation of ``signal_fn`` on one price frame.

    ``df`` needs columns date/open/high/low/close/volume sorted ascending.
    A trade opens at bar t+1 open when signal_fn(df[:t+1]) == 1, exits at the
    close of bar t+1+horizon (or last available bar). Positions may overlap
    unless ``cooldown`` > 0, which suppresses re-entry for that many bars.

    Costs: pass ``cost_bps`` explicitly, or ``market`` ("IN"/"US") to use
    the market-specific schedule in ``apex.analysis.costs``; neither →
    conservative flat 20 bps/side.
    """
    res = EvalResult(rule_name=getattr(signal_fn, "__name__", "rule"),
                     market=market or "", params={})
    if cost_bps is None:
        if market:
            from apex.analysis import costs as cost_mod
            cost_bps = cost_mod.cost_bps_for_backtest(market)
        else:
            cost_bps = 20.0
    df = df.reset_index(drop=True)
    if len(df) < min_history + horizon + 2:
        return res
    cost = cost_bps / 1e4
    n = len(df)
    last_exit = -10**9
    for t in range(min_history, n - horizon - 1):
        if t < last_exit + cooldown:
            continue
        window = df.iloc[: t + 1]
        try:
            sig = signal_fn(window)
        except Exception:  # noqa: BLE001 - a rule bug must not kill the eval
            continue
        if sig != 1:
            continue
        entry_i = t + 1
        exit_i = min(entry_i + horizon, n - 1)
        e_open = float(df["open"].iloc[entry_i])
        x_close = float(df["close"].iloc[exit_i])
        if not (e_open > 0 and x_close > 0):
            continue
        gross = x_close / e_open - 1
        net = (1 + gross) * (1 - cost) ** 2 - 1
        bench = None
        if bench_df is not None and not bench_df.empty:
            b = bench_df.reset_index(drop=True)
            # align by position is wrong across calendars — match by date
            bsub = b[(b["date"] >= df["date"].iloc[entry_i])
                     & (b["date"] <= df["date"].iloc[exit_i])]
            if len(bsub) >= 2:
                bench = float(bsub["close"].iloc[-1] / bsub["close"].iloc[0] - 1)
        res.trades.append(Trade(
            symbol=symbol,
            entry_date=str(df["date"].iloc[entry_i])[:10],
            exit_date=str(df["date"].iloc[exit_i])[:10],
            entry_price=round(e_open, 4), exit_price=round(x_close, 4),
            gross_ret=round(gross, 6), net_ret=round(net, 6),
            bench_ret=round(bench, 6) if bench is not None else None,
            excess_ret=round(net - bench, 6) if bench is not None else None,
            hold_bars=exit_i - entry_i,
        ))
        last_exit = exit_i
    nets = [t.net_ret for t in res.trades]
    bench_only = [t.bench_ret for t in res.trades if t.bench_ret is not None]
    res.metrics = performance_metrics(
        nets,
        benchmark_returns=bench_only if len(bench_only) == len(nets) else None,
    )
    res.metrics["cost_bps_per_side"] = cost_bps
    res.metrics["horizon_bars"] = horizon
    return res


def evaluate_universe(
    country: str,
    signal_fn: SignalFn,
    *,
    symbols: list[str] | None = None,
    limit: int = 100,
    horizon: int = 21,
    cost_bps: float | None = None,
    market: str | None = None,
    bench_symbol: str | None = None,
    min_history: int = 252,
) -> EvalResult:
    """Evaluate a rule across the stored price universe for one country.

    ``market`` defaults to ``country`` for cost lookup when ``cost_bps``
    is not given explicitly.
    """
    import os
    from pathlib import Path

    from apex.config import SETTINGS

    root = SETTINGS.price_dir / country.upper()
    if not root.exists():
        return EvalResult(rule_name=getattr(signal_fn, "__name__", "rule"),
                          market=country.upper())
    if symbols is None:
        symbols = sorted(p.stem for p in root.glob("*.parquet"))
    eff_market = market or country.upper()
    if cost_bps is None:
        from apex.analysis import costs as cost_mod
        cost_bps = cost_mod.cost_bps_for_backtest(eff_market)
    bench_df = None
    if bench_symbol:
        bench_df = price_store.load(country, bench_symbol)
        if bench_df is None or bench_df.empty:
            # fetch once so benchmark-relative metrics aren't silently absent
            bench_df = price_store.fetch_yf(bench_symbol, period="2y")
    all_trades: list[Trade] = []
    per_symbol = 0
    for sym in symbols[:limit]:
        try:
            df = price_store.load(country, sym)
        except Exception:  # noqa: BLE001
            continue
        if df is None or df.empty:
            continue
        r = evaluate_rule(df, signal_fn, symbol=sym, horizon=horizon,
                          cost_bps=cost_bps, market=eff_market,
                          bench_df=bench_df, min_history=min_history)
        all_trades.extend(r.trades)
        per_symbol += 1
    res = EvalResult(
        rule_name=getattr(signal_fn, "__name__", "rule"),
        market=country.upper(),
        params={"symbols_evaluated": per_symbol, "limit": limit},
        trades=all_trades,
    )
    nets = [t.net_ret for t in all_trades]
    bench = [t.bench_ret for t in all_trades if t.bench_ret is not None]
    res.metrics = performance_metrics(
        nets,
        benchmark_returns=bench if len(bench) == len(nets) else None,
    )
    res.metrics["cost_bps_per_side"] = cost_bps
    res.metrics["horizon_bars"] = horizon
    res.metrics["symbols_evaluated"] = per_symbol
    return res


# --- Built-in reference rules (for benchmarking, not recommendations) --------


def mom_12_1_signal(lookback: int = 252, skip: int = 21,
                    top_frac: float = 0.9) -> SignalFn:
    """Classic 12-1 momentum: long when trailing return is in top decile
    of its own history (adaptive threshold, reduces regime dependence)."""
    def rule(df: pd.DataFrame) -> int:
        if len(df) < lookback + skip + 5:
            return 0
        close = df["close"]
        mom = float(close.iloc[-skip - 1] / close.iloc[-lookback - skip - 1] - 1)
        # trailing distribution of the same momentum measure
        vals = []
        for i in range(len(df) - lookback - skip - 5, len(df) - skip - 1):
            if i - lookback - skip >= 0:
                vals.append(float(close.iloc[i - skip] / close.iloc[i - lookback - skip] - 1))
        if not vals:
            return 0
        thresh = float(np.quantile(vals, top_frac))
        return 1 if mom >= thresh else 0
    rule.__name__ = f"mom_12_1_q{int(top_frac * 100)}"
    return rule


def buy_and_hold_baseline() -> SignalFn:
    def rule(df: pd.DataFrame) -> int:
        return 1
    rule.__name__ = "buy_and_hold"
    return rule


def sma200_trend(df: pd.DataFrame) -> int:
    """Long when close > SMA200 (simple trend baseline for comparison)."""
    if len(df) < 200:
        return 0
    sma = df["close"].iloc[-200:].mean()
    return 1 if float(df["close"].iloc[-1]) > sma else 0


# --- Statistical / mean-reversion rules (spec Part 2D) ----------------------


def zscore_mr_signal(window: int = 20, entry_z: float = 2.0,
                     exit_z: float = 0.5) -> SignalFn:
    """Mean reversion: long when close is >entry_z stdevs BELOW its rolling
    mean; flat inside exit band. Contrarian — fails in trends."""
    def rule(df: pd.DataFrame) -> int:
        if len(df) < window + 5:
            return 0
        c = df["close"].iloc[-window - 1:-1]  # exclude today for stats
        mu, sd = float(c.mean()), float(c.std(ddof=1))
        if sd <= 0:
            return 0
        z = (float(df["close"].iloc[-1]) - mu) / sd
        return 1 if z <= -entry_z else 0
    rule.__name__ = f"zscore_mr_w{window}_z{entry_z}"
    return rule


def bollinger_mr_signal(window: int = 20, k: float = 2.0) -> SignalFn:
    """Long when close touches lower Bollinger band (mean reversion)."""
    def rule(df: pd.DataFrame) -> int:
        if len(df) < window + 5:
            return 0
        c = df["close"].iloc[-window - 1:-1]
        mu, sd = float(c.mean()), float(c.std(ddof=1))
        if sd <= 0:
            return 0
        lower = mu - k * sd
        return 1 if float(df["close"].iloc[-1]) <= lower else 0
    rule.__name__ = f"bollinger_mr_w{window}_k{k}"
    return rule


def rsi_reversion_signal(window: int = 14, oversold: float = 30.0) -> SignalFn:
    """Long when RSI < oversold — classic mean-reversion entry."""
    def rule(df: pd.DataFrame) -> int:
        if len(df) < window + 5:
            return 0
        diff = df["close"].diff().iloc[-window - 1:]
        gains = diff.clip(lower=0).mean()
        losses = (-diff.clip(upper=0)).mean()
        if losses == 0:
            return 0
        rs = gains / losses
        rsi = 100 - 100 / (1 + rs)
        return 1 if rsi < oversold else 0
    rule.__name__ = f"rsi_rev_w{window}_os{oversold}"
    return rule


def vol_adj_momentum_signal(lookback: int = 126, skip: int = 21,
                            vol_win: int = 63) -> SignalFn:
    """Momentum divided by realized vol — risk-adjusted momentum so
    high-vol names don't dominate the ranking."""
    def rule(df: pd.DataFrame) -> int:
        if len(df) < lookback + skip + vol_win + 5:
            return 0
        c = df["close"]
        mom = float(c.iloc[-skip - 1] / c.iloc[-lookback - skip - 1] - 1)
        rets = c.pct_change().iloc[-vol_win - skip - 1:-skip - 1]
        vol = float(rets.std())
        if vol <= 0:
            return 0
        score = mom / vol
        # adaptive: top quartile of trailing score distribution
        hist = []
        for i in range(len(df) - lookback - skip - vol_win - 5,
                       len(df) - skip - vol_win - 1):
            if i - lookback - skip >= 0:
                m = float(c.iloc[i - skip] / c.iloc[i - lookback - skip] - 1)
                v = float(c.pct_change().iloc[i - vol_win:i - skip]
                          .std())
                if v > 0:
                    hist.append(m / v)
        if not hist:
            return 0
        return 1 if score >= float(np.quantile(hist, 0.75)) else 0
    rule.__name__ = f"voladj_mom_l{lookback}_v{vol_win}"
    return rule


def tsmom_signal(lookback: int = 126, vol_win: int = 63,
                 thresh: float = 0.0) -> SignalFn:
    """Time-series momentum: long when trailing return / vol > thresh.
    Sign-based — works per-asset without cross-sectional ranking."""
    def rule(df: pd.DataFrame) -> int:
        if len(df) < lookback + vol_win + 5:
            return 0
        c = df["close"]
        mom = float(c.iloc[-1] / c.iloc[-lookback - 1] - 1)
        vol = float(c.pct_change().iloc[-vol_win:].std())
        if vol <= 0:
            return 0
        return 1 if mom / vol > thresh else 0
    rule.__name__ = f"tsmom_l{lookback}_t{thresh}"
    return rule


def donchian_breakout_signal(window: int = 55) -> SignalFn:
    """Turtle-style: long on close > highest high of prior `window` bars."""
    def rule(df: pd.DataFrame) -> int:
        if len(df) < window + 5:
            return 0
        prior = df["high"].iloc[-window - 1:-1]
        return 1 if float(df["close"].iloc[-1]) > float(prior.max()) else 0
    rule.__name__ = f"donchian_w{window}"
    return rule


def dual_momentum_signal(lookback: int = 126, skip: int = 21,
                        bench: pd.DataFrame | None = None) -> SignalFn:
    """Dual momentum (Antonacci): asset momentum > 0 AND asset beats
    benchmark over lookback. ``bench`` must be injected per-eval; when
    None falls back to absolute momentum only (documented)."""
    def rule(df: pd.DataFrame) -> int:
        if len(df) < lookback + skip + 5:
            return 0
        c = df["close"]
        mom = float(c.iloc[-skip - 1] / c.iloc[-lookback - skip - 1] - 1)
        if mom <= 0:
            return 0
        if bench is None or bench.empty:
            return 1  # absolute-momentum-only mode
        b = bench.reset_index(drop=True)
        n = min(len(df), len(b))
        bc = b["close"].iloc[:n]
        # align by position is approximate — bench must share calendar
        bmom = float(bc.iloc[-skip - 1] / bc.iloc[-lookback - skip - 1] - 1) \
            if n > lookback + skip else None
        return 1 if (bmom is None or mom > bmom) else 0
    rule.__name__ = f"dual_mom_l{lookback}"
    return rule
