"""Rule-based per-entry position sizing — ported from the vendored screener
(``screener.backtester.sizing``) and adapted to APEX's standalone context.

Each rule maps entry-time context to a dollar budget for a new position.
APEX's backtester evaluates signals rather than simulating a portfolio, so
these rules are exposed as a library: callers (strategies, API, reports)
supply equity/base_budget/stop/bars and get a clamped dollar budget back.

Causality rule (same as screener): bar-history rules read only data up to
and including ``signal_idx``. When the indicator is not yet defined there
(insufficient lookback, zero volatility), the rule falls back to the
equal-slot budget — never silently sizes off stale or future data.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import technical as tech


@dataclass(frozen=True)
class SizingParams:
    """Knobs shared by all rules (sensible defaults; not fitted)."""

    top: int = 10                     # slots in the portfolio
    position_pct: float = 0.10        # fixed_fraction: fraction of equity
    risk_pct: float = 0.01            # risk rules: fraction of equity at risk
    atr_window: int = 14
    atr_multiple: float = 2.0         # expected adverse excursion in ATRs
    vol_window: int = 20              # inverse_vol lookback (bars)


@dataclass(frozen=True)
class SizingContext:
    """Entry-time inputs handed to a sizing rule.

    ``equity`` is the capital base the rule sizes against — realized equity
    when compounding is on, initial capital otherwise. ``base_budget`` is
    the equal-slot ceiling (``equity / top``); risk rules are clamped to it.
    """

    equity: float
    base_budget: float
    params: SizingParams
    bars: pd.DataFrame
    signal_idx: int
    stop_loss: float | None = None    # stop as fraction of entry (e.g. 0.05)
    free_slots: int = 1               # slots still to fill from same cash
    cash: float | None = None         # available cash (reinvested rule)


SizerFunc = Callable[[SizingContext], float]

_SIZERS: dict[str, SizerFunc] = {}


def sizer(name: str) -> Callable[[SizerFunc], SizerFunc]:
    """Register a sizing rule. Return ``nan``/raise → equal-slot fallback."""

    def decorate(func: SizerFunc) -> SizerFunc:
        if name in _SIZERS:
            raise ValueError(f"sizing rule already registered: {name}")
        _SIZERS[name] = func
        return func

    return decorate


def available_sizing_rules() -> tuple[str, ...]:
    rest = sorted(n for n in _SIZERS if n != "equal_slot")
    return ("equal_slot", *rest)


@sizer("equal_slot")
def _equal_slot(ctx: SizingContext) -> float:
    return ctx.base_budget


@sizer("reinvested_equal_slot")
def _reinvested_equal_slot(ctx: SizingContext) -> float:
    """One equal slot from marked-to-market equity — may exceed
    ``base_budget``; ``entry_budget_for`` clamps by ``cash/free_slots``."""
    return ctx.equity / max(ctx.params.top, 1)


@sizer("fixed_fraction")
def _fixed_fraction(ctx: SizingContext) -> float:
    return ctx.equity * ctx.params.position_pct


@sizer("fixed_risk")
def _fixed_risk(ctx: SizingContext) -> float:
    # Risk ``risk_pct`` of equity per trade: budget * stop_fraction = risk.
    if not ctx.stop_loss or ctx.stop_loss <= 0:
        raise ValueError("fixed_risk requires a positive stop_loss fraction")
    return ctx.equity * ctx.params.risk_pct / ctx.stop_loss


@sizer("atr_risk")
def _atr_risk(ctx: SizingContext) -> float:
    # Volatility-normalized: treat atr_multiple × ATR as expected adverse
    # excursion; risk ``risk_pct`` of equity against it.
    p = ctx.params
    atr_s = tech.atr(ctx.bars, p.atr_window)
    atr_v = float(atr_s.iloc[ctx.signal_idx])
    close = float(ctx.bars["close"].iloc[ctx.signal_idx])
    if not (math.isfinite(atr_v) and atr_v > 0 and close > 0):
        return math.nan
    stop_fraction = p.atr_multiple * atr_v / close
    return ctx.equity * p.risk_pct / stop_fraction


@sizer("inverse_vol")
def _inverse_vol(ctx: SizingContext) -> float:
    # Size so the position's daily PnL swing (budget × realized daily vol)
    # equals ``risk_pct`` of equity.
    p = ctx.params
    closes = ctx.bars["close"]
    vol = closes.pct_change().rolling(
        p.vol_window, min_periods=p.vol_window).std()
    vol_v = float(vol.iloc[ctx.signal_idx])
    if not (math.isfinite(vol_v) and vol_v > 0):
        return math.nan
    return ctx.equity * p.risk_pct / vol_v


def entry_budget_for(
    rule: str,
    ctx: SizingContext,
    *,
    compounds_slots: bool = False,
) -> float:
    """Dollar budget for the next entry under ``rule``.

    - ``equal_slot`` short-circuits to ``ctx.base_budget``.
    - Risk rules (fixed_risk, atr_risk, inverse_vol, fixed_fraction) are
      clamped to ``[0, base_budget]``.
    - ``reinvested_equal_slot`` may exceed the slot ceiling but is clamped
      by ``cash / free_slots`` when cash is supplied.
    - Non-finite rule output or an unknown indicator state falls back to
      ``base_budget`` — a sizing rule never produces NaN/negative budgets.
    """
    if rule == "equal_slot":
        return max(ctx.base_budget, 0.0)
    func = _SIZERS.get(rule)
    if func is None:
        raise ValueError(
            f"unknown sizing rule {rule!r}; expected one of "
            f"{', '.join(available_sizing_rules())}")
    try:
        raw = float(func(ctx))
    except (ValueError, KeyError, IndexError):
        raw = math.nan
    if not math.isfinite(raw):
        return max(ctx.base_budget, 0.0)
    if compounds_slots:
        ceiling = (max(ctx.cash, 0.0) / max(ctx.free_slots, 1)
                   if ctx.cash is not None else math.inf)
    else:
        ceiling = ctx.base_budget
    return min(max(raw, 0.0), ceiling)


def sizing_allows_slot_growth(rule: str) -> bool:
    """Whether the rule may exceed the current slot ceiling."""
    return rule == "reinvested_equal_slot"


def entry_opens_no_shares(entry_budget: float,
                         entry_shares: float | None = None) -> bool:
    """Whether an entry would create a zero-share position (wastes a slot)."""
    if entry_shares is not None:
        return float(entry_shares) <= 0.0
    return float(entry_budget) <= 0.0


def compare_sizing(
    bars_by_symbol: dict[str, pd.DataFrame],
    *,
    equity: float = 100_000.0,
    top: int = 10,
    rules: tuple[str, ...] | None = None,
    signal_idx: int | None = None,
    stop_loss: float | None = 0.05,
) -> dict[str, Any]:
    """Size the same entry under every rule for each supplied symbol.

    ``signal_idx`` defaults to the last bar of each frame (most recent
    signal). Returns per-rule, per-symbol budgets plus the equal-slot
    baseline — the comparison view a sizing decision needs.
    """
    rules = rules or available_sizing_rules()
    params = SizingParams(top=top)
    base = equity / max(top, 1)
    out: dict[str, Any] = {"equity": equity, "top": top,
                           "equal_slot_budget": round(base, 2),
                           "symbols": {}}
    for sym, bars in bars_by_symbol.items():
        idx = signal_idx if signal_idx is not None else len(bars) - 1
        if idx < 0 or idx >= len(bars):
            continue
        ctx = SizingContext(
            equity=equity, base_budget=base, params=params,
            bars=bars, signal_idx=idx, stop_loss=stop_loss)
        out["symbols"][sym] = {
            r: round(entry_budget_for(r, ctx,
                                      compounds_slots=(
                                          sizing_allows_slot_growth(r))), 2)
            for r in rules
        }
    return out


__all__ = [
    "SizingContext", "SizingParams", "available_sizing_rules",
    "compare_sizing", "entry_budget_for", "entry_opens_no_shares",
    "sizer", "sizing_allows_slot_growth",
]
