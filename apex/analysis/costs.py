"""Market-specific transaction-cost models — spec Part 42.

Flat ``cost_bps`` is a blunt instrument: Indian equity delivery costs
are dominated by STT (~0.1% per side on sell for delivery, plus stamp
duty on buy), while US retail equity costs are ~1-3 bps round-trip.
Using one number for both markets misstates results by ~10x.

This module returns a *breakdown* per market so the approximation is
visible, not hidden. Figures are 2024-25 retail schedules — they are
approximations and drift; ``as_of`` documents that.

India (equity delivery, per side on turnover):
  brokerage      flat ₹20/order (Zerodha-style discount broker)
  STT            0.1% on SELL only (delivery)
  exchange txn   ~0.00345% NSE / ~0.00375% BSE
  SEBI fee       ₹10 per crore = 0.0001%
  stamp duty     0.015% on BUY only
  GST            18% on (brokerage + exchange txn + SEBI)
  DP charge      ~₹15.93 per scrip per sell (depository) — flat, only
                 meaningful for small orders; reported separately.

US (retail equity, per side):
  commission     $0 at major brokers (modelled as 0)
  SEC fee        ~$27.80 per $1M sold = 0.278 bps on SELL notional
  FINRA TAF      $0.000166/share sell, capped $8.30 — negligible for
                 typical clips; modelled per-share when shares given.
"""
from __future__ import annotations

from typing import Any

AS_OF = "2024-25 schedules — approximations, verify before relying"

_INR_PER_ORDER_BROKERAGE = 20.0
_IN_STT_SELL = 0.001          # 0.1% sell-side delivery STT
_IN_STAMP_BUY = 0.00015       # 0.015% buy-side stamp duty
_IN_EXCH_TXN = 0.0000345      # ~0.00345% NSE
_IN_SEBI = 0.000001           # ₹10/cr ≈ 0.0001% — use 0.0001% = 1e-6? see below
_IN_GST = 0.18
_IN_DP_CHARGE = 15.93         # ₹ per scrip per sell (Zerodha DP)
_US_SEC_FEE = 27.80 / 1_000_000   # fraction of sell notional
_US_TAF_PER_SHARE = 0.000166
_US_TAF_CAP = 8.30


def cost_breakdown(
    market: str,
    *,
    price: float | None = None,
    shares: float | None = None,
    notional: float | None = None,
) -> dict[str, Any]:
    """Round-trip cost estimate for one buy+sell cycle.

    Provide ``notional`` (per-side turnover) or ``price``×``shares``.
    Returns component costs in currency units AND total bps on
    round-trip notional (2×side). ``market``: "IN"/"US" (aliases ok).
    """
    m = market.upper()
    if m in {"IN", "INDIA"}:
        m = "IN"
    elif m in {"US", "USA"}:
        m = "US"
    else:
        return {"error": f"unsupported market {market!r}"}
    if notional is None:
        if price is not None and shares is not None:
            notional = price * shares
        else:
            return {"error": "need notional or price+shares"}
    notional = float(notional)
    if notional <= 0:
        return {"error": "notional must be > 0"}

    if m == "IN":
        buy_side = (
            _INR_PER_ORDER_BROKERAGE
            + notional * _IN_STAMP_BUY
            + notional * _IN_EXCH_TXN
            + notional * 0.000001          # SEBI ₹10/cr
        )
        sell_side = (
            _INR_PER_ORDER_BROKERAGE
            + notional * _IN_STT_SELL
            + notional * _IN_EXCH_TXN
            + notional * 0.000001
            + _IN_DP_CHARGE                # per-scrip depository fee
        )
        # GST 18% on (brokerage + txn + sebi) — both sides
        gst_base = 2 * (_INR_PER_ORDER_BROKERAGE
                        + notional * _IN_EXCH_TXN
                        + notional * 0.000001)
        gst = gst_base * _IN_GST
        total = buy_side + sell_side + gst
        rt_notional = 2 * notional
        return {
            "market": "IN", "currency": "INR",
            "side_notional": round(notional, 2),
            "round_trip_cost": round(total, 2),
            "cost_bps_per_side_equiv": round(total / rt_notional * 1e4, 2),
            "breakdown": {
                "brokerage_2_orders": 2 * _INR_PER_ORDER_BROKERAGE,
                "stt_sell": round(notional * _IN_STT_SELL, 2),
                "stamp_duty_buy": round(notional * _IN_STAMP_BUY, 2),
                "exchange_txn_2": round(2 * notional * _IN_EXCH_TXN, 2),
                "sebi_2": round(2 * notional * 0.000001, 4),
                "gst": round(gst, 2),
                "dp_charge_sell": _IN_DP_CHARGE,
            },
            "notes": "delivery (CNC) assumed; intraday has different "
                     "STT (0.025% sell) and no DP charge",
            "as_of": AS_OF,
        }

    # US
    sell_side = notional * _US_SEC_FEE
    if shares is not None:
        taf = min(shares * _US_TAF_PER_SHARE, _US_TAF_CAP)
        sell_side += taf
    buy_side = 0.0  # commission-free retail assumed
    total = buy_side + sell_side
    rt_notional = 2 * notional
    return {
        "market": "US", "currency": "USD",
        "side_notional": round(notional, 2),
        "round_trip_cost": round(total, 4),
        "cost_bps_per_side_equiv": round(total / rt_notional * 1e4, 3),
        "breakdown": {
            "commission": 0.0,
            "sec_fee_sell": round(notional * _US_SEC_FEE, 4),
            "finra_taf_sell": (round(min(shares * _US_TAF_PER_SHARE,
                                          _US_TAF_CAP), 4)
                               if shares is not None else "per-share"),
        },
        "notes": "excludes bid-ask spread/slippage — those dominate "
                 "for small caps; add separately",
        "as_of": AS_OF,
    }


def cost_bps_for_backtest(
    market: str, *,
    typical_notional: float | None = None,
) -> float:
    """Round-trip-equivalent bps-per-side for `evaluate_rule`'s flat
    ``cost_bps`` parameter — i.e. total round-trip cost spread over
    both sides. Uses a default ₹1L / $10k clip when notional unknown.
    """
    if typical_notional is None:
        typical_notional = 100_000.0 if market.upper() in {"IN", "INDIA"} \
            else 10_000.0
    out = cost_breakdown(market, notional=typical_notional)
    if "error" in out:
        return 20.0  # safe fallback
    # cost_breakdown's cost_bps_per_side_equiv = total_cost/(2*notional)
    # — exactly the per-side fraction evaluate_rule's (1-cost)**2 needs
    return float(out["cost_bps_per_side_equiv"])
