"""Magic Formula universe runner — bounded, honest.

Greenblatt's screen needs two numbers per name:
- ``ROC`` = EBIT / invested capital (book: working capital + net PP&E)
- ``EY``  = EBIT / enterprise value (EV = mcap + debt − cash)

Data comes from yfinance per symbol: ``info`` (market cap, debt, cash),
``financials`` (annual operating income), ``balance_sheet`` (assets,
liabilities, PP&E). Labels vary by market/era — every lookup tries an
ordered candidate list and reports which labels matched, so coverage is
auditable rather than silently zero.

Scope honesty:
- ``universe`` is caller-supplied (default: symbols with stored prices).
  No survivorship-free universe exists in APEX yet — results are a screen,
  not a backtest. PIT fundamentals panel is accrual-based (see pit_panel).
- ``--limit`` bounds runtime: each symbol costs ~3 yfinance calls.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from apex.analysis.screens import magic_formula_rank

_EBIT_LABELS = (
    "Operating Income", "Total Operating Income As Reported", "EBIT",
    "Operating Profit",
)
_TA_LABELS = ("Total Assets", "Total Assets As Reported")
_CL_LABELS = ("Current Liabilities", "Total Current Liabilities")
_PPE_LABELS = ("Net PPE", "Property Plant And Equipment Net",
               "Machinery Furniture Equipment Net")
_CA_LABELS = ("Current Assets", "Total Current Assets")


def _f(v: Any) -> float | None:
    try:
        if v is None:
            return None
        f = float(v)
        return f if f == f and abs(f) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _first_row(df: pd.DataFrame | None,
               labels: tuple[str, ...]) -> tuple[float | None, str | None]:
    """Latest annual value for the first matching row label."""
    if df is None or df.empty:
        return None, None
    idx = df.index
    for lab in labels:
        if lab in idx:
            vals = pd.to_numeric(df.loc[lab], errors="coerce").dropna()
            if not vals.empty:
                return float(vals.iloc[0]), lab
    return None, None


def fundamentals_for_symbol(yf_symbol: str) -> dict[str, Any]:
    """Fetch the raw inputs Magic Formula needs for one symbol.

    Returns ``{symbol, ebit, invested_capital, enterprise_value, ...}``
    with ``None`` for anything unavailable — never fabricated.
    """
    import yfinance as yf

    t = yf.Ticker(yf_symbol)
    info = t.info or {}
    out: dict[str, Any] = {"symbol": yf_symbol, "source": "yfinance"}

    mcap = _f(info.get("marketCap"))
    debt = _f(info.get("totalDebt")) or 0.0
    cash = _f(info.get("totalCash")) or 0.0
    ev_raw = (mcap + debt - cash) if mcap else None
    out.update({"market_cap": mcap, "total_debt": _f(info.get("totalDebt")),
                "total_cash": _f(info.get("totalCash")),
                "enterprise_value": ev_raw})

    try:
        fin = t.financials
    except Exception:  # noqa: BLE001
        fin = None
    ebit, ebit_label = _first_row(fin, _EBIT_LABELS)
    out["ebit"] = ebit
    out["ebit_label"] = ebit_label

    try:
        bs = t.balance_sheet
    except Exception:  # noqa: BLE001
        bs = None
    ta, _ = _first_row(bs, _TA_LABELS)
    cl, _ = _first_row(bs, _CL_LABELS)
    ppe, _ = _first_row(bs, _PPE_LABELS)
    ca, _ = _first_row(bs, _CA_LABELS)

    # Greenblatt invested capital = working capital + net PP&E.
    # working capital = current assets − current liabilities.
    ic_book = None
    ic_basis = None
    if ca is not None and cl is not None:
        ic_book = (ca - cl) + (ppe or 0.0)
        ic_basis = "current_assets - current_liabilities + net_ppe"
    elif ta is not None and cl is not None:
        ic_book = ta - cl
        ic_basis = "total_assets - current_liabilities (approx)"
    out["invested_capital"] = ic_book
    out["invested_capital_basis"] = ic_basis

    # Sign sanity: ROC = EBIT/IC and EY = EBIT/EV are meaningless (and can
    # flip sign) when a denominator is non-positive — e.g. cash > mcap+debt
    # gives EV<0, and negative EBIT over negative IC yields a *positive*
    # ROC. Null the denominators so magic_formula_rank skips the name and
    # the reason is auditable.
    invalid = []
    if ev_raw is not None and ev_raw <= 0:
        out["enterprise_value"] = None
        invalid.append("enterprise_value<=0")
    if ic_book is not None and ic_book <= 0:
        out["invested_capital"] = None
        invalid.append("invested_capital<=0")
    if invalid:
        out["invalid_reasons"] = invalid
    return out


def screen_universe(
    symbols: list[str],
    *,
    market: str = "US",
    top_frac: float = 0.2,
    progress: bool = False,
) -> dict[str, Any]:
    """Run the Magic Formula screen over ``symbols`` (yfinance tickers).

    ``market`` only affects nothing here — symbols are already yf form
    (``.NS`` suffix for India); kept for output labelling.
    """
    yf_suffix = ".NS" if market.upper() == "IN" else ""
    candidates = []
    errors = []
    matched_labels = {"ebit": set(), "ic": set()}
    for i, sym in enumerate(symbols):
        yf_sym = sym if "." in sym else sym + yf_suffix
        try:
            f = fundamentals_for_symbol(yf_sym)
        except Exception as exc:  # noqa: BLE001
            errors.append({"symbol": yf_sym, "error": str(exc)[:160]})
            continue
        if f.get("ebit_label"):
            matched_labels["ebit"].add(f["ebit_label"])
        if f.get("invested_capital_basis"):
            matched_labels["ic"].add(f["invested_capital_basis"])
        candidates.append(f)
        if progress and (i + 1) % 10 == 0:
            print(f"  … {i + 1}/{len(symbols)}")

    result = magic_formula_rank(candidates, top_frac=top_frac)
    # auditable skip reasons: which required input each candidate lacked
    skip_reasons: dict[str, int] = {}
    for c in candidates:
        missing = [k for k in ("ebit", "invested_capital",
                               "enterprise_value") if c.get(k) is None]
        key = "+".join(missing) if missing else "rankable"
        skip_reasons[key] = skip_reasons.get(key, 0) + 1
    result.update({
        "market": market.upper(),
        "requested": len(symbols),
        "fetched": len(candidates) + len(errors),
        "errors": errors[:25],
        "n_errors": len(errors),
        "matched_labels": {k: sorted(v) for k, v in matched_labels.items()},
        "input_coverage": skip_reasons,
        "universe_source": "caller-supplied",
    })
    return result


__all__ = ["fundamentals_for_symbol", "screen_universe"]
