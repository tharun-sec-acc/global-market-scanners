"""NSE ownership & dealing disclosures — shareholding pattern, bulk/
block deals, FII/DII flows, company identity.

Primary path is ``nsepython`` (maintained OSS wrapper that performs
NSE's cookie handshake). Every function returns a ProviderResult —
failures are honest errors, never fabricated rows.

Reporting-delay contract (directive): shareholding patterns are
QUARTERLY reported holdings, bulk/block deals are same-day disclosures,
FII/DII flows are daily aggregates (market-level, not per-symbol).
Nothing here is a real-time portfolio feed.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from apex.connectors.base import ProviderResult
from apex.connectors.india import _optional_import, _utcnow


def _ns():
    return _optional_import("nsepython")


def _df_records(df: pd.DataFrame, limit: int | None = None
                ) -> list[dict[str, Any]]:
    if df is None or getattr(df, "empty", True):
        return []
    recs = df.to_dict("records")
    return recs[:limit] if limit else recs


def shareholding_pattern(symbol: str) -> ProviderResult:
    """Quarterly shareholding pattern for one NSE symbol.

    nsepython returns promoter/public/employee-trust percentages per
    quarter-end. FII/DII/pledge detail lives in the XBRL filing itself —
    those fields stay None rather than being invented.
    """
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        df = ns.share_holding(symbol.upper())
        rows = []
        for r in _df_records(df):
            def pct(*keys):
                for k in keys:
                    if k in r and r[k] not in (None, "", "-"):
                        try:
                            return float(str(r[k]).replace("%", ""))
                        except (TypeError, ValueError):
                            return None
                return None
            rows.append({
                "symbol": symbol.upper(),
                "quarter_end": str(r.get("date", "")),
                "promoter": pct("Promoter & Promoter Group",
                                "promoter", "Promoter"),
                "public": pct("Public Shares held by Employee Trusts",
                              "public", "Public"),
                "employee_trust": pct("Total"),
                "raw": {str(k): str(v) for k, v in r.items()},
            })
        return ProviderResult(ok=True, source="nsepython.share_holding",
                              data=rows, retrieved_at=_utcnow(),
                              meta={"count": len(rows)})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.share_holding",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def bulk_deals(limit: int = 500) -> ProviderResult:
    """Latest-session bulk deals (market-wide)."""
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        df = ns.get_bulkdeals()
        rows = _df_records(df, limit)
        for r in rows:
            r["_kind"] = "bulk"
        return ProviderResult(ok=True, source="nsepython.bulk_deals",
                              data=rows, retrieved_at=_utcnow(),
                              meta={"count": len(rows)})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.bulk_deals",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def block_deals(limit: int = 500) -> ProviderResult:
    """Latest-session block deals (market-wide)."""
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        df = ns.get_blockdeals()
        rows = _df_records(df, limit)
        for r in rows:
            r["_kind"] = "block"
        return ProviderResult(ok=True, source="nsepython.block_deals",
                              data=rows, retrieved_at=_utcnow(),
                              meta={"count": len(rows)})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.block_deals",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def fiidii_flows() -> ProviderResult:
    """Latest daily FII/DII net cash flows (market-level aggregates)."""
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        df = ns.nse_fiidii()
        return ProviderResult(ok=True, source="nsepython.fiidii",
                              data=_df_records(df), retrieved_at=_utcnow())
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.fiidii",
                              error=str(exc)[:200], retrieved_at=_utcnow())


def company_info(symbol: str) -> ProviderResult:
    """NSE company identity: ISIN, industry, series, listing status."""
    ns = _ns()
    if ns is None:
        return ProviderResult(ok=False, source="nsepython",
                              error="nsepython not installed",
                              retrieved_at=_utcnow())
    try:
        info = ns.nse_eq(symbol.upper())
        if not isinstance(info, dict):
            return ProviderResult(ok=False,
                                  source="nsepython.nse_eq",
                                  error="unexpected response",
                                  retrieved_at=_utcnow())
        meta = info.get("metadata") or {}
        inf = info.get("info") or {}
        return ProviderResult(
            ok=True, source="nsepython.nse_eq",
            data={
                "symbol": inf.get("symbol") or symbol.upper(),
                "isin": inf.get("isin"),
                "industry": inf.get("industry"),
                "series": inf.get("series"),
                "company_name": inf.get("companyName")
                or meta.get("companyName"),
                "identifier": meta.get("identifier"),
            }, retrieved_at=_utcnow())
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source="nsepython.nse_eq",
                              error=str(exc)[:200], retrieved_at=_utcnow())


__all__ = ["shareholding_pattern", "bulk_deals", "block_deals",
           "fiidii_flows", "company_info"]
