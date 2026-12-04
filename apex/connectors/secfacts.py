"""SEC XBRL companyfacts → point-in-time FundamentalSnapshot rows.

This is the fiscal-period PIT fundamentals path the audit flagged as
the gap: every fact carries its own ``filed`` date, so a snapshot is
knowable only after SEC accepted the filing — true PIT, not
retrieval-time PIT.

Design:
- ``extract_periods`` is a PURE function over the companyfacts JSON —
  fully unit-testable offline.
- ``snapshot_cik`` fetches (with a disk cache — files are ~4MB), parses,
  and upserts ``FundamentalSnapshot`` rows keyed
  ``(security_id, period_end, metric_set)`` where metric_set encodes
  the fiscal period kind (``sec_xbrl_fy`` / ``sec_xbrl_q1``…).
- ``filed_at`` = the LATEST ``filed`` among contributing facts —
  conservative: the row is knowable only when all components were
  public. Documented limitation vs per-metric availability.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

from apex.config import SETTINGS
from apex.logging import get_logger

log = get_logger("apex.connectors.secfacts")

# concept → (preferred unit, kind) — kind 'flow' (duration) or 'stock'
# (instant). First matching concept wins; revenue has a fallback for
# post-ASC-606 filers.
CONCEPTS: dict[str, tuple[str, str]] = {
    "revenue": ("Revenues", "flow"),
    "revenue_606": ("RevenueFromContractWithCustomerExcludingAssessedTax",
                    "flow"),
    "net_income": ("NetIncomeLoss", "flow"),
    "operating_income": ("OperatingIncomeLoss", "flow"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",
                            "flow"),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment", "flow"),
    "eps_diluted": ("EarningsPerShareDiluted", "flow"),
    "assets": ("Assets", "stock"),
    "liabilities": ("Liabilities", "stock"),
    "equity": ("StockholdersEquity", "stock"),
    "cash": ("CashAndCashEquivalentsAtCarryingValue", "stock"),
    "long_term_debt": ("LongTermDebt", "stock"),
}
_UNIT_PREF = {"flow": ("USD", "shares"), "stock": ("USD",)}
_CACHE = SETTINGS.data_dir / "sec_facts"


def _cache_path(cik: str) -> Path:
    return _CACHE / f"CIK{str(cik).zfill(10)}.json"


def _entries(facts: dict, concept: str, kind: str) -> list[dict]:
    """All unit-variants' fact entries for one concept."""
    node = ((facts.get("facts", {}).get("us-gaap", {}) or {})
            .get(concept) or {})
    units = node.get("units", {}) or {}
    prefs = _UNIT_PREF[kind]
    out: list[dict] = []
    for unit in prefs:
        for e in units.get(unit, []) or []:
            if isinstance(e, dict) and "val" in e and "end" in e:
                out.append(e)
    # shares-unit EPS lives under 'USD/shares'
    if not out and concept == "EarningsPerShareDiluted":
        for e in units.get("USD/shares", []) or []:
            if isinstance(e, dict) and "val" in e and "end" in e:
                out.append(e)
    return out


def _latest_per_period(entries: list[dict]) -> dict[tuple, dict]:
    """(end, fp) → entry with the latest ``filed`` (PIT-correct pick)."""
    best: dict[tuple, dict] = {}
    for e in entries:
        key = (e.get("end"), e.get("fp") or "")
        filed = e.get("filed") or ""
        cur = best.get(key)
        if cur is None or filed > (cur.get("filed") or ""):
            best[key] = e
    return best


def extract_periods(facts: dict) -> list[dict[str, Any]]:
    """companyfacts JSON → per-period metric rows with filed dates.

    Returns rows: {period_end, fy, fp, filed_at, metrics{...}} sorted by
    period_end. Only FY and quarterly (Q1-Q4) frames are kept — YTD
    durations are excluded to avoid double counting.
    """
    # collect candidate entries per metric
    per_metric: dict[str, dict[tuple, dict]] = {}
    filed_max: dict[tuple, str] = {}
    period_meta: dict[tuple, dict] = {}

    for metric, (concept, kind) in CONCEPTS.items():
        if metric == "revenue":
            # Two revenue tags coexist: legacy 'Revenues' (pre-ASC-606
            # filers) and 'RevenueFromContractWithCustomer…' (new). Merge
            # both per-period; where they overlap prefer the concept
            # covering the NEWEST period (recent filers' canonical tag).
            merged: dict[tuple, dict] = {}
            cover: dict[str, str] = {}
            for cname in (concept, CONCEPTS["revenue_606"][0]):
                ents = _entries(facts, cname, "flow")
                if not ents:
                    continue
                p = _latest_per_period(ents)
                latest_end = max(e.get("end") or "" for e in ents)
                cover[cname] = latest_end
                for k, v in p.items():
                    merged.setdefault(k, {})[cname] = v
            if cover:
                primary = max(cover, key=cover.get)  # newest coverage
                picked = {}
                for k, variants in merged.items():
                    e = variants.get(primary) or next(
                        iter(variants.values()))
                    picked[k] = e
            else:
                picked = {}
        else:
            picked = _latest_per_period(_entries(facts, concept, kind))
        for key, e in picked.items():
            end, fp = key
            if not fp or not (fp == "FY" or fp.startswith("Q")):
                continue
            per_metric.setdefault(metric, {})[key] = e
            filed_max[key] = max(filed_max.get(key, ""),
                                 e.get("filed") or "")
            period_meta.setdefault(key, {
                "fy": e.get("fy"), "fp": fp,
                "form": e.get("form"), "accn": e.get("accn"),
            })

    rows: list[dict[str, Any]] = []
    all_keys = set()
    for m in per_metric.values():
        all_keys.update(m.keys())
    for key in sorted(all_keys, key=lambda k: (k[0] or "", k[1])):
        end, fp = key
        try:
            pend = date.fromisoformat(end)
        except (TypeError, ValueError):
            continue
        metrics = {}
        for metric, mp in per_metric.items():
            e = mp.get(key)
            if e is not None and e.get("val") is not None:
                metrics[metric] = float(e["val"])
        if not metrics:
            continue
        filed = filed_max.get(key) or ""
        try:
            filed_at = datetime.fromisoformat(filed) if filed else None
        except ValueError:
            filed_at = None
        rows.append({
            "period_end": pend,
            "fy": period_meta[key].get("fy"),
            "fp": fp,
            "filed_at": filed_at,
            "form": period_meta[key].get("form"),
            "accn": period_meta[key].get("accn"),
            "metric_set": f"sec_xbrl_{fp.lower()}",
            "metrics": metrics,
        })
    return rows


def snapshot_cik(session, security, *, fetch: bool = True) -> dict[str, Any]:
    """Fetch + parse companyfacts for one Security; upsert snapshots.

    Uses ``provider_refs['cik']``; falls back to fetching the EDGAR
    ticker map. Idempotent via the (security, period_end, metric_set)
    unique constraint — restated facts only replace when ``filed`` is
    newer (handled by keeping latest-filed per period at parse time;
    rows are upserted unconditionally since parse already picked the
    latest public version).
    """
    from sqlalchemy import select

    from apex.connectors.altdata import edgar_company_facts
    from apex.models import FundamentalSnapshot

    refs = security.provider_refs or {}
    cik = refs.get("cik")
    if not cik and fetch:
        from apex.connectors import us as us_conn
        try:
            res = us_conn.edgar_company_tickers()
            for row in (res.data or []):
                if str(row.get("ticker", "")).upper() == \
                        security.symbol.upper():
                    cik = row.get("cik")
                    break
        except Exception:  # noqa: BLE001
            cik = None
    if not cik:
        return {"error": f"no CIK for {security.symbol}"}

    cik10 = str(cik).zfill(10)
    cache = _cache_path(cik10)
    facts = None
    if cache.exists():
        try:
            facts = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            facts = None
    if facts is None:
        if not fetch:
            return {"error": "no cache and fetch disabled"}
        res = edgar_company_facts(cik10)
        if not res.ok:
            return {"error": res.error}
        facts = res.data
        try:
            _CACHE.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(facts), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    rows = extract_periods(facts)
    n_new = 0
    for r in rows:
        existing = session.execute(select(FundamentalSnapshot).where(
            FundamentalSnapshot.security_id == security.security_id,
            FundamentalSnapshot.period_end == r["period_end"],
            FundamentalSnapshot.metric_set == r["metric_set"],
        )).scalar_one_or_none()
        if existing is not None:
            # only overwrite when the new filing is newer (restatement)
            if r["filed_at"] and existing.filed_at and \
                    r["filed_at"] <= existing.filed_at:
                continue
            existing.metrics = r["metrics"]
            existing.filed_at = r["filed_at"] or existing.filed_at
            existing.source = "sec.companyfacts"
            continue
        session.add(FundamentalSnapshot(
            security_id=security.security_id,
            period_end=r["period_end"],
            filed_at=r["filed_at"],
            metric_set=r["metric_set"],
            metrics=r["metrics"],
            source="sec.companyfacts",
        ))
        n_new += 1
    session.flush()
    return {"cik": cik10, "periods": len(rows), "upserted": n_new,
            "symbol": security.symbol}


__all__ = ["CONCEPTS", "extract_periods", "snapshot_cik"]
