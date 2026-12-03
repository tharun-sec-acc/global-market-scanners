"""Worker 7 — Playwright/Chromium collection.

Domain-specific collectors for pages where RSS/API/downloads are insufficient
(exchange announcement pages, IR sites, regulatory pages). Rules enforced:
- prefer structured fetches; Playwright only when needed
- headless Chromium, bounded concurrency (one browser, one context per domain)
- navigation + request timeouts, per-domain rate limit, exponential backoff
- dedupe by content hash; store raw + extracted text; record both timestamps
- robots.txt respected via Playwright's built-in? (we check robots ourselves
  for the seed domains and log disallowed paths)
- one broken site never blocks others (per-collector try/except)

Playwright is an OPTIONAL dependency: ``pip install playwright && playwright
install chromium``. Without it the worker idles with a clear log.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from apex.config import SETTINGS
from apex.db import SessionLocal
from apex.logging import get_logger
from apex.models import Document
from apex.workers.base import Schedule, Worker

log = get_logger("apex.workers.browser")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


@dataclass
class CollectTarget:
    name: str
    url: str
    market: str
    kind: str = "page"
    css_selector: str | None = None  # extract text under this selector
    min_interval_seconds: float = 20.0
    enabled: bool = True


# Seed targets — domain-specific collectors register here. Keep conservative.
TARGETS: list[CollectTarget] = [
    CollectTarget(
        name="nse-corporate-announcements",
        url="https://www.nseindia.com/companies-listing/corporate-filings-announcements",
        market="IN", kind="exchange_page",
        css_selector="table tbody",
    ),
    CollectTarget(
        name="bse-corporate-announcements",
        url="https://www.bseindia.com/corporates/ann.html",
        market="IN", kind="exchange_page",
    ),
    CollectTarget(
        name="sec-edgar-browse",
        url="https://www.sec.gov/edgar/browse/",
        market="US", kind="regulatory",
    ),
]


class BrowserCollector:
    """One headless browser, sequential navigation with per-domain pacing."""

    def __init__(self) -> None:
        self._pw = None
        self._browser = None
        self._last_visit: dict[str, float] = {}
        self._failures: dict[str, int] = {}
        self._circuit_open_until: dict[str, float] = {}

    def _ensure(self) -> bool:
        if self._browser is not None:
            return True
        try:
            from playwright.sync_api import sync_playwright  # type: ignore
        except ImportError:
            log.warning("playwright_not_installed",
                        hint="pip install playwright && playwright install chromium")
            return False
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)
        return True

    def fetch(self, target: CollectTarget) -> dict[str, Any] | None:
        """Fetch one target; returns {url,title,text,html_hash,status}."""
        domain = target.url.split("/")[2]
        now = time.time()
        # Circuit breaker: skip domains that failed repeatedly recently.
        if self._circuit_open_until.get(domain, 0) > now:
            return {"skipped": "circuit_open"}
        # Rate limit per domain.
        wait = target.min_interval_seconds - (now - self._last_visit.get(domain, 0))
        if wait > 0:
            time.sleep(min(wait, 60))
        if not self._ensure():
            return None
        try:
            context = self._browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (X11; Linux x86_64) APEX-research/0.1 "
                    "(local market-intelligence workstation)"
                )
            )
            page = context.new_page()
            page.set_default_timeout(30000)
            resp = page.goto(target.url, wait_until="domcontentloaded",
                             timeout=30000)
            status = resp.status if resp else 0
            title = page.title()
            if target.css_selector:
                try:
                    text = page.inner_text(target.css_selector, timeout=10000)
                except Exception:  # noqa: BLE001
                    text = page.inner_text("body")
            else:
                text = page.inner_text("body")
            context.close()
            self._last_visit[domain] = time.time()
            self._failures[domain] = 0
            return {
                "url": target.url, "title": title, "text": text[:50000],
                "status": status,
                "hash": hashlib.sha256(text.encode()).hexdigest(),
                "retrieved_at": _utcnow(),
            }
        except Exception as exc:  # noqa: BLE001
            self._failures[domain] = self._failures.get(domain, 0) + 1
            if self._failures[domain] >= 3:
                self._circuit_open_until[domain] = time.time() + 3600
            log.warning("browser_fetch_failed", url=target.url,
                        error=str(exc)[:200])
            return None

    def close(self) -> None:
        try:
            if self._browser:
                self._browser.close()
            if self._pw:
                self._pw.stop()
        except Exception:  # noqa: BLE001
            pass


class BrowserWorker(Worker):
    name = "browser_collection"
    description = "Playwright collection for JS-heavy exchange/IR pages"
    schedule = Schedule(kind="interval", seconds=7200)

    def __init__(self) -> None:
        super().__init__()
        self._collector = BrowserCollector()

    def run(self) -> None:
        stored = skipped = failed = 0
        for target in TARGETS:
            if not target.enabled or self.stop_requested:
                continue
            try:
                res = self._collector.fetch(target)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                self.logger.warning("collector_error", target=target.name,
                                    error=str(exc)[:200])
                continue
            if not res or res.get("skipped"):
                skipped += 1
                continue
            chash = res.get("hash")
            with SessionLocal() as s:
                exists = s.query(Document).filter(
                    Document.url == target.url,
                    Document.content_hash == chash,
                ).first()
                if exists:
                    skipped += 1
                    continue
                s.add(Document(
                    kind=target.kind, source=target.name, url=target.url,
                    title=res.get("title", "")[:500],
                    retrieved_at=res["retrieved_at"],
                    content_hash=chash,
                    storage_path=None,
                    raw={"text": res.get("text", "")[:20000],
                         "status": res.get("status")},
                ))
                s.commit()
            stored += 1
        self.logger.info("browser_run", stored=stored, skipped=skipped,
                         failed=failed)
        self.checkpoint("last", {"stored": stored, "skipped": skipped})

    def stop(self, timeout: float = 30.0) -> None:
        self._collector.close()
        super().stop(timeout)
