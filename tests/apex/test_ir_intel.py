"""IR/newsroom source registry + crawler."""
from __future__ import annotations

import os
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import pytest  # noqa: E402
from sqlalchemy import delete  # noqa: E402

from apex.db import SessionLocal, init_db  # noqa: E402
from apex.intelligence import ir  # noqa: E402
from apex.models import IrSource, NewsItem, SourceTier  # noqa: E402


@pytest.fixture(autouse=True)
def _db():
    init_db()
    with SessionLocal() as s:
        s.execute(delete(NewsItem).where(NewsItem.feed.like("ir:%")))
        s.query(IrSource).delete()
        s.commit()
    yield


HTML = """
<html><body>
 <a href="/about">About Us</a>
 <a href="/media/press-releases/q3-results">Q3 Results Press Release</a>
 <a href="https://other-site.com/news/evil">External News</a>
 <a href="/investor/newsroom/new-order-win-500cr">New order win worth 500 crore</a>
 <a href="/css/site.css">style</a>
 <a href="/media/press-releases/q3-results">dup link</a>
</body></html>
"""

RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel>
<item><title>Company declares dividend</title>
<link>https://co.example.com/pr/dividend</link>
<pubDate>Fri, 04 Dec 2026 10:00:00 GMT</pubDate>
<description>Board recommends dividend</description></item>
</channel></rss>"""


def test_extract_article_links_filters():
    links = ir.extract_article_links(HTML, "https://co.example.com/ir")
    urls = [l["link"] for l in links]
    assert "https://co.example.com/media/press-releases/q3-results" in urls
    assert "https://co.example.com/investor/newsroom/new-order-win-500cr" \
        in urls
    # external, asset, short-anchor and duplicate links excluded
    assert not any("other-site.com" in u for u in urls)
    assert not any(u.endswith(".css") for u in urls)
    assert urls.count(
        "https://co.example.com/media/press-releases/q3-results") == 1


def test_register_and_list_sources():
    r = ir.register_source("TST", "https://co.example.com/ir",
                           market="IN", kind="html")
    assert r["kind"] == "html" and r["enabled"] is True
    # idempotent re-register keeps one row
    ir.register_source("TST", "https://co.example.com/ir", market="IN")
    rows = ir.list_sources(market="IN")
    assert len(rows) == 1 and rows[0]["symbol"] == "TST"
    assert ir.set_enabled(r["source_id"], False) is True
    assert ir.list_sources(market="IN", enabled_only=True) == []


def test_crawl_html_source_inserts_company_tier(monkeypatch):
    ir.register_source("TST", "https://co.example.com/ir",
                       market="IN", name="Test Co IR")
    monkeypatch.setattr(ir, "_fetch", lambda url: HTML)
    out = ir.crawl_sources(market="IN")
    assert out["n_sources"] == 1 and out["new"] >= 2
    with SessionLocal() as s:
        items = s.query(NewsItem).filter(
            NewsItem.feed == "ir:TST").all()
        assert items
        assert all(i.source_tier == SourceTier.COMPANY_STATEMENT
                   for i in items)
        assert all(i.publisher == "Test Co IR" for i in items)
    # second crawl dedupes — no new items
    out2 = ir.crawl_sources(market="IN")
    assert out2["new"] == 0 and out2["dup"] >= 2


def test_crawl_rss_source(monkeypatch):
    ir.register_source("RSSCO", "https://co.example.com/feed.xml",
                       market="IN", kind="rss")
    monkeypatch.setattr(ir, "_fetch", lambda url: RSS)
    out = ir.crawl_sources(market="IN")
    assert out["new"] == 1
    with SessionLocal() as s:
        item = s.query(NewsItem).filter(
            NewsItem.feed == "ir:RSSCO").one()
        assert item.title == "Company declares dividend"
        assert item.source_tier == SourceTier.COMPANY_STATEMENT


def test_crawl_source_error_isolated(monkeypatch):
    ir.register_source("BAD", "https://co.example.com/ir", market="IN")

    def boom(url):
        raise RuntimeError("connection refused")
    monkeypatch.setattr(ir, "_fetch", boom)
    out = ir.crawl_sources(market="IN")
    assert out["errors"] == 1 and out["new"] == 0
    rows = ir.list_sources()
    assert rows[0]["last_status"] == "error"
    assert "connection refused" in rows[0]["last_error"]


def test_ir_cli_group():
    """`apex ir` CLI mirrors the API registry surface."""
    import json

    from click.testing import CliRunner

    from apex.cli import cli

    runner = CliRunner()
    r = runner.invoke(cli, ["ir", "add", "CLICO", "https://co.example.com/ir",
                            "-m", "IN", "--name", "Cli Co"])
    assert r.exit_code == 0, r.output
    sid = json.loads(r.output)["source_id"]

    r = runner.invoke(cli, ["ir", "list", "-m", "IN"])
    assert r.exit_code == 0, r.output
    assert any(row["symbol"] == "CLICO" for row in json.loads(r.output))

    r = runner.invoke(cli, ["ir", "toggle", sid, "--off"])
    assert r.exit_code == 0 and r.output.strip() == "ok"
    r = runner.invoke(cli, ["ir", "list", "-m", "IN"])
    assert not any(row["symbol"] == "CLICO"
                   for row in json.loads(r.output))
    r = runner.invoke(cli, ["ir", "toggle", sid])
    assert r.exit_code == 0
