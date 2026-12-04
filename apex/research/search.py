"""Keyword retrieval over the APEX knowledge base.

Honest scope: this is *lexical* search, not embeddings/RAG. It scores
documents by token overlap (with light IDF weighting over the corpus) so
queries like "magic formula" or "deflated sharpe" surface the right
resources, filings, and news items. No vector store, no LLM in the loop —
deterministic and inspectable.

Sources searched:
- ``resources``  — the methodology registry (RESOURCES entries)
- ``documents``  — stored filings/filings metadata (title+url+kind)
- ``news``       — NewsItem titles/content (requires DB session)
- ``code``       — module/function names? No — kept to text corpora.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "is",
    "are", "what", "how", "does", "do", "i", "me", "my", "we", "you",
    "it", "its", "this", "that", "with", "as", "at", "by", "be", "can",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _score(query_tokens: list[str], doc_tokens: Counter,
           idf: dict[str, float]) -> float:
    """Sum of query-token IDF for tokens present, plus a coverage bonus."""
    if not doc_tokens:
        return 0.0
    score = 0.0
    hits = 0
    for qt in query_tokens:
        if qt in doc_tokens:
            hits += 1
            score += idf.get(qt, 1.0) * (1.0 + math.log1p(doc_tokens[qt]))
    if hits == 0:
        return 0.0
    coverage = hits / len(query_tokens)
    return score * (0.5 + 0.5 * coverage)


def _corpus_idf(docs_tokens: list[Counter]) -> dict[str, float]:
    n = max(len(docs_tokens), 1)
    df: Counter = Counter()
    for toks in docs_tokens:
        for t in toks:
            df[t] += 1
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def search_resources(query: str, *, limit: int = 8) -> list[dict[str, Any]]:
    """Search the methodology registry (no DB needed)."""
    from apex.research import resources as res_mod

    qtoks = tokenize(query)
    docs = []
    for r in res_mod.RESOURCES:
        text = " ".join([
            r.get("title", ""), r.get("author", ""),
            " ".join(r.get("concepts", [])),
            r.get("methodology", ""), r.get("module", ""),
            r.get("status", ""),
        ])
        docs.append((r, Counter(tokenize(text))))
    idf = _corpus_idf([d[1] for d in docs])
    scored = [(_score(qtoks, toks, idf), r) for r, toks in docs]
    scored = [(s, r) for s, r in scored if s > 0]
    scored.sort(key=lambda x: -x[0])
    out = []
    for s, r in scored[:limit]:
        out.append({
            "score": round(s, 3), "id": r["id"], "title": r["title"],
            "author": r.get("author"), "status": r.get("status"),
            "module": r.get("module"),
            "concepts": r.get("concepts", []),
            "snippet": r.get("methodology", "")[:240],
        })
    return out


def search_documents_and_news(
    query: str,
    *,
    session: Any = None,
    limit_per_source: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Search stored documents + news items. ``session`` defaults to a
    fresh SessionLocal — pass one for tests."""
    qtoks = tokenize(query)
    if not qtoks:
        return {"documents": [], "news": []}

    if session is None:
        from apex.db import SessionLocal
        with SessionLocal() as s:
            return _search_db(qtoks, s, limit_per_source)
    return _search_db(qtoks, session, limit_per_source)


def _search_db(qtoks: list[str], session: Any,
               limit: int) -> dict[str, list[dict[str, Any]]]:
    from sqlalchemy import select

    from apex.models import Document, NewsItem

    docs = session.execute(
        select(Document).order_by(Document.retrieved_at.desc()).limit(5000)
    ).scalars().all()
    doc_tokens = [
        Counter(tokenize(" ".join([
            d.title or "", d.kind or "", d.source or "", d.url or "",
        ])))
        for d in docs
    ]
    idf = _corpus_idf(doc_tokens)
    scored_docs = sorted(
        ((_score(qtoks, t, idf), d) for d, t in zip(docs, doc_tokens)),
        key=lambda x: -x[0])
    out_docs = [
        {"score": round(s, 3), "doc_id": d.doc_id, "title": d.title,
         "kind": d.kind, "source": d.source, "url": d.url,
         "published_at": d.published_at.isoformat()
         if d.published_at else None}
        for s, d in scored_docs if s > 0
    ][:limit]

    news = session.execute(
        select(NewsItem).order_by(NewsItem.published_at.desc()).limit(5000)
    ).scalars().all()
    news_tokens = [
        Counter(tokenize(" ".join([
            n.title or "", n.content or "", n.publisher or "",
        ])))
        for n in news
    ]
    idf_n = _corpus_idf(news_tokens)
    scored_news = sorted(
        ((_score(qtoks, t, idf_n), n) for n, t in zip(news, news_tokens)),
        key=lambda x: -x[0])
    out_news = [
        {"score": round(s, 3), "item_id": n.item_id, "title": n.title,
         "publisher": n.publisher, "feed": n.feed,
         "published_at": n.published_at.isoformat()
         if n.published_at else None,
         "snippet": (n.content or "")[:240]}
        for s, n in scored_news if s > 0
    ][:limit]

    return {"documents": out_docs, "news": out_news}


def search(query: str, *, session: Any = None,
           limit: int = 8) -> dict[str, Any]:
    """Unified keyword search across resources + documents + news."""
    return {
        "query": query,
        "resources": search_resources(query, limit=limit),
        **search_documents_and_news(query, session=session,
                                    limit_per_source=limit),
    }


__all__ = ["search", "search_resources", "search_documents_and_news",
           "tokenize"]
