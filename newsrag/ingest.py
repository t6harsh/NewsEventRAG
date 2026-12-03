"""Ingestion pipeline: Article -> store -> understand -> embed -> link into events."""
from __future__ import annotations

import logging
from collections.abc import Iterable

from .db import DB
from .embeddings import Embedder
from .extract import analyze
from .linking import Linker
from .models import Article
from .text import chunk_article

log = logging.getLogger("newsrag.ingest")


def ingest(db: DB, embedder: Embedder, articles: Iterable[Article], progress=print) -> dict:
    stored = db.get_meta("embedder")
    if stored and stored != embedder.name:
        raise RuntimeError(
            f"Database was built with embedder '{stored}' but '{embedder.name}' is active. "
            "Run `python -m newsrag reset` and ingest again (or set NEWSRAG_MODE to match).")
    db.set_meta("embedder", embedder.name)

    # chronological order matters: events grow forward in time
    new = sorted((a for a in articles if not db.has_article(a.article_id)),
                 key=lambda a: (a.publication_date, a.article_id))
    if not new:
        return {"ingested": 0, "links": []}

    linker = Linker(db)
    links = []
    for i, art in enumerate(new, 1):
        db.insert_article(art)
        analysis, extractor = analyze(art)
        chunks = chunk_article(art.headline, art.article_text)
        lead = f"{art.headline}. {art.subheadline or ''} {' '.join(art.article_text.split()[:120])}"
        vecs = embedder.embed_documents([lead] + chunks)
        db.save_analysis(art.article_id, analysis, extractor, vecs[0])
        db.insert_chunks(art.article_id, chunks, vecs[1:])
        result = linker.link_article(art, analysis, vecs[0])
        db.commit()
        links.append(result)
        progress(f"[{i}/{len(new)}] {art.article_id}: {result['action']} -> {result.get('event_id')}"
                 + (f" (of {result['of']})" if result.get("of") else ""))

    progress("Writing event summaries and relations...")
    linker.refresh_event_summaries()
    relations = linker.relate_events()
    return {"ingested": len(new), "links": links, "relations": relations}
