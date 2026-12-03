"""HTTP API + web UI.  Run: python -m newsrag serve   ->  http://127.0.0.1:8000  (API docs at /docs)"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import llm
from .answer import answer
from .config import settings
from .db import DB
from .embeddings import get_embedder
from .retrieval import Retriever

WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(title="NewsEventRAG", description="Event-centric temporal hybrid RAG over newspapers")
db = DB(settings.db_path)
retriever = Retriever(db, get_embedder())


def _event_public(ev: dict) -> dict:
    out = {k: v for k, v in ev.items() if k not in ("centroid", "entities", "summary_stale")}
    out["key_names"] = [e for e, _ in sorted(ev["entities"].items(), key=lambda x: -x[1])[:8]]
    out["article_count"] = len(db.event_article_ids(ev["event_id"]))
    out["development_count"] = len(db.developments(ev["event_id"]))
    out["newspapers"] = sorted({db.article(a).newspaper for a in db.event_article_ids(ev["event_id"])})
    return out


def _article_public(aid: str) -> dict:
    a = db.article(aid)
    link = db.link(aid) or {}
    an = db.analysis(aid) or {}
    return {
        **{k: v for k, v in a.to_dict().items() if k != "extra"},
        "event_id": link.get("event_id"),
        "development_id": link.get("development_id"),
        "duplicate_of": link.get("duplicate_of"),
        "happened": an.get("event_date") or a.event_date,
        "entities": an.get("entities", []),
        "citation": a.citation(),
        "event_title": (db.event(link["event_id"]) or {}).get("title") if link.get("event_id") else None,
    }


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=500)


@app.get("/api/stats")
def stats():
    dates = [r[0] for r in db.conn.execute("SELECT publication_date FROM articles ORDER BY publication_date")]
    return {
        "articles": len(dates),
        "events": len(db.events()),
        "newspapers": [r[0] for r in db.conn.execute("SELECT DISTINCT newspaper FROM articles ORDER BY 1")],
        "duplicates": db.conn.execute("SELECT COUNT(*) FROM article_links WHERE duplicate_of IS NOT NULL").fetchone()[0],
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
        "mode": "gemini" if llm.available() else "offline",
        "answer_model": settings.answer_model if llm.available() else None,
        "embedder": db.get_meta("embedder"),
    }


@app.post("/api/ask")
def ask(req: Ask):
    result = retriever.retrieve(req.question)
    return {
        "answer": answer(result),
        "plan": result.plan.__dict__,
        "events": [_event_public(e) for e in result.events],
        "sources": [
            {"id": f"S{i}", "article_id": e.article.article_id, "newspaper": e.article.newspaper,
             "publication_date": e.article.publication_date, "happened": e.happened,
             "page": e.article.page_number, "headline": e.article.headline, "event_id": e.event_id,
             "development": e.development_seq, "also_printed_in": e.duplicates}
            for i, e in enumerate(result.evidence, 1)
        ],
    }


@app.get("/api/events")
def events():
    rels = db.relations()
    return [_event_public(e) | {"relations": [r for r in rels if e["event_id"] in (r["src_event"], r["dst_event"])]}
            for e in sorted(db.events(), key=lambda e: e["last_date"], reverse=True)]


@app.get("/api/events/{event_id}")
def event(event_id: str):
    ev = db.event(event_id)
    if not ev:
        raise HTTPException(404, "unknown event")
    links = db.links()
    timeline = []
    for dev in db.developments(event_id):
        aids = [a for a in db.event_article_ids(event_id) if links[a]["development_id"] == dev["development_id"]]
        timeline.append({**dev, "articles": [_article_public(a) for a in aids]})
    related = []
    for r in db.relations(event_id):
        other = r["dst_event"] if r["src_event"] == event_id else r["src_event"]
        oe = db.event(other)
        related.append({**r, "other_event": other, "other_title": oe["title"] if oe else other})
    return {**_event_public(ev), "timeline": timeline, "related": related}


@app.get("/api/articles/{article_id}")
def article(article_id: str):
    if not db.has_article(article_id):
        raise HTTPException(404, "unknown article")
    return _article_public(article_id)


# --- web UI (single page; the hash router lives in app.js) ---------------------------------
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB_DIR / "index.html")
