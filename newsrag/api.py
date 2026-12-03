"""Minimal HTTP API.  Run: python -m newsrag serve   (docs at http://127.0.0.1:8000/docs)"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .answer import answer
from .config import settings
from .db import DB
from .embeddings import get_embedder
from .retrieval import Retriever

app = FastAPI(title="NewsEventRAG")
db = DB(settings.db_path)
retriever = Retriever(db, get_embedder())


class Ask(BaseModel):
    question: str


@app.post("/ask")
def ask(req: Ask):
    result = retriever.retrieve(req.question)
    return {
        "answer": answer(result),
        "plan": result.plan.__dict__,
        "events": [{k: v for k, v in e.items() if k != "centroid"} for e in result.events],
        "sources": [
            {"id": f"S{i}", "article_id": e.article.article_id, "newspaper": e.article.newspaper,
             "publication_date": e.article.publication_date, "page": e.article.page_number,
             "headline": e.article.headline, "event_id": e.event_id, "development": e.development_seq,
             "also_printed_in": e.duplicates}
            for i, e in enumerate(result.evidence, 1)
        ],
    }


@app.get("/events")
def events():
    return [{k: v for k, v in e.items() if k != "centroid"} | {"relations": db.relations(e["event_id"])}
            for e in db.events()]


@app.get("/events/{event_id}")
def event(event_id: str):
    ev = db.event(event_id)
    if not ev:
        raise HTTPException(404, "unknown event")
    links = db.links()
    timeline = []
    for dev in db.developments(event_id):
        arts = [db.article(a) for a in db.event_article_ids(event_id) if links[a]["development_id"] == dev["development_id"]]
        timeline.append({**dev, "articles": [{"article_id": a.article_id, "citation": a.citation(), "headline": a.headline,
                                               "duplicate_of": links[a.article_id]["duplicate_of"]} for a in arts]})
    return {**{k: v for k, v in ev.items() if k != "centroid"}, "timeline": timeline}
