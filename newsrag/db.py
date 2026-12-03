"""SQLite storage for the three levels: articles, events (+ developments) and timelines.

SQLite keeps setup at zero for now; the tables map 1:1 onto PostgreSQL (and the
vector BLOB columns onto pgvector / Qdrant) when the corpus grows.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .models import Article

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- Level 1: every article, stored independently, with full provenance.
CREATE TABLE IF NOT EXISTS articles (
    article_id TEXT PRIMARY KEY,
    newspaper TEXT NOT NULL,
    edition TEXT,
    publication_date TEXT NOT NULL,
    event_date TEXT,
    page_number INTEGER,
    section TEXT,
    headline TEXT NOT NULL,
    subheadline TEXT,
    byline TEXT,
    article_text TEXT NOT NULL,
    url TEXT,
    language TEXT,
    source_type TEXT,
    extra_json TEXT,
    ingested_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_articles_pub ON articles(publication_date);

-- What the extractor (Gemini or heuristics) understood about the article.
CREATE TABLE IF NOT EXISTS article_analysis (
    article_id TEXT PRIMARY KEY REFERENCES articles(article_id),
    entities_json TEXT,
    event_type TEXT,
    what_happened TEXT,
    event_date TEXT,
    extractor TEXT,
    embedding BLOB
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    article_id TEXT REFERENCES articles(article_id),
    position INTEGER,
    text TEXT,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS ix_chunks_article ON chunks(article_id);

-- Level 2: events (stories) that group articles about the same real-world happening.
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    title TEXT,
    summary TEXT,
    status TEXT,
    first_date TEXT,
    last_date TEXT,
    entities_json TEXT,
    centroid BLOB,
    summary_stale INTEGER DEFAULT 1
);

-- Level 3: developments inside an event, in chronological order (the timeline).
CREATE TABLE IF NOT EXISTS developments (
    development_id TEXT PRIMARY KEY,
    event_id TEXT REFERENCES events(event_id),
    seq INTEGER,
    date TEXT,
    label TEXT
);
CREATE INDEX IF NOT EXISTS ix_dev_event ON developments(event_id);

CREATE TABLE IF NOT EXISTS article_links (
    article_id TEXT PRIMARY KEY REFERENCES articles(article_id),
    event_id TEXT REFERENCES events(event_id),
    development_id TEXT REFERENCES developments(development_id),
    duplicate_of TEXT,
    link_score REAL,
    link_method TEXT
);
CREATE INDEX IF NOT EXISTS ix_links_event ON article_links(event_id);

-- Typed relations between events: follow_up_to, caused_by, related_to.
CREATE TABLE IF NOT EXISTS event_relations (
    src_event TEXT,
    dst_event TEXT,
    relation TEXT,
    evidence TEXT,
    PRIMARY KEY (src_event, dst_event, relation)
);
"""


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def from_blob(b: bytes | None) -> np.ndarray | None:
    return None if b is None else np.frombuffer(b, dtype=np.float32)


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    # --- meta ---
    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))
        self.conn.commit()

    # --- articles ---
    def has_article(self, article_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM articles WHERE article_id=?", (article_id,)).fetchone() is not None

    def insert_article(self, a: Article) -> None:
        d = a.to_dict()
        d["extra_json"] = json.dumps(d.pop("extra") or {})
        d["ingested_at"] = datetime.now(timezone.utc).isoformat()
        cols = ",".join(d)
        self.conn.execute(f"INSERT INTO articles ({cols}) VALUES ({','.join('?' * len(d))})", list(d.values()))

    def article(self, article_id: str) -> Article:
        row = dict(self.conn.execute("SELECT * FROM articles WHERE article_id=?", (article_id,)).fetchone())
        row["extra"] = json.loads(row.pop("extra_json") or "{}")
        row.pop("ingested_at", None)
        return Article(**row)

    def all_articles(self) -> list[Article]:
        ids = [r[0] for r in self.conn.execute("SELECT article_id FROM articles ORDER BY publication_date, article_id")]
        return [self.article(i) for i in ids]

    def save_analysis(self, article_id: str, analysis: dict, extractor: str, embedding: np.ndarray) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO article_analysis VALUES (?,?,?,?,?,?,?)",
            (article_id, json.dumps(analysis.get("entities", [])), analysis.get("event_type"),
             analysis.get("what_happened"), analysis.get("event_date"), extractor, to_blob(embedding)),
        )

    def analysis(self, article_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM article_analysis WHERE article_id=?", (article_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["entities"] = json.loads(d.pop("entities_json") or "[]")
        d["embedding"] = from_blob(d["embedding"])
        return d

    # --- chunks ---
    def insert_chunks(self, article_id: str, texts: list[str], vectors: np.ndarray) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?)",
            [(f"{article_id}#{i}", article_id, i, t, to_blob(v)) for i, (t, v) in enumerate(zip(texts, vectors))],
        )

    def all_chunks(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM chunks ORDER BY article_id, position").fetchall()
        return [{**dict(r), "embedding": from_blob(r["embedding"])} for r in rows]

    # --- events / developments / links ---
    def upsert_event(self, e: dict) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?,?,?,?)",
            (e["event_id"], e.get("title"), e.get("summary"), e.get("status"), e.get("first_date"),
             e.get("last_date"), json.dumps(e.get("entities", {})), to_blob(e["centroid"]),
             int(e.get("summary_stale", 1))),
        )

    def events(self) -> list[dict]:
        out = []
        for r in self.conn.execute("SELECT * FROM events ORDER BY first_date, event_id"):
            d = dict(r)
            d["entities"] = json.loads(d.pop("entities_json") or "{}")
            d["centroid"] = from_blob(d["centroid"])
            out.append(d)
        return out

    def event(self, event_id: str) -> dict | None:
        return next((e for e in self.events() if e["event_id"] == event_id), None)

    def insert_development(self, dev: dict) -> None:
        self.conn.execute("INSERT OR REPLACE INTO developments VALUES (?,?,?,?,?)",
                          (dev["development_id"], dev["event_id"], dev["seq"], dev["date"], dev.get("label")))

    def developments(self, event_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM developments WHERE event_id=? ORDER BY seq", (event_id,))]

    def set_link(self, article_id: str, event_id: str | None, development_id: str | None,
                 duplicate_of: str | None, score: float | None, method: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO article_links VALUES (?,?,?,?,?,?)",
                          (article_id, event_id, development_id, duplicate_of, score, method))

    def link(self, article_id: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM article_links WHERE article_id=?", (article_id,)).fetchone()
        return dict(r) if r else None

    def links(self) -> dict[str, dict]:
        return {r["article_id"]: dict(r) for r in self.conn.execute("SELECT * FROM article_links")}

    def event_article_ids(self, event_id: str) -> list[str]:
        return [r[0] for r in self.conn.execute(
            "SELECT l.article_id FROM article_links l JOIN articles a USING(article_id) "
            "WHERE l.event_id=? ORDER BY a.publication_date, a.article_id", (event_id,))]

    def add_relation(self, src: str, dst: str, relation: str, evidence: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO event_relations VALUES (?,?,?,?)", (src, dst, relation, evidence))

    def relations(self, event_id: str | None = None) -> list[dict]:
        if event_id:
            rows = self.conn.execute("SELECT * FROM event_relations WHERE src_event=? OR dst_event=?",
                                     (event_id, event_id))
        else:
            rows = self.conn.execute("SELECT * FROM event_relations")
        return [dict(r) for r in rows]

    def clear_relations(self) -> None:
        self.conn.execute("DELETE FROM event_relations")

    def next_id(self, prefix: str, table: str, col: str) -> str:
        n = self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        while True:
            n += 1
            candidate = f"{prefix}{n:04d}"
            if not self.conn.execute(f"SELECT 1 FROM {table} WHERE {col}=?", (candidate,)).fetchone():
                return candidate

    def commit(self) -> None:
        self.conn.commit()
