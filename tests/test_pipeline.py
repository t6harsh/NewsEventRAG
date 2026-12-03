"""Offline end-to-end tests on the sample dataset. Run: .venv/bin/python -m pytest -q"""
import os
import sys
from pathlib import Path

import pytest

os.environ["NEWSRAG_MODE"] = "offline"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from newsrag.db import DB  # noqa: E402
from newsrag.embeddings import HashingEmbedder  # noqa: E402
from newsrag.ingest import ingest  # noqa: E402
from newsrag.models import Article, ArticleValidationError  # noqa: E402
from newsrag.retrieval import Retriever  # noqa: E402
from newsrag.sources import JsonFileSource  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    db = DB(tmp_path_factory.mktemp("db") / "t.db")
    emb = HashingEmbedder()
    ingest(db, emb, JsonFileSource().fetch(), progress=lambda *a: None)
    return db, Retriever(db, emb)


def event_of(db, aid):
    return db.link(aid)["event_id"]


def test_schema_rejects_bad_records():
    with pytest.raises(ArticleValidationError):
        Article.from_dict({"article_id": "x", "newspaper": "P", "publication_date": "21/11/2026",
                           "headline": "h", "article_text": "t"})
    with pytest.raises(ArticleValidationError):
        Article.from_dict({"article_id": "x", "newspaper": "P", "publication_date": "2026-11-21",
                           "headline": "h", "article_text": "t", "surprise": 1})


def test_reingest_is_idempotent(env):
    db, _ = env
    assert ingest(db, HashingEmbedder(), JsonFileSource().fetch(), progress=lambda *a: None)["ingested"] == 0


def test_syndicated_copy_is_marked_duplicate(env):
    db, _ = env
    dup = {db.link("CP-2026-11-20-p5-01")["duplicate_of"], db.link("TR-2026-11-20-p3-01")["duplicate_of"]}
    assert dup - {None} in ({"CP-2026-11-20-p5-01"}, {"TR-2026-11-20-p3-01"})


def test_multi_day_story_is_one_event(env):
    db, _ = env
    metro = {event_of(db, a) for a in ["ML-2026-11-20-p1-01", "TR-2026-11-21-p2-01", "CP-2026-11-23-p3-01",
                                       "ML-2026-11-26-p4-01", "TR-2026-12-02-p3-01"]}
    assert len(metro) == 1


def test_same_minister_different_event_stays_separate(env):
    db, _ = env
    assert event_of(db, "CP-2026-11-19-p4-01") != event_of(db, "ML-2026-11-20-p1-01")


def test_same_place_different_event_stays_separate(env):
    db, _ = env  # housing scheme in Lakeview vs bridge collapse in Lakeview
    assert event_of(db, "CP-2026-11-19-p4-01") != event_of(db, "ML-2026-11-23-p1-01")


def test_conflicting_same_day_reports_share_a_development(env):
    db, _ = env
    assert db.link("ML-2026-11-23-p1-01")["development_id"] == db.link("CP-2026-11-23-p1-01")["development_id"]


def test_timeline_is_chronological(env):
    db, _ = env
    devs = db.developments(event_of(db, "ML-2026-11-20-p1-01"))
    assert [d["date"] for d in devs] == sorted(d["date"] for d in devs)
    assert len(devs) == 5


def test_cyclone_and_satellite_are_related(env):
    db, _ = env
    a, b = event_of(db, "TR-2026-11-25-p1-01"), event_of(db, "ML-2026-11-28-p1-01")
    pairs = {frozenset((r["src_event"], r["dst_event"])) for r in db.relations()}
    assert frozenset((a, b)) in pairs


def test_as_of_excludes_later_reports(env):
    _, r = env
    res = r.retrieve("What was known about the bridge collapse as of 23 November?")
    assert res.evidence and all(e.article.publication_date <= "2026-11-23" for e in res.evidence)


def test_latest_returns_newest_development(env):
    _, r = env
    res = r.retrieve("What is the latest on the Lakeview bridge collapse?")
    assert "CP-2026-12-02-p1-01" in {e.article.article_id for e in res.evidence}


def test_date_question_uses_event_date(env):
    _, r = env
    res = r.retrieve("What happened on November 27?")
    assert [e.article.article_id for e in res.evidence] == ["ML-2026-11-28-p1-01"]


def test_person_question_spans_their_stories(env):
    db, r = env
    res = r.retrieve("Tell me about Ravi Kanthan")
    assert {event_of(db, "CP-2026-11-19-p4-01"), event_of(db, "ML-2026-11-20-p1-01")} <= {e["event_id"] for e in res.events}
