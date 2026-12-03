"""Command line: python -m newsrag <command>"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict

from . import llm
from .answer import answer, build_context
from .config import ROOT, settings
from .db import DB
from .embeddings import get_embedder
from .ingest import ingest
from .retrieval import Retriever
from .sources import JsonFileSource, SAMPLE_PATH


def _db() -> DB:
    return DB(settings.db_path)


def cmd_ingest(args):
    db = _db()
    print(f"Mode: {'Gemini' if llm.available() else 'OFFLINE (no GEMINI_API_KEY)'} | DB: {settings.db_path}")
    result = ingest(db, get_embedder(), JsonFileSource(args.file).fetch())
    print(f"Ingested {result['ingested']} new article(s). Events: {len(db.events())}")


def cmd_reset(args):
    if settings.db_path.exists():
        settings.db_path.unlink()
    print(f"Deleted {settings.db_path}")


def cmd_events(args):
    db = _db()
    rels = defaultdict(list)
    for r in db.relations():
        rels[r["src_event"]].append(f"{r['relation']} {r['dst_event']} ({r['evidence']})")
    for ev in db.events():
        n = len(db.event_article_ids(ev["event_id"]))
        print(f"{ev['event_id']}  [{ev['status']}] {ev['first_date']} → {ev['last_date']}  ({n} articles, "
              f"{len(db.developments(ev['event_id']))} developments)\n    {ev['title']}")
        for r in rels.get(ev["event_id"], []):
            print(f"    ↳ {r}")


def cmd_timeline(args):
    db = _db()
    ev = db.event(args.event_id)
    if not ev:
        sys.exit(f"No event {args.event_id}")
    print(f"{ev['event_id']}: {ev['title']}\n{ev['summary']}\n")
    links = db.links()
    for dev in db.developments(ev["event_id"]):
        print(f"#{dev['seq']}  {dev['date']}  {dev['label']}")
        for aid in db.event_article_ids(ev["event_id"]):
            if links[aid]["development_id"] != dev["development_id"]:
                continue
            a = db.article(aid)
            dup = f"  (duplicate of {links[aid]['duplicate_of']})" if links[aid]["duplicate_of"] else ""
            print(f"      - {a.citation()}: {a.headline}{dup}")


def cmd_ask(args):
    db = _db()
    retriever = Retriever(db, get_embedder())
    result = retriever.retrieve(args.question)
    p = result.plan
    print(f"Plan ({p.planner}): intent={p.intent} as_of={p.as_of} dates={p.date_from}..{p.date_to} "
          f"papers={p.newspapers or 'all'}")
    print("Events:", ", ".join(f"{e['event_id']} '{e['title']}'" for e in result.events) or "none")
    if args.show_context:
        print("\n" + build_context(result))
    print("\n" + answer(result))
    if not args.no_sources:
        print("\nSources:")
        for i, e in enumerate(result.evidence, 1):
            print(f"  [S{i}] {e.article.citation()} — {e.article.headline}  ({e.event_id}, dev #{e.development_seq})")


def cmd_eval(args):
    """Checks event linking against data/sample/eval_labels.json."""
    labels = json.loads((ROOT / "data" / "sample" / "eval_labels.json").read_text())
    db = _db()
    links = db.links()
    gold = labels["events"]
    # purity: for each predicted event, share of its articles from its majority gold story
    pred_groups = defaultdict(list)
    for aid, l in links.items():
        if aid in gold:
            pred_groups[l["event_id"]].append(gold[aid])
    gold_groups = defaultdict(set)
    for aid, story in gold.items():
        if aid in links:
            gold_groups[story].add(links[aid]["event_id"])
    total = sum(len(v) for v in pred_groups.values())
    purity = sum(Counter(v).most_common(1)[0][1] for v in pred_groups.values()) / max(total, 1)
    split = {s: sorted(evs) for s, evs in gold_groups.items() if len(evs) > 1}
    # pairwise precision / recall over "same event" decisions
    aids = [a for a in gold if a in links]
    tp = fp = fn = 0
    for i, a in enumerate(aids):
        for b in aids[i + 1:]:
            same_pred = links[a]["event_id"] == links[b]["event_id"]
            same_gold = gold[a] == gold[b]
            tp += same_pred and same_gold
            fp += same_pred and not same_gold
            fn += same_gold and not same_pred
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    dup_ok = sum(1 for a, b in labels["duplicates"].items()
                 if links.get(a, {}).get("duplicate_of") == b or links.get(b, {}).get("duplicate_of") == a)
    print(f"Gold stories: {len(gold_groups)} | Predicted events: {len(pred_groups)}")
    print(f"Purity: {purity:.2f} | Pairwise precision: {prec:.2f} recall: {rec:.2f} F1: {2*prec*rec/max(prec+rec,1e-9):.2f}")
    print(f"Duplicates detected: {dup_ok}/{len(labels['duplicates'])}")
    for story, evs in split.items():
        print(f"  split: {story} -> {evs}")
    for ev, stories in pred_groups.items():
        if len(set(stories)) > 1:
            print(f"  merged: {ev} contains {dict(Counter(stories))}")


def cmd_serve(args):
    import uvicorn

    uvicorn.run("newsrag.api:app", host=args.host, port=args.port)


def main(argv=None):
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="newsrag", description="Event-centric temporal hybrid RAG over newspapers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="ingest a JSON file of articles (default: sample dataset)")
    p.add_argument("--file", default=str(SAMPLE_PATH))
    p.set_defaults(fn=cmd_ingest)
    sub.add_parser("reset", help="delete the database").set_defaults(fn=cmd_reset)
    sub.add_parser("events", help="list events and their relations").set_defaults(fn=cmd_events)
    p = sub.add_parser("timeline", help="show one event's timeline")
    p.add_argument("event_id")
    p.set_defaults(fn=cmd_timeline)
    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--show-context", action="store_true", help="print what is sent to the LLM")
    p.add_argument("--no-sources", action="store_true")
    p.set_defaults(fn=cmd_ask)
    sub.add_parser("eval", help="score event linking against the sample labels").set_defaults(fn=cmd_eval)
    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
