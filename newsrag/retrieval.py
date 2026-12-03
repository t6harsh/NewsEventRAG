"""Event-centric temporal hybrid retrieval.

  1. Plan: what does the question want? (intent, dates, "as of" cut-off, newspapers)
  2. Search: BM25 + dense over chunks, fused with Reciprocal Rank Fusion, with date filters.
  3. Event resolution: which event(s) do the hits belong to?
  4. Expansion: pull the event's other articles / developments (respecting the time filters).
  5. Selection + ordering by intent (timeline, latest, specific date, compare sources...).
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from . import llm
from .db import DB
from .embeddings import Embedder
from .models import Article
from .text import BM25, tokenize

log = logging.getLogger("newsrag.retrieval")

SECONDARY_EVENT_RATIO = 0.75  # other events must score this close to the best one to be included

INTENTS = ("overview", "timeline", "latest", "date_specific", "compare_sources", "compare_first_last", "fact")


@dataclass
class QueryPlan:
    question: str
    intent: str = "overview"
    as_of: str | None = None          # only use articles published on/before this date
    date_from: str | None = None      # restrict to things that happened in [from, to]
    date_to: str | None = None
    newspapers: list[str] = field(default_factory=list)
    search_query: str = ""
    planner: str = "heuristic"


@dataclass
class Evidence:
    article: Article
    event_id: str | None
    development_id: str | None
    development_seq: int | None
    development_label: str | None
    score: float
    duplicates: list[str] = field(default_factory=list)
    happened: str | None = None   # best known event date (source field or LLM-extracted)


@dataclass
class RetrievalResult:
    plan: QueryPlan
    events: list[dict]
    evidence: list[Evidence]
    related_events: list[dict]


# --- query planning ---------------------------------------------------------------------

_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b|\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\b|\b([A-Za-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?\b")


def _find_dates(q: str, year: int) -> list[str]:
    out = []
    for m in _DATE_RE.finditer(q):
        if m.group(1):
            out.append(m.group(1))
            continue
        day, mon = (m.group(2), m.group(3)) if m.group(2) else (m.group(5), m.group(4))
        mon_i = _MONTHS.get(mon.lower())
        if mon_i:
            try:
                out.append(date(year, mon_i, int(day)).isoformat())
            except ValueError:
                pass
    return out


def heuristic_plan(question: str, corpus_year: int) -> QueryPlan:
    q = question.lower()
    dates = _find_dates(question, corpus_year)
    plan = QueryPlan(question=question, search_query=question)
    if re.search(r"\b(as of|known (on|by)|at that time|by then)\b", q) and dates:
        plan.as_of = dates[0]
    elif dates:
        plan.date_from = dates[0]
        plan.date_to = dates[-1]
    if re.search(r"\b(latest|current|now|recent|so far|status)\b", q):
        plan.intent = "latest"
    elif re.search(r"\b(compare|difference|differ|change[sd]?)\b.*\b(first|initial|original)\b|\b(first|initial|original)\b.*\b(final|latest|later|now)\b", q):
        plan.intent = "compare_first_last"
    elif re.search(r"\b(newspapers?|papers|sources?|outlets?|reported differently|conflict|disagree)\b", q):
        plan.intent = "compare_sources"
    elif re.search(r"\b(timeline|develop|unfold|evolve|sequence|chronolog|how did .* (go|progress))\b", q):
        plan.intent = "timeline"
    elif plan.date_from and not plan.as_of:
        plan.intent = "date_specific"
    elif re.search(r"^(who|how many|how much|when|where|which)\b", q):
        plan.intent = "fact"
    return plan


def gemini_plan(question: str, today: str, newspapers: list[str]) -> QueryPlan:
    prompt = f"""You plan retrieval for a newspaper-archive question answering system.
The archive's most recent paper is dated {today}. Newspapers in the archive: {", ".join(newspapers)}.

Question: {question}

Return JSON:
{{"intent": one of {list(INTENTS)},
  "as_of": "YYYY-MM-DD" or null  (only if the user asks what was KNOWN/REPORTED at a point in time),
  "date_from": "YYYY-MM-DD" or null, "date_to": "YYYY-MM-DD" or null (when the user asks about a specific day/period),
  "newspapers": [names from the list above the user restricts to, else empty],
  "search_query": "keyword-rich rewrite of the question for search (names, places, topic)"}}

Intent guide: overview = what happened with X; timeline = how X developed; latest = newest update;
date_specific = what happened on a given day; compare_sources = how papers reported it / conflicting reports;
compare_first_last = original vs final; fact = a single specific fact."""
    d = llm.generate_json(prompt)
    intent = d.get("intent") if d.get("intent") in INTENTS else "overview"
    return QueryPlan(question=question, intent=intent, as_of=d.get("as_of"), date_from=d.get("date_from"),
                     date_to=d.get("date_to") or d.get("date_from"), newspapers=d.get("newspapers") or [],
                     search_query=d.get("search_query") or question, planner="gemini")


# --- retriever --------------------------------------------------------------------------

class Retriever:
    def __init__(self, db: DB, embedder: Embedder):
        self.db = db
        self.embedder = embedder
        self.reload()

    def reload(self) -> None:
        self.chunks = self.db.all_chunks()
        self.bm25 = BM25([tokenize(c["text"]) for c in self.chunks]) if self.chunks else None
        self.matrix = np.stack([c["embedding"] for c in self.chunks]) if self.chunks else None
        self.articles = {a.article_id: a for a in self.db.all_articles()}
        self.links = self.db.links()
        self.dev_info = {r["development_id"]: dict(r) for r in self.db.conn.execute("SELECT * FROM developments")}
        self.analysis_dates = {r[0]: r[1] for r in self.db.conn.execute("SELECT article_id, event_date FROM article_analysis")}

    # dates
    def happened_on(self, aid: str) -> str:
        return self.analysis_dates.get(aid) or self.articles[aid].effective_event_date

    def plan(self, question: str) -> QueryPlan:
        pubs = sorted(a.publication_date for a in self.articles.values())
        today = pubs[-1] if pubs else date.today().isoformat()
        if llm.available():
            try:
                papers = sorted({a.newspaper for a in self.articles.values()})
                return gemini_plan(question, today, papers)
            except Exception as exc:  # noqa: BLE001
                log.warning("Gemini planning failed (%s); using heuristics", exc)
        return heuristic_plan(question, int(today[:4]))

    def _allowed(self, aid: str, plan: QueryPlan, use_date_window: bool) -> bool:
        a = self.articles[aid]
        if plan.as_of and a.publication_date > plan.as_of:
            return False  # historical accuracy: nothing printed after the cut-off
        if plan.newspapers and a.newspaper.lower() not in {n.lower() for n in plan.newspapers}:
            return False
        if use_date_window and plan.date_from:
            # a paper printed on D+1 usually reports what happened on D, so accept either date
            lo, hi = plan.date_from, plan.date_to or plan.date_from
            if self.analysis_dates.get(aid) or a.event_date:
                return lo <= self.happened_on(aid) <= hi
            # unknown event date: a paper printed on D+1 usually reports what happened on D
            hi_pub = (date.fromisoformat(hi) + timedelta(days=1)).isoformat()
            return lo <= a.publication_date <= hi_pub
        return True

    def search_chunks(self, query: str, plan: QueryPlan, k: int = 20) -> list[tuple[str, float]]:
        """Hybrid search; returns [(article_id, score)] best-first, one entry per article."""
        if not self.chunks:
            return []
        bm = np.array(self.bm25.scores(tokenize(query)))
        dense = self.matrix @ self.embedder.embed_query(query)
        rrf = np.zeros(len(self.chunks))
        for scores in (bm, dense):
            ranks = np.argsort(-scores)
            for r, idx in enumerate(ranks):
                rrf[idx] += 1.0 / (60 + r + 1)
        rrf[bm <= 0] *= 0.6  # no keyword match at all -> weaker evidence
        best: dict[str, float] = {}
        for idx in np.argsort(-rrf):
            aid = self.chunks[idx]["article_id"]
            if aid in best or not self._allowed(aid, plan, use_date_window=False):
                continue
            best[aid] = float(rrf[idx])
            if len(best) >= k:
                break
        return list(best.items())

    def retrieve(self, question: str, plan: QueryPlan | None = None, max_articles: int = 12) -> RetrievalResult:
        plan = plan or self.plan(question)
        hits = self.search_chunks(plan.search_query or question, plan)
        if plan.intent == "date_specific" and plan.date_from:
            return self._by_date(plan, dict(hits), max_articles)
        if plan.date_from:
            dated = [(a, s) for a, s in hits if self._allowed(a, plan, use_date_window=True)]
            if dated or plan.intent == "date_specific":
                hits = dated

        # event resolution: best hit + a little for the second best. Summing all hits would let a
        # big story with many weak matches outvote a small story with one strong match.
        per_event: dict[str, list[float]] = defaultdict(list)
        hit_score = dict(hits)
        for aid, s in hits:
            ev = self.links.get(aid, {}).get("event_id")
            if ev:
                per_event[ev].append(s)
        ev_scores = {ev: ss[0] + 0.3 * (ss[1] if len(ss) > 1 else 0.0) for ev, ss in per_event.items()}
        ranked = sorted(ev_scores.items(), key=lambda x: -x[1])
        if not ranked:
            return RetrievalResult(plan, [], [], [])
        top = ranked[0][1]
        # with an LLM choosing the stories, every intent may span several; offline, single-answer
        # intents stick to the best story
        single = plan.intent in ("fact", "latest", "compare_first_last")
        n_events = 1 if single and not llm.available() else 3
        named = self._events_naming(plan.question) if n_events > 1 else []
        chosen = None
        if llm.available():
            # RRF scores are rank-based, so they can't tell "relevant" from "least irrelevant".
            # Let the LLM pick among the top candidate stories (plus stories that name an entity
            # from the question).
            candidates = list(dict.fromkeys([e for e, _ in ranked[:5]] + named))
            chosen = self._llm_pick_events(plan, candidates, n_events)
        if not chosen:
            chosen = [e for e, s in ranked[:n_events] if s >= SECONDARY_EVENT_RATIO * top]
            # entity-driven expansion: "tell me about <person>" should cover every story they are in
            for ev in named:
                if ev not in chosen and len(chosen) < n_events:
                    chosen.append(ev)

        evidence: list[Evidence] = []
        for ev in chosen:
            aids = [a for a in self.db.event_article_ids(ev)
                    if self._allowed(a, plan, use_date_window=plan.intent == "date_specific")]
            evidence.extend(self._select(ev, aids, plan, hit_score))

        evidence = self._order(evidence, plan, {e: i for i, e in enumerate(chosen)})[:max_articles]
        events = [self.db.event(e) for e in chosen]
        related = [r for e in chosen for r in self.db.relations(e)]
        return RetrievalResult(plan, events, evidence, related)

    def _llm_pick_events(self, plan: QueryPlan, candidates: list[str], max_events: int) -> list[str]:
        lines = []
        for eid in candidates:
            ev = self.db.event(eid)
            names = ", ".join(e for e, _ in sorted(ev["entities"].items(), key=lambda x: -x[1])[:10])
            lines.append(f"{eid} ({ev['first_date']} to {ev['last_date']}): {ev['title']}. "
                         f"{ev.get('summary') or ''} [Key names: {names}]")
        prompt = (
            f"Question about a newspaper archive: {plan.question}\n\nCandidate stories:\n" + "\n".join(lines) +
            f"\n\nWhich stories are needed to answer the question? Pick at most {max_events}, most relevant "
            "first. Include a second story only if the question is about it too (for example a person who "
            "appears in both, or a cause/consequence the question asks about). "
            'Answer JSON: {"events": ["E...."]}'
        )
        try:
            picked = llm.generate_json(prompt).get("events") or []
            return [e for e in picked if e in candidates][:max_events]
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM event selection failed (%s); using scores", exc)
            return []

    def _events_naming(self, question: str) -> list[str]:
        q = " " + re.sub(r"[^a-z0-9\- ]", " ", question.lower()) + " "
        events = self.db.events()
        df: dict[str, int] = defaultdict(int)
        for ev in events:
            for ent in ev["entities"]:
                df[ent] += 1
        hits = []
        for ev in events:
            # a name that appears in most stories (the city) does not pick a story
            named = [e for e in ev["entities"] if len(e) >= 4 and f" {e} " in q and df[e] <= max(2, len(events) // 3)]
            if named:
                hits.append((max(len(e) for e in named), ev["last_date"], ev["event_id"]))
        return [e for *_, e in sorted(hits, reverse=True)]

    def _by_date(self, plan: QueryPlan, hit_score: dict, max_articles: int) -> RetrievalResult:
        """'What happened on X?': scan the date window directly instead of trusting search,
        whose query ('what happened on ...') carries no topic. Search score only breaks ties."""
        aids = [a for a in self.articles if not self.links.get(a, {}).get("duplicate_of")
                and self._allowed(a, plan, use_date_window=True)]
        aids.sort(key=lambda a: (-hit_score.get(a, 0.0), self.happened_on(a)))
        evidence = [self._evidence(a, hit_score.get(a, 0.0)) for a in aids[:max_articles]]
        evidence.sort(key=lambda e: (self.happened_on(e.article.article_id), e.event_id or "", e.article.newspaper))
        chosen = list(dict.fromkeys(e.event_id for e in evidence if e.event_id))
        return RetrievalResult(plan, [self.db.event(e) for e in chosen], evidence,
                               [r for e in chosen for r in self.db.relations(e)])

    def _evidence(self, aid: str, score: float) -> Evidence:
        link = self.links.get(aid, {})
        dev = self.dev_info.get(link.get("development_id"), {})
        dups = [x for x, l in self.links.items() if l.get("duplicate_of") == aid]
        return Evidence(self.articles[aid], link.get("event_id"), link.get("development_id"), dev.get("seq"),
                        dev.get("label"), score, [self.articles[d].citation() for d in dups],
                        self.analysis_dates.get(aid) or self.articles[aid].event_date)

    def _select(self, event_id: str, aids: list[str], plan: QueryPlan, hit_score: dict) -> list[Evidence]:
        # duplicates are folded into their original ("also printed in ...")
        aids = [a for a in aids if not self.links[a].get("duplicate_of")]
        evs = [self._evidence(a, hit_score.get(a, 0.0)) for a in aids]
        if not evs:
            return []
        by_dev: dict[str, list[Evidence]] = defaultdict(list)
        for e in evs:
            by_dev[e.development_id].append(e)
        devs = sorted(by_dev.values(), key=lambda g: (g[0].development_seq or 0))
        if plan.intent == "latest":
            return devs[-1] + (devs[-2][:1] if len(devs) > 1 else [])
        # compare_first_last keeps the whole timeline: the "final" version of something is often
        # a middle development (a revision), not the last article (e.g. its aftermath)
        if plan.intent == "fact":
            return sorted(evs, key=lambda e: -e.score)[:4]
        return evs  # overview / timeline / compare_sources / date_specific: everything, ordered later

    def _order(self, evidence: list[Evidence], plan: QueryPlan, event_rank: dict) -> list[Evidence]:
        if plan.intent == "fact":
            return sorted(evidence, key=lambda e: -e.score)
        if plan.intent == "compare_sources":
            return sorted(evidence, key=lambda e: (e.development_seq or 0, e.article.newspaper, e.article.publication_date))
        return sorted(evidence, key=lambda e: (event_rank.get(e.event_id, 99), self.happened_on(e.article.article_id), e.article.publication_date))
