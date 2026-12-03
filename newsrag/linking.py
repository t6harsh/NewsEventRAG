"""Event identification: duplicates -> events -> developments -> event relations.

For each new article (processed in publication order):
  1. Duplicate / syndicated copy?  (5-word shingle Jaccard against articles +-2 days)
  2. Which existing event is it about?  Score = semantic + IDF-weighted entity overlap + time decay.
     Clear match -> attach. Grey zone -> ask Gemini to verify (offline: stricter threshold).
     Otherwise -> start a new event.
  3. Inside the event: same development as an existing one, or a new step in the timeline?
After the batch: relate events that share distinctive entities (related_to / caused_by / follow_up_to),
and (re)write titles + summaries for events that changed.
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from datetime import date

import numpy as np

from . import llm
from .db import DB
from .models import Article
from .text import jaccard, shingles

log = logging.getLogger("newsrag.linking")

DUPLICATE_JACCARD = 0.5
DUPLICATE_WINDOW_DAYS = 2
MAX_EVENT_GAP_DAYS = 45
ATTACH_SCORE = 0.42          # attach without asking
GREY_ZONE_LOW = 0.25         # below this: definitely a new event
OFFLINE_GREY_ACCEPT = 0.34   # offline: accept grey-zone matches above this
MIN_SEMANTIC = 0.05
STRONG_ENTITY = 0.85
SAME_DEVELOPMENT_DAYS = 1
SAME_DEVELOPMENT_SIM = 0.25    # below this: always a new development
SAME_DEVELOPMENT_SURE = 0.85   # above this: same development without asking the LLM
ENTITY_SATURATION = 2.0     # shared IDF weight at which entity evidence is ~63%
COMMON_ENTITY_SHARE = 0.4    # entities in >40% of articles (e.g. the city name) carry no signal


def _days(a: str, b: str) -> int:
    return abs((date.fromisoformat(a) - date.fromisoformat(b)).days)


class Linker:
    def __init__(self, db: DB):
        self.db = db
        self._refresh_stats()

    # --- corpus statistics -------------------------------------------------------------
    def _refresh_stats(self) -> None:
        rows = self.db.conn.execute(
            "SELECT an.entities_json, an.embedding FROM article_analysis an "
            "JOIN article_links l USING(article_id) WHERE l.duplicate_of IS NULL").fetchall()
        self.n_articles = len(rows)
        self.entity_df: Counter = Counter()
        self._vec_sum = None
        import json

        for r in rows:
            self.entity_df.update(set(json.loads(r["entities_json"] or "[]")))
            v = np.frombuffer(r["embedding"], dtype=np.float32)
            self._vec_sum = v.copy() if self._vec_sum is None else self._vec_sum + v

    def _observe(self, entities: list[str], vec: np.ndarray) -> None:
        self.n_articles += 1
        self.entity_df.update(set(entities))
        self._vec_sum = vec.copy() if self._vec_sum is None else self._vec_sum + vec

    def baseline_similarity(self) -> float:
        """Average cosine between two random articles in this corpus. Makes the semantic
        score comparable across embedding backends (Gemini vectors sit much closer together
        than hashing vectors)."""
        n = self.n_articles
        if n < 3 or self._vec_sum is None:
            return 0.1
        return float((self._vec_sum @ self._vec_sum - n) / (n * (n - 1)))

    def adjusted_sim(self, cos: float) -> float:
        base = min(self.baseline_similarity(), 0.9)
        return float(np.clip((cos - base) / (1 - base), 0.0, 1.0))

    def idf(self, entity: str) -> float:
        n = max(self.n_articles, 1)
        df = self.entity_df.get(entity, 0)
        if n >= 20 and df / n > COMMON_ENTITY_SHARE:
            return 0.0
        return math.log((n + 1) / (df + 1)) + 0.1

    def entity_overlap(self, art_ents: list[str], event_ents: dict) -> tuple[float, list[str]]:
        a = {e for e in art_ents if self.idf(e) > 0}
        b = {e for e in event_ents if self.idf(e) > 0}
        shared = a & b
        if not shared:
            return 0.0, []
        # Saturating evidence: two or three distinctive shared names are already strong
        # evidence. (Normalising by the article's entity count would punish follow-ups that
        # introduce new people, which is exactly what follow-ups do.)
        weight = sum(self.idf(e) for e in shared)
        return 1.0 - math.exp(-weight / ENTITY_SATURATION), sorted(shared, key=lambda e: -self.idf(e))

    # --- per-article linking -----------------------------------------------------------
    def link_article(self, art: Article, analysis: dict, vec: np.ndarray) -> dict:
        when = analysis.get("event_date") or art.publication_date
        dup = self._find_duplicate(art)
        if not dup:  # copies would inflate entity counts and the similarity baseline
            self._observe(analysis["entities"], vec)
        if dup:
            link = self.db.link(dup)
            self.db.set_link(art.article_id, link["event_id"], link["development_id"], dup, 1.0, "duplicate")
            return {"article_id": art.article_id, "action": "duplicate", "of": dup, "event_id": link["event_id"]}

        best, best_score, best_detail = None, 0.0, {}
        for ev in self.db.events():
            gap = 0 if ev["first_date"] <= when <= ev["last_date"] else min(_days(when, ev["first_date"]), _days(when, ev["last_date"]))
            if gap > MAX_EVENT_GAP_DAYS:
                continue
            sem = self.adjusted_sim(float(vec @ ev["centroid"]))
            ent, shared = self.entity_overlap(analysis["entities"], ev["entities"])
            score = 0.45 * sem + 0.45 * ent + 0.10 * math.exp(-gap / 14)
            if sem < MIN_SEMANTIC and ent < STRONG_ENTITY:
                # shared names but different subject matter: same place/people, different event
                score = min(score, GREY_ZONE_LOW)
            if score > best_score:
                best, best_score, best_detail = ev, score, {"sem": round(sem, 3), "ent": round(ent, 3), "gap": gap, "shared": shared[:5]}

        method = None
        if best is not None and best_score >= ATTACH_SCORE:
            method = "score"
        elif best is not None and best_score >= GREY_ZONE_LOW:
            if llm.available():
                if self._llm_same_event(best, art):
                    method = "llm_verified"
            elif best_score >= OFFLINE_GREY_ACCEPT:
                method = "score_grey"

        if method:
            event_id = best["event_id"]
            dev_id = self._assign_development(event_id, art, analysis, vec, when)
            self.db.set_link(art.article_id, event_id, dev_id, None, best_score, method)
            self._update_event(event_id)
            return {"article_id": art.article_id, "action": "attached", "event_id": event_id,
                    "score": round(best_score, 3), "method": method, **best_detail}

        event_id = self.db.next_id("E", "events", "event_id")
        self.db.upsert_event({"event_id": event_id, "title": art.headline, "first_date": when, "last_date": when,
                              "entities": {}, "centroid": vec, "status": "ongoing"})
        dev_id = self._assign_development(event_id, art, analysis, vec, when)
        self.db.set_link(art.article_id, event_id, dev_id, None, None, "new_event")
        self._update_event(event_id)
        return {"article_id": art.article_id, "action": "new_event", "event_id": event_id,
                "best_other": round(best_score, 3), **best_detail}

    def _find_duplicate(self, art: Article) -> str | None:
        mine = shingles(art.article_text)
        rows = self.db.conn.execute(
            "SELECT a.article_id, a.article_text, a.publication_date FROM articles a "
            "JOIN article_links l USING(article_id) WHERE a.article_id != ? AND l.duplicate_of IS NULL",
            (art.article_id,)).fetchall()
        for r in rows:
            if _days(r["publication_date"], art.publication_date) > DUPLICATE_WINDOW_DAYS:
                continue
            if jaccard(mine, shingles(r["article_text"])) >= DUPLICATE_JACCARD:
                return r["article_id"]
        return None

    def _llm_same_event(self, event: dict, art: Article) -> bool:
        heads = [self.db.article(a).headline for a in self.db.event_article_ids(event["event_id"])][:8]
        prompt = (
            "An existing news story consists of these headlines (chronological):\n- " + "\n- ".join(heads) +
            f"\n\nNew article ({art.publication_date}): {art.headline}\n{art.article_text[:1200]}\n\n"
            "Is the new article a development of the SAME real-world story (same incident, policy, "
            "mission, disaster...), not merely the same topic or the same people involved in something else? "
            'Answer JSON: {"same_event": true|false, "reason": "..."}'
        )
        try:
            return bool(llm.generate_json(prompt).get("same_event"))
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM verification failed (%s); treating as new event", exc)
            return False

    def _llm_same_development(self, dev: dict, art: Article, analysis: dict) -> bool:
        prompt = (
            f"Existing development of a news story ({dev['date']}): {dev['label']}\n\n"
            f"New article (printed {art.publication_date}): {art.headline}\n"
            f"What it reports: {analysis.get('what_happened') or ''}\n\n"
            "Does the new article report the SAME development (the same happening, possibly with "
            "different details or numbers), or a NEW development (a later step: a reaction, protest, "
            "inquiry, revision, decision, outcome)? "
            'Answer JSON: {"same_development": true|false}'
        )
        try:
            return bool(llm.generate_json(prompt).get("same_development"))
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM development check failed (%s); treating as new development", exc)
            return False

    def _assign_development(self, event_id: str, art: Article, analysis: dict, vec: np.ndarray, when: str) -> str:
        for dev in self.db.developments(event_id):
            if _days(dev["date"], when) > SAME_DEVELOPMENT_DAYS:
                continue
            member_ids = [r[0] for r in self.db.conn.execute(
                "SELECT article_id FROM article_links WHERE development_id=?", (dev["development_id"],))]
            sims = [self.adjusted_sim(float(vec @ self.db.analysis(m)["embedding"])) for m in member_ids]
            if not sims or max(sims) < SAME_DEVELOPMENT_SIM:
                continue
            # Similarity alone can't separate "a second report of the same happening" from
            # "the next step a day later" (Gemini vectors put both at 0.5-0.8). Without an LLM
            # the threshold decides; with one, only near-identical coverage skips the check.
            if not llm.available() or max(sims) >= SAME_DEVELOPMENT_SURE or \
                    self._llm_same_development(dev, art, analysis):
                return dev["development_id"]
        dev_id = self.db.next_id("D", "developments", "development_id")
        self.db.insert_development({"development_id": dev_id, "event_id": event_id, "seq": 0, "date": when,
                                    "label": analysis.get("what_happened") or art.headline})
        # keep the timeline ordered by date even when articles arrive late
        for seq, dev in enumerate(sorted(self.db.developments(event_id), key=lambda d: (d["date"], d["development_id"])), 1):
            self.db.conn.execute("UPDATE developments SET seq=? WHERE development_id=?", (seq, dev["development_id"]))
        return dev_id

    def _update_event(self, event_id: str) -> None:
        ev = self.db.event(event_id)
        vecs, ents, dates = [], Counter(), []
        for aid in self.db.event_article_ids(event_id):
            link = self.db.link(aid)
            an = self.db.analysis(aid)
            if link["duplicate_of"]:
                continue
            vecs.append(an["embedding"])
            ents.update(an["entities"])
            dates.append(an.get("event_date") or self.db.article(aid).publication_date)
        c = np.mean(vecs, axis=0)
        ev.update(centroid=c / (np.linalg.norm(c) or 1.0), entities=dict(ents), first_date=min(dates),
                  last_date=max(dates), summary_stale=1)
        self.db.upsert_event(ev)

    # --- batch-level steps -------------------------------------------------------------
    def relate_events(self) -> list[dict]:
        """Link events that share distinctive entities. Gemini (if available) types the relation."""
        self.db.clear_relations()
        events = self.db.events()
        found = []
        for i, a in enumerate(events):
            for b in events[i + 1:]:
                shared = [e for e in set(a["entities"]) & set(b["entities"]) if self.idf(e) >= 1.0]
                # one shared name (often just the city) is coincidence; two distinctive ones is a link
                if len(shared) < 2:
                    continue
                shared.sort(key=lambda e: -self.idf(e))
                src, dst = (a, b) if a["first_date"] <= b["first_date"] else (b, a)
                relation = self._type_relation(src, dst, shared) if llm.available() else "related_to"
                evidence = "shared: " + ", ".join(shared[:4])
                self.db.add_relation(dst["event_id"], src["event_id"], relation, evidence)
                found.append({"from": dst["event_id"], "to": src["event_id"], "relation": relation, "evidence": evidence})
        self.db.commit()
        return found

    def _type_relation(self, earlier: dict, later: dict, shared: list[str]) -> str:
        prompt = (
            f"Story A: {earlier['title']} — {earlier.get('summary') or ''}\n"
            f"Story B: {later['title']} — {later.get('summary') or ''}\n"
            f"They share: {', '.join(shared[:5])}.\n"
            "How does story B relate to story A? One of: caused_by (B happened because of A), "
            "follow_up_to (B is a later consequence/continuation of A), related_to (same people/places "
            'but independent stories). Answer JSON: {"relation": "..."}'
        )
        try:
            rel = llm.generate_json(prompt).get("relation", "related_to")
            return rel if rel in {"caused_by", "follow_up_to", "related_to"} else "related_to"
        except Exception:  # noqa: BLE001
            return "related_to"

    def refresh_event_summaries(self) -> None:
        all_dates = [r[0] for r in self.db.conn.execute("SELECT publication_date FROM articles")]
        latest = max(all_dates) if all_dates else None
        for ev in self.db.events():
            if not ev["summary_stale"]:
                continue
            devs = self.db.developments(ev["event_id"])
            arts = [self.db.article(a) for a in self.db.event_article_ids(ev["event_id"])]
            ev["status"] = "ongoing" if latest and _days(ev["last_date"], latest) <= 7 else "dormant"
            ev["title"] = arts[0].headline
            ev["summary"] = " → ".join(f"{d['date']}: {d['label']}" for d in devs)
            if llm.available():
                try:
                    timeline = "\n".join(f"{d['date']}: {d['label']}" for d in devs)
                    heads = "\n".join(f"- {a.publication_date} {a.newspaper}: {a.headline}" for a in arts)
                    out = llm.generate_json(
                        f"Timeline of one news story:\n{timeline}\n\nArticles:\n{heads}\n\n"
                        'Return JSON {"title": "<=10 word neutral story title", '
                        '"summary": "2-3 sentence summary of the whole story so far, mentioning any conflicting reports"}'
                    )
                    ev["title"] = out.get("title") or ev["title"]
                    ev["summary"] = out.get("summary") or ev["summary"]
                except Exception as exc:  # noqa: BLE001
                    log.warning("summary failed for %s: %s", ev["event_id"], exc)
            ev["summary_stale"] = 0
            self.db.upsert_event(ev)
        self.db.commit()
