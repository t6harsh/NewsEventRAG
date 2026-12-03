"""Article understanding: entities, event type, one-line "what happened", event date.

Uses Gemini structured output when available, else capitalised-phrase heuristics.
"""
from __future__ import annotations

import logging

from . import llm
from .models import Article
from .text import heuristic_entities, normalize_entity

log = logging.getLogger("newsrag.extract")

_SYSTEM = "You are a precise information-extraction engine for newspaper articles. Output JSON only."

_PROMPT = """Extract structured information from this newspaper article.

Return JSON with exactly these keys:
- "entities": list of the specific named people, organisations, places, schemes, products or named
  things (e.g. a cyclone or satellite name) that the article is about. Use full canonical names
  without titles ("Ravi Kanthan", not "Minister Kanthan"). Max 12. Skip generic words.
- "event_type": one of policy, politics, disaster, accident, crime, business, sports, science, health, other
- "what_happened": ONE sentence describing the specific development reported (who did what).
- "event_date": the date (YYYY-MM-DD) the reported development happened, resolved against the
  publication date (e.g. "on Sunday" -> the Sunday before publication), or null if unclear.

Publication date: {pub}
Newspaper: {paper}
Headline: {headline}
Text:
{text}
"""

_SECTION_TYPES = {"sports": "sports", "business": "business", "science": "science", "weather": "disaster"}


def heuristic_analysis(a: Article) -> dict:
    ents = heuristic_entities(a.headline + ".\n" + a.article_text)
    return {
        "entities": [normalize_entity(e) for e in ents],
        "event_type": _SECTION_TYPES.get((a.section or "").lower(), "other"),
        "what_happened": a.headline,
        "event_date": a.event_date,
    }


def analyze(a: Article) -> tuple[dict, str]:
    """Returns (analysis, extractor_name)."""
    if llm.available():
        try:
            data = llm.generate_json(
                _PROMPT.format(pub=a.publication_date, paper=a.newspaper, headline=a.headline,
                               text=a.article_text[:6000]),
                system=_SYSTEM,
            )
            ents = [normalize_entity(e) for e in data.get("entities", []) if isinstance(e, str) and e.strip()]
            return {
                "entities": ents,
                "event_type": data.get("event_type") or "other",
                "what_happened": data.get("what_happened") or a.headline,
                # the source's own event_date wins over the model's guess
                "event_date": a.event_date or data.get("event_date"),
            }, "gemini"
        except Exception as exc:  # noqa: BLE001 - never lose an article to an LLM hiccup
            log.warning("Gemini extraction failed for %s (%s); using heuristics", a.article_id, exc)
    return heuristic_analysis(a), "heuristic"
