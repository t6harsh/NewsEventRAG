"""Answer generation with Gemini: chronological, cited, conflict-aware, time-bounded."""
from __future__ import annotations

from . import llm
from .retrieval import RetrievalResult

SYSTEM = """You answer questions from a newspaper archive using ONLY the numbered sources provided.
Rules:
- Cite every factual claim with source ids like [S2] or [S1][S3].
- Sources are grouped into stories and ordered in time. When the question is about how something
  developed, answer chronologically and give dates.
- Keep "date printed" and "date it happened" apart; a paper printed on Nov 23 often reports Nov 22.
- If newspapers disagree (numbers, claims), say so explicitly and attribute each version to its paper.
  If a later report corrects an earlier one, say which is the latest/confirmed figure.
- If an "as of" date is given, answer only with what was known by then and do not hint at later events.
- If the sources do not contain the answer, say so plainly. Do not use outside knowledge.
- Be concise: a short paragraph or a few bullet points."""


def build_context(result: RetrievalResult) -> str:
    lines = []
    for ev in result.events:
        lines.append(f"## Story {ev['event_id']}: {ev['title']}  (status: {ev['status']}, "
                     f"{ev['first_date']} to {ev['last_date']})")
    if result.related_events:
        rels = {f"{r['src_event']} {r['relation']} {r['dst_event']} ({r['evidence']})" for r in result.related_events}
        lines.append("Related stories: " + "; ".join(sorted(rels)))
    lines.append("")
    for i, e in enumerate(result.evidence, 1):
        a = e.article
        dev = f"development #{e.development_seq}" if e.development_seq else "development ?"
        also = f" | also printed in: {', '.join(e.duplicates)}" if e.duplicates else ""
        happened = f" | happened {e.happened}" if e.happened else ""
        lines.append(f"[S{i}] {a.newspaper} | printed {a.publication_date}{happened} | page {a.page_number or '-'} | "
                     f"story {e.event_id}, {dev}{also}\nHEADLINE: {a.headline}\n{a.article_text}\n")
    return "\n".join(lines)


def answer(result: RetrievalResult) -> str:
    if not result.evidence:
        return "I could not find any articles in the archive that answer this question."
    plan = result.plan
    constraints = []
    if plan.as_of:
        constraints.append(f"Answer as of {plan.as_of}: only what had been printed by that date.")
    if plan.date_from:
        constraints.append(f"Focus on {plan.date_from}" + (f" to {plan.date_to}" if plan.date_to and plan.date_to != plan.date_from else "") + ".")
    constraints.append(f"Question type: {plan.intent}.")
    prompt = f"Question: {plan.question}\n{' '.join(constraints)}\n\nSOURCES\n{build_context(result)}"
    if llm.available():
        try:
            return llm.generate(prompt, system=SYSTEM, temperature=0.2, max_tokens=1500)
        except Exception as exc:  # noqa: BLE001
            return f"(Gemini call failed: {exc})\n\n" + extractive_answer(result)
    return extractive_answer(result)


def extractive_answer(result: RetrievalResult) -> str:
    """Offline fallback: no generation, just the retrieved timeline."""
    out = ["(offline mode: no LLM; showing the retrieved evidence as a timeline)"]
    current = None
    for i, e in enumerate(result.evidence, 1):
        if e.event_id != current:
            current = e.event_id
            ev = next((x for x in result.events if x["event_id"] == current), None)
            out.append(f"\nStory {current}: {ev['title'] if ev else ''}")
        a = e.article
        lead = a.article_text.split("\n")[0][:240]
        out.append(f"  [S{i}] {a.publication_date} {a.newspaper} p.{a.page_number or '-'}: {a.headline}\n        {lead}")
    return "\n".join(out)
