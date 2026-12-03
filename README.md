# NewsEventRAG: event-centric temporal hybrid RAG over newspapers

Newspapers report the same story over many days, in many papers, with corrections and
disagreements. This system doesn't treat articles as unrelated documents. It keeps three levels:

| Level | What | Table |
|---|---|---|
| Article | every article, stored independently with provenance (paper, date, page) | `articles` |
| Event | articles about the same real-world story | `events`, `article_links` |
| Timeline | ordered developments inside an event (announcement → protest → revision ...) | `developments` |

Plus syndicated-copy detection (`duplicate_of`) and typed links between events
(`related_to` / `caused_by` / `follow_up_to`, e.g. *Cyclone Nisha* → *Kalpa-2 launch delayed*).

LLM: **Google Gemini, free API tier**. `gemini-3.5-flash-lite` handles both the per-article extraction
and the answers, and `gemini-embedding-001` makes the vectors. You can change either with
`NEWSRAG_EXTRACT_MODEL` / `NEWSRAG_ANSWER_MODEL` (Gemma models such as `gemma-4-31b-it` work too).
With no key set, everything falls back to offline heuristics, so you can develop and test without one.

## Quick start

```bash
git clone https://github.com/t6harsh/NewsEventRAG.git && cd NewsEventRAG
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env            # paste your free key from https://aistudio.google.com/apikey
.venv/bin/python -m newsrag ingest          # loads data/sample/articles.json
.venv/bin/python -m newsrag events          # list stories + relations
.venv/bin/python -m newsrag timeline E0003  # one story's timeline
.venv/bin/python -m newsrag ask "How did the metro fare hike story develop?"
.venv/bin/python -m newsrag eval            # linking quality vs. sample ground truth
.venv/bin/python -m pytest -q               # offline tests
.venv/bin/python -m newsrag serve           # web app at http://127.0.0.1:8000 (API docs at /docs)
```

Vectors from different embedders can't be mixed. If you add a key after ingesting offline,
run `python -m newsrag reset` and ingest again.
Free tier pacing: ingesting the 23 sample articles with Gemini makes about 35 generation calls,
which takes 3–4 minutes at the default `NEWSRAG_RPM=10`.

## Questions it handles

| Question | What retrieval does |
|---|---|
| What happened with the metro fare hike? | whole event, chronological |
| How did the story develop? | timeline of developments |
| What is the latest on the bridge collapse? | last development (+ one before for context) |
| What was known about the collapse **as of** 23 November? | drops everything printed after that date |
| What happened on November 27? | scans by *event date* (printed Nov 28) |
| How did newspapers report the death toll? | all papers, grouped by development; the answer flags conflicts (4 vs 6 vs confirmed 5) |
| Compare the original and final announcement | first and last developments |
| Tell me about Ravi Kanthan | every story that names him (metro fares and housing scheme) |

## Data contract (what the real extraction layer must output)

`schema/article.schema.json`, mirrored by `newsrag/models.py::Article`:

```json
{
  "article_id": "TR-2026-11-24-p1-01",
  "newspaper": "Metro Tribune", "edition": "Navapur",
  "publication_date": "2026-11-24", "event_date": "2026-11-23",
  "page_number": 1, "section": "Front Page",
  "headline": "...", "subheadline": null, "byline": "...",
  "article_text": "paragraphs separated by blank lines",
  "url": null, "language": "en", "source_type": "sample | web | epaper_pdf | scan_ocr",
  "extra": {}
}
```

`publication_date` (when it was printed) and `event_date` (when it happened) are kept apart on purpose.
`event_date` is optional. Gemini fills it in during extraction when the source doesn't have it.

**Sample data** (`data/sample/articles.json`): 23 *fictional* articles from 3 invented papers,
Nov 18 – Dec 2, 2026. They are written to exercise each hard case: a 7-article multi-day story with a
syndicated wire copy, conflicting death tolls that are corrected later, a same-minister-different-story
distractor, a same-neighbourhood-different-story distractor, a cross-event cause (a cyclone delays a
satellite launch), and standalone stories. Ground truth for `eval` is in `data/sample/eval_labels.json`.

**Real newspapers**: `newsrag/sources/newspaper.py` is the placeholder (`WebNewsSource`,
`EPaperPdfSource`, `ScanOcrSource`), with notes on porting the IN-News scraper and on PDF/OCR.
Any source only has to yield `Article` objects. Until then, a JSON dump in the format above can be
ingested with `python -m newsrag ingest --file my_articles.json`.

## How it works

```
Article ─► store ─► extract (Gemini JSON: entities, event_type, what_happened, event_date)
                 ─► embed (lead + paragraph chunks)
                 ─► link:  duplicate?  (5-gram shingle Jaccard, ±2 days)
                           which event? score = 0.45·semantic + 0.45·entity + 0.10·time
                               semantic = cosine, rescaled against the corpus' average similarity
                               entity   = IDF-weighted shared names (the city name counts ~0)
                               gate: shared names but different subject matter → not the same event
                             ≥0.42 attach | 0.25–0.42 Gemini verifies | else new event
                           which development? same ±1 day and similar → same, else new timeline step
                               (Gemini settles the borderline cases: second report vs next step)
                 ─► per batch: event titles/summaries (Gemini), event relations

Question ─► plan (Gemini JSON: intent, as_of, date range, papers, search rewrite)
         ─► hybrid search over chunks: BM25 + dense, fused by Reciprocal Rank Fusion
         ─► resolve events (Gemini picks the relevant stories from the top candidates;
             offline: best-hit score) ─► expand to the event's articles (time filters applied)
         ─► select by intent ─► fold duplicates ("also printed in") ─► chronological context
         ─► Gemini answer with [S#] citations, conflict and as-of rules
```

Code map: `models.py` (contract), `sources/` (inputs), `extract.py`, `linking.py`, `ingest.py`,
`retrieval.py`, `answer.py`, `db.py` (SQLite), `llm.py` (Gemini + rate limit/retries),
`embeddings.py`, `cli.py`, `api.py`.

## Web app

`python -m newsrag serve` opens a monochrome, Apple-style web app at http://127.0.0.1:8000:

- **Ask**: answers with clickable citations, the sources, and the stories used
- **Stories**: every event with status, dates and summary
- **Story**: the timeline of developments, the article in each paper, wire copies and related stories
- **Article reader**: the full article with print date vs. event date

It follows the system's light/dark mode. Plain HTML/CSS/JS, no build step.

## Documentation

[`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md) covers every component in depth: the data contract,
storage (SQLite and why), the Gemini layer, embeddings, the event-linking algorithm with its numbers,
retrieval, the API, the UI, configuration, evaluation, scaling and design decisions.

## Known limits / next steps

- Event linking scores 1.00 on the 23-article sample both offline and with `gemini-3.5-flash-lite`.
  The thresholds were tuned on this same sample, so treat that number as optimistic. It hasn't been
  checked on real newspapers yet; build a bigger labelled set from real papers and re-run `eval`.
- Duplicate detection compares against every article in the window. At scale, switch to MinHash/LSH.
- Search is brute force in memory. Past ~100k chunks, move vectors to Qdrant/pgvector and BM25 to
  Elasticsearch/Postgres FTS. SQLite tables map directly onto PostgreSQL.
- Events are never split or merged after the fact. A periodic re-clustering pass would fix early mistakes.
