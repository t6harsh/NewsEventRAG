# NewsEventRAG: Technical Documentation

This document explains how NewsEventRAG works, component by component. For each part it covers what it
is, which technology it uses, why that choice was made over the alternatives, how data enters and
leaves it, and what to change when the project grows.

If you only want to run the project, the [README](../README.md) is enough.

---

## Contents

1. [The problem](#1-the-problem)
2. [Architecture at a glance](#2-architecture-at-a-glance)
3. [Repository layout](#3-repository-layout)
4. [The data contract: `Article`](#4-the-data-contract-article)
5. [Data sources and the extraction placeholder](#5-data-sources-and-the-extraction-placeholder)
6. [The sample dataset](#6-the-sample-dataset)
7. [Storage: SQLite](#7-storage-sqlite)
8. [The LLM layer: Google Gemini](#8-the-llm-layer-google-gemini)
9. [Embeddings](#9-embeddings)
10. [Ingestion pipeline](#10-ingestion-pipeline)
11. [Article understanding (extraction)](#11-article-understanding-extraction)
12. [Event linking: the core of the system](#12-event-linking-the-core-of-the-system)
13. [Retrieval](#13-retrieval)
14. [Answer generation](#14-answer-generation)
15. [HTTP API](#15-http-api)
16. [Web interface](#16-web-interface)
17. [Command line](#17-command-line)
18. [Configuration](#18-configuration)
19. [Testing, evaluation and CI](#19-testing-evaluation-and-ci)
20. [Performance, cost and scaling](#20-performance-cost-and-scaling)
21. [Design decisions](#21-design-decisions)
22. [Limitations and roadmap](#22-limitations-and-roadmap)
23. [Troubleshooting](#23-troubleshooting)

---

## 1. The problem

A normal RAG system treats every document as independent. Newspapers break that assumption in four ways:

| Newspaper reality | What goes wrong with plain RAG | What NewsEventRAG does |
|---|---|---|
| One story runs for days or weeks (announcement → protest → revision → rollout) | Retrieval returns whichever day happens to match the words best. Answers miss what came before or after | Articles are grouped into **events**, and each event is ordered into a **timeline of developments** |
| The same wire story is printed by several papers | Three copies look like three independent confirmations | **Duplicate detection** folds copies into one source ("also printed in …") |
| Papers disagree, and later reports correct earlier ones (4 dead, 6 dead, then *confirmed 5*) | The model silently picks one number | Sources are kept apart, labelled by paper and date, and the model is told to **attribute conflicts** and **name the correction** |
| "What was known on Nov 23?" is a different question from "what happened?" | Later articles leak into the answer | **Temporal filters**: an *as-of* cut-off on publication date, plus separate *publication* and *event* dates |

The design is an **event-centric temporal hybrid RAG**:

- **Event-centric**: the unit of retrieval is the story, not the article.
- **Temporal**: every article carries two dates, and every event carries a timeline.
- **Hybrid**: keyword (BM25) and semantic (embedding) search are fused, then expanded through the event graph.

---

## 2. Architecture at a glance

```mermaid
flowchart LR
    subgraph Sources
        S1[Sample JSON]:::done
        S2[Web scraper]:::todo
        S3[E-paper PDF]:::todo
        S4[Scan + OCR]:::todo
    end
    S1 & S2 & S3 & S4 -->|Article records| ING

    subgraph Ingestion
        ING[ingest.py] --> EXT[extract.py<br/>entities, event date]
        ING --> EMB[embeddings.py<br/>lead + chunks]
        EXT & EMB --> LNK[linking.py<br/>duplicate → event → development]
        LNK --> SUM[event titles, summaries,<br/>event relations]
    end

    LNK & SUM --> DB[(SQLite<br/>articles · events · timeline · vectors)]

    subgraph Query
        Q[Question] --> PLAN[plan: intent, dates]
        PLAN --> HS[hybrid search<br/>BM25 + dense, RRF]
        HS --> EV[pick events]
        EV --> SEL[expand + select<br/>by intent and time]
        SEL --> ANS[answer.py<br/>cited, chronological]
    end
    DB --> HS
    DB --> EV

    ANS --> API[FastAPI] --> UI[Web UI]
    ANS --> CLI[CLI]

    classDef todo stroke-dasharray: 5 5
```

Both paths, ingestion and question answering, use the same two external services, both from Google:
a **generation model** (default `gemini-3.5-flash-lite`) and an **embedding model**
(`gemini-embedding-001`). Every place that calls them has an **offline fallback**, so the whole
system runs and is tested without an API key.

---

## 3. Repository layout

```
NewsEventRAG/
├── newsrag/                    the Python package
│   ├── models.py               Article dataclass = the data contract
│   ├── config.py               settings from environment / .env
│   ├── llm.py                  Gemini client: rate limit, retries, JSON mode
│   ├── embeddings.py           Gemini embedder + offline hashing embedder
│   ├── text.py                 tokenizer, chunking, shingles, BM25, heuristic entities
│   ├── db.py                   SQLite schema and data access
│   ├── extract.py              article understanding (LLM or heuristic)
│   ├── linking.py              duplicates, events, developments, relations
│   ├── ingest.py               the ingestion pipeline
│   ├── retrieval.py            query planning + event-centric hybrid retrieval
│   ├── answer.py               prompt building + answer generation
│   ├── api.py                  FastAPI app (JSON API + serves the web UI)
│   ├── cli.py, __main__.py     `python -m newsrag …`
│   ├── sources/                where articles come from
│   │   ├── base.py             NewspaperSource interface
│   │   ├── json_source.py      loads JSON in the contract format (used for the sample)
│   │   └── newspaper.py        PLACEHOLDER: web / e-paper PDF / OCR sources
│   └── web/                    the web UI (index.html, app.css, app.js)
├── schema/article.schema.json  JSON Schema of the contract
├── data/sample/                fictional test corpus + ground-truth labels
├── tests/test_pipeline.py      offline end-to-end tests
├── docs/DOCUMENTATION.md       this file
└── .github/workflows/tests.yml CI
```

The code is about 1,900 lines of Python and 730 lines of HTML/CSS/JS. There is deliberately no
LangChain, LlamaIndex or vector-database dependency (see [§21](#21-design-decisions)).

---

## 4. The data contract: `Article`

**Files:** `newsrag/models.py`, `schema/article.schema.json`

Everything starts from one record type. Whatever produces newspaper content, whether today's
sample file or tomorrow's PDF parser, must emit `Article` records in exactly this shape. Nothing
downstream needs to change when a new source is added.

| Field | Type | Required | Meaning / why it exists |
|---|---|---|---|
| `article_id` | string | ✓ | Stable unique id. Convention: `<PAPER>-<YYYY-MM-DD>-p<page>-<nn>`, e.g. `TR-2026-11-24-p1-01`. Re-ingesting the same id is a no-op, which makes ingestion idempotent. |
| `newspaper` | string | ✓ | Paper name. Used for citations, "compare newspapers" questions and filters. |
| `edition` | string? | | City or regional edition (the same paper can differ by city). |
| `publication_date` | `YYYY-MM-DD` | ✓ | When it was **printed**. Drives *as-of* filtering ("what was known by…"). |
| `event_date` | `YYYY-MM-DD`? | | When the reported thing **happened**. Usually the day before printing. Optional, because the extractor infers it when missing. |
| `page_number` | int ≥ 1? | | Provenance, and a weak importance signal (front page). |
| `section` | string? | | Front Page / City / Business / Sports … |
| `headline`, `subheadline`, `byline` | string | headline ✓ | Byline also identifies wire copy ("Press Wire Service"). |
| `article_text` | string | ✓ | Full body, paragraphs separated by blank lines. Chunking relies on this. |
| `url` | string? | | For web-sourced articles. |
| `language` | string | | Default `en`. |
| `source_type` | enum | | `sample`, `web`, `epaper_pdf` or `scan_ocr`. Records how the text was obtained, which tells you how far to trust it (OCR text is noisier). |
| `extra` | object | | Free-form source metadata (OCR confidence, bounding boxes, image paths). |

**Why two dates?** A paper printed on 23 November mostly reports 22 November. "What happened on the
22nd?" must use the *event* date. "What did the papers say as of the 23rd?" must use the
*publication* date. Mixing them is the most common temporal bug in news QA.

**Validation.** `Article.from_dict` rejects unknown fields, malformed dates, empty text and invalid
`source_type`. Strictness at this boundary keeps bad extractor output from corrupting the event graph.

---

## 5. Data sources and the extraction placeholder

**Files:** `newsrag/sources/`

```python
class NewspaperSource(ABC):
    def fetch(self, **kwargs) -> Iterable[Article]: ...
```

| Source | Status | Notes |
|---|---|---|
| `JsonFileSource` | **working** | Reads `{"articles": [...]}` or a bare list. Used for the sample and for any extraction job that dumps JSON. `python -m newsrag ingest --file x.json` |
| `WebNewsSource` | placeholder | Port the IN-News crawler (listing-page link discovery + trafilatura). The mapping is documented in `newspaper.py`. |
| `EPaperPdfSource` | placeholder | PyMuPDF → layout blocks → group into articles by headline font size and columns → stitch "continued on p.7" jumps. |
| `ScanOcrSource` | placeholder | PaddleOCR or Gemini vision → layout segmentation. Put `ocr_confidence` in `extra`. |

**How real data will flow in:** a source yields `Article`s, then `ingest()` runs. Nothing else
changes. `publication_date` must always come from the paper itself. `event_date` can be left empty.

---

## 6. The sample dataset

**Files:** `data/sample/articles.json`, `data/sample/eval_labels.json`

There are 23 hand-written, **fictional** articles from three invented papers (*The Morning Ledger*,
*Metro Tribune*, *The Civic Post*) set in an invented city (Navapur), dated 18 Nov to 2 Dec 2026.
Fiction avoids copyright issues and misattributing quotes to real papers. Every article exists to
test one specific hard case:

| Story | Articles | What it tests |
|---|---|---|
| Metro fare hike | 7 | A multi-day story with 5 developments. Contains a **wire copy printed by two papers** (duplicate detection). |
| Lakeview bridge collapse | 5 | **Conflicting death tolls** (4 vs 6), **corrected later** (confirmed 5). Tests as-of questions. |
| Kalpa-2 satellite | 4 | Launch **postponed because of the cyclone**: a cross-event *cause*. |
| Cyclone Nisha | 3 | The cause side of that relation. |
| Ghar Sathi housing | 2 | **Same minister as the metro story, different event**: must not merge. Also set in Lakeview, the **same neighbourhood as the bridge**: must not merge either. |
| Textiles results, T20 final | 1 + 1 | Standalone stories (negative examples). |

`eval_labels.json` holds the true story of every article and the duplicate pair.
`python -m newsrag eval` scores the linker against it.

---

## 7. Storage: SQLite

**File:** `newsrag/db.py` · database file: `data/newsrag.db` (git-ignored, rebuilt by `ingest`)

### What it is

One SQLite database file holds everything: articles, the extractor's output, text chunks with their
embedding vectors, events, developments, links and event relations. Vectors are stored as raw
`float32` bytes in `BLOB` columns and loaded into NumPy for search.

### Why SQLite

| Reason | Detail |
|---|---|
| **Zero setup** | It ships with Python. No server, no Docker, no credentials. `git clone` + `ingest` works on any laptop. That matters for a project at this stage. |
| **One file** | The whole knowledge base is `data/newsrag.db`. Copy it, delete it, or attach it to a bug report. |
| **Real relational model** | The event graph is relational by nature (article → event, article → development, event ↔ event). SQL joins express it directly. A pure vector store would need a second database for it. |
| **Transactions** | Each article's insert + analysis + chunks + link is committed together. A crash mid-ingest never leaves half-linked articles. |
| **Enough for now** | The corpus is tiny. SQLite comfortably handles millions of rows. The bottleneck at scale is brute-force vector search in Python, not SQLite (see [§20](#20-performance-cost-and-scaling)). |

**Alternatives considered:**

- **PostgreSQL** is the natural next step: multi-user writes, `pgvector` for vectors, built-in full-text search for BM25-like ranking. The schema below maps onto it 1:1.
- **Qdrant / Weaviate / Chroma** are great at vector search but would still need a relational store for the event graph. That adds a second system before it pays off.
- **Neo4j** fits event-to-event relations well, but those relations are a handful of typed edges, which SQL handles easily. Worth it only if multi-hop graph queries become central.

### Schema

```mermaid
erDiagram
    articles ||--|| article_analysis : "understood as"
    articles ||--o{ chunks : "split into"
    articles ||--|| article_links : "linked by"
    events ||--o{ article_links : "groups"
    events ||--o{ developments : "timeline"
    developments ||--o{ article_links : "groups"
    events ||--o{ event_relations : "relates"
```

| Table | Purpose | Key columns |
|---|---|---|
| `meta` | Key/value settings. Records which **embedder** built the vectors, so incompatible vectors are never mixed. | `key`, `value` |
| `articles` | **Level 1.** Every article exactly as received, with full provenance. Never modified after insert. | contract fields, `extra_json`, `ingested_at` |
| `article_analysis` | What the extractor understood, plus the article-level **lead embedding** used for linking. | `entities_json`, `event_type`, `what_happened`, `event_date`, `extractor` (`gemini`/`heuristic`), `embedding` |
| `chunks` | Retrieval units. Each has its own embedding. | `chunk_id` = `<article_id>#<n>`, `text`, `embedding` |
| `events` | **Level 2.** One row per real-world story. | `title`, `summary`, `status` (`ongoing`/`dormant`), `first_date`, `last_date`, `entities_json` (name → count), `centroid` (mean member embedding), `summary_stale` |
| `developments` | **Level 3.** Ordered steps inside an event. | `event_id`, `seq` (1..n by date), `date`, `label` |
| `article_links` | Where each article sits in the graph. | `event_id`, `development_id`, `duplicate_of`, `link_score`, `link_method` (`new_event`/`score`/`score_grey`/`llm_verified`/`duplicate`) |
| `event_relations` | Typed edges between events. | `src_event`, `dst_event`, `relation` (`related_to`/`caused_by`/`follow_up_to`), `evidence` |

`link_score` and `link_method` are kept for debugging. They tell you *why* an article landed where it
did, which is the first thing to check when linking looks wrong.

### How data gets in

Only `ingest.py` writes, via `DB.insert_article → save_analysis → insert_chunks → set_link →
upsert_event`, committed once per article. The API and retrieval only read.

### Concurrency note

The connection is opened with `check_same_thread=False` and the API serves reads. Run ingestion as a
separate process (the CLI) while the server is stopped, or restart the server afterwards so it
reloads its in-memory search index.

---

## 8. The LLM layer: Google Gemini

**File:** `newsrag/llm.py` · SDK: [`google-genai`](https://pypi.org/project/google-genai/)

### Why Gemini

- **Free API tier.** A key from [AI Studio](https://aistudio.google.com/apikey) costs nothing. That was a project requirement.
- **Native JSON output** (`response_mime_type="application/json"`). Most LLM calls here are structured extraction and decisions, so reliable JSON matters more than prose quality.
- **Embeddings from the same provider and key.** One account covers both needs.
- **Easy to swap.** Any model the Gemini API serves can be used through two environment variables. Gemma 4 (`gemma-4-31b-it`) also works.

### Models and their jobs

| Role | Default | Setting | Calls |
|---|---|---|---|
| Extraction and linking decisions | `gemini-3.5-flash-lite` | `NEWSRAG_EXTRACT_MODEL` | per article (+ borderline cases) |
| Planning, story selection, answers | `gemini-3.5-flash-lite` | `NEWSRAG_ANSWER_MODEL` | 3 per question |
| Embeddings | `gemini-embedding-001` (768-d) | `NEWSRAG_EMBED_MODEL`, `NEWSRAG_EMBED_DIM` | 1 per article, 1 per question |

> Models get retired. `gemini-2.5-flash-lite` stopped accepting new users during development. If you
> see `404 NOT_FOUND … no longer available`, list the current models (see [§23](#23-troubleshooting))
> and set the two variables above.

### What the client adds on top of the SDK

1. **Sliding-window rate limiter.** At most `NEWSRAG_RPM` calls in any 60 seconds (default 10). Bursts go through instantly, so a question's 3 calls don't wait on each other. Long runs such as ingesting hundreds of articles are paced automatically. Embeddings have their own limiter (60/min).
2. **Retries with exponential backoff** on 429 / 500 / 502 / 503 / 504 (8 s → 16 s → 32 s, up to 5 attempts). Free-tier models regularly return 503 "high demand", so this matters in practice.
3. **JSON mode with fallback.** `generate_json` asks for JSON mode. If a model rejects that with a 400 (some Gemma variants do), it remembers this and retries with "respond with only the JSON object" in the prompt, then strips code fences and parses.
4. **Graceful degradation.** Every caller catches failures. Extraction falls back to heuristics, verification treats failure as "new event", planning falls back to regex, and answering falls back to an extractive timeline. **An LLM outage never loses an article.**

### Offline mode

With no `GEMINI_API_KEY`, or with `NEWSRAG_MODE=offline`, `llm.available()` is false and every
component uses its fallback. CI runs this way.

---

## 9. Embeddings

**File:** `newsrag/embeddings.py`

| Backend | When | Vector | How |
|---|---|---|---|
| `GeminiEmbedder` | key present | 768-d, L2-normalised | `gemini-embedding-001` with `task_type=RETRIEVAL_DOCUMENT` for stored text and `RETRIEVAL_QUERY` for questions. Asymmetric task types improve question → passage matching. Output is truncated to 768 dimensions (the model supports reduced sizes) to keep storage and search cheap. |
| `HashingEmbedder` | offline | 2048-d, L2-normalised | Unigrams + bigrams hashed into 2048 buckets with sublinear TF. Not semantic, but deterministic and dependency-free, which is enough to exercise every code path in tests. |

**Two embeddings per article:**

- the **lead embedding** (headline + subheadline + first 120 words), which represents the article for *linking*;
- one embedding per **chunk**, used for *retrieval*.

The lead captures what the story is about without being diluted by quotes and background further down.

**Never mix backends.** Vectors from different models are not comparable. The embedder's name is
stored in `meta.embedder`, and ingestion refuses to run if it differs. Switching (for example adding
a key after testing offline) needs `python -m newsrag reset` followed by `ingest`.

---

## 10. Ingestion pipeline

**File:** `newsrag/ingest.py` · run with `python -m newsrag ingest [--file …]`

```mermaid
sequenceDiagram
    participant Src as Source
    participant Ing as ingest()
    participant Ext as extract.analyze
    participant Emb as Embedder
    participant Lnk as Linker
    participant DB as SQLite
    Src->>Ing: Article records
    Ing->>Ing: skip known ids, sort by publication_date
    loop each new article (chronological)
        Ing->>DB: insert article
        Ing->>Ext: entities, event_type, what_happened, event_date
        Ing->>Emb: embed [lead] + chunks
        Ing->>DB: save analysis + chunks
        Ing->>Lnk: link_article()
        Lnk->>DB: duplicate? → event → development
        Ing->>DB: commit
    end
    Ing->>Lnk: refresh_event_summaries()  (titles, summaries, status)
    Ing->>Lnk: relate_events()            (typed event-to-event edges)
```

**Why chronological order?** Events grow forward in time. Linking a follow-up before its first
report would create two events that should be one. Sorting by publication date mirrors how a reader
meets the stories.

**Chunking** (`text.chunk_article`) is paragraph-aware with up to 160 words per chunk, and every chunk
is prefixed with the headline. Paragraph boundaries keep quotes and facts intact. The prefix keeps a
chunk self-describing when retrieved alone ("…he said" is useless without knowing the story). The
short sample articles are one chunk each.

**Idempotent:** known `article_id`s are skipped, so running `ingest` twice is safe.

---

## 11. Article understanding (extraction)

**File:** `newsrag/extract.py`

One LLM call per article returns JSON:

```json
{
  "entities": ["ravi kanthan", "navapur metro rail corporation", "nmrc", "meera joshi"],
  "event_type": "policy",
  "what_happened": "The state government cut the metro fare hike from 20 to 10 percent and exempted students and seniors.",
  "event_date": "2026-11-22"
}
```

- **entities**: canonical names without titles ("Ravi Kanthan", not "Minister Kanthan"), lower-cased and normalised. They are the strongest linking signal.
- **what_happened**: one sentence describing *this* development. It becomes the development's label in the timeline.
- **event_date**: resolved against the publication date ("on Sunday" → the Sunday before printing). If the source already provides `event_date`, **the source wins** over the model.

**Offline fallback (`heuristic_analysis`):** capitalised-phrase extraction with honorific and title
stripping (e.g. "Urban Development Minister" is removed) and a section → event-type map. The headline
serves as `what_happened`. It is crude, but it was enough to link the sample perfectly.

---

## 12. Event linking: the core of the system

**File:** `newsrag/linking.py`

For each new article, three questions are answered in order.

### 12.1 Is it a copy of something already ingested?

- 5-word **shingles** (overlapping word 5-grams) of the body text
- **Jaccard similarity ≥ 0.5** against non-duplicate articles printed within **±2 days**
- If it matches, the article is stored with `duplicate_of = <original>` and joins the original's event and development. It is **not** counted again in event statistics (entity counts, centroid, similarity baseline), so one wire story printed in three papers doesn't look like three confirmations.

Shingles catch syndicated copy whose headlines were rewritten, since only the body is compared.
Embeddings would also flag two different reports of the same event, which is wrong here.

### 12.2 Which event is it about?

Every existing event within **45 days** gets a score:

```
score = 0.45 · semantic + 0.45 · entity + 0.10 · time
```

| Signal | Computation | Why this way |
|---|---|---|
| **semantic** | cosine(article lead embedding, event centroid), **rescaled** as `(cos − baseline) / (1 − baseline)`, clipped to [0, 1]. `baseline` is the average cosine between two random articles in the corpus, computed cheaply from the running vector sum. | Raw cosines mean different things per model: Gemini puts unrelated news around 0.74, the hashing embedder around 0.12. Rescaling makes one threshold work for both. |
| **entity** | Shared names weighted by IDF, `idf = ln((N+1)/(df+1)) + 0.1`, then saturated: `1 − exp(−Σidf / 2.0)` | Rare names (a contractor, a satellite) are strong evidence. Common ones (the city) are weak. Saturation means two or three distinctive shared names are already convincing. It also avoids dividing by the article's own entity count, which would penalise follow-ups for introducing new people (and follow-ups always do). |
| **time** | `exp(−gap_days / 14)`, where gap is 0 inside the event's date range | Mild preference for recent events. Kept small because stories legitimately span weeks. |

**Gate: same names, different subject.** If `semantic < 0.05` and `entity < 0.85`, the score is capped
at the grey-zone floor. This is what keeps *housing scheme in Lakeview* and *bridge collapse in
Lakeview* apart: they share places and officials but not subject matter.

**Decision:**

| Best score | With Gemini | Offline |
|---|---|---|
| ≥ 0.42 | attach (`score`) | attach (`score`) |
| 0.25 – 0.42 (grey zone) | **ask the LLM** "same real-world story, not merely the same topic or people?" (`llm_verified`) | attach if ≥ 0.34 (`score_grey`) |
| < 0.25 | new event | new event |

The LLM is used only where the numbers are ambiguous, which keeps calls low and decisions explainable.

### 12.3 Which development inside the event?

A development is one step of the timeline. The candidates are existing developments of the event
dated within **±1 day**:

- adjusted similarity to the development's articles **< 0.25** → not this one;
- **≥ 0.85** → same development (near-identical coverage);
- in between → offline: same development; with Gemini: **ask** "same happening with different details, or a new step (reaction, inquiry, revision…)?"

The LLM step exists because embeddings alone can't separate *a second report of the collapse* from
*the inquiry ordered the next day*. With Gemini vectors both score 0.5–0.8. The check took the
bridge timeline from 3 steps to the correct 4, and metro from 4 to 5.

When no development matches, a new one is created, and the event's developments are **re-sequenced
by date**, so a late-arriving article still lands at the right place in the timeline.

### 12.4 After the batch

- **Event refresh:** centroid = normalised mean of member lead embeddings (duplicates excluded), entity counts, date range, and `status` (`ongoing` if last activity is within 7 days of the newest paper, else `dormant`). With Gemini, a short neutral **title** and a 2–3 sentence **summary** that mentions conflicting reports. Offline: first headline + development labels.
- **Event relations:** two events are related when they share **≥ 2 distinctive names** (`idf ≥ 1.0`). One shared name, often just the city, is treated as coincidence. With Gemini the edge is typed as `caused_by`, `follow_up_to` or `related_to`. Example: *Cyclone Nisha* ↔ *Kalpa-2* (shared: cyclone nisha, seemapuri).

### 12.5 Worked example (offline run on the sample)

These numbers come from `ingest` output on the sample (`link_article` returns them):

| Article | Best candidate | semantic | entity (shared names) | score | Result |
|---|---|---|---|---|---|
| Protest outside NMRC HQ | Metro fare event | 0.12 | 0.58 (nmrc, ravi kanthan, …) | 0.41 | attached via grey zone |
| Bridge collapse, first report | Housing scheme | 0.00 | 0.83 (lakeview, municipal corp., navapur) | capped at 0.25 | **gated**, so a new event ✓ |
| Bridge collapse, second paper | Bridge event | 0.29 | 0.96 | 0.66 | attached |
| Inquiry ordered | Bridge event | 0.18 | 0.83 | 0.55 | attached |
| Kalpa-2 postponed | Kalpa-2 event | 0.36 | 0.99 | 0.67 | attached; a `related_to` cyclone edge is added later |

The bridge-vs-housing case is a near miss. Its entity score (0.83) sits just under the gate's 0.85
cut-off, because "Lakeview" and the municipal corporation were still rare when the bridge story
began. Real newspapers will produce cases like this, which is why the gate and the grey zone exist,
and why Gemini verification (rather than thresholds alone) matters at scale.

**Result on the sample:** purity 1.00, pairwise precision 1.00, recall 1.00, duplicate 1/1, both
offline and with `gemini-3.5-flash-lite`. The thresholds were tuned on this same sample, so expect
lower numbers on real newspapers.

---

## 13. Retrieval

**File:** `newsrag/retrieval.py`

### 13.1 Query planning

One JSON call turns the question into a `QueryPlan`:

| Field | Example | Used for |
|---|---|---|
| `intent` | see table below | selection and ordering |
| `as_of` | `2026-11-23` | drop everything **printed** after this date |
| `date_from` / `date_to` | `2026-11-27` | restrict to things that **happened** in the range |
| `newspapers` | `["Metro Tribune"]` | filter by paper |
| `search_query` | "Lakeview bridge collapse death toll" | keyword-rich rewrite for search |

| Intent | Question | Selection |
|---|---|---|
| `overview` | What happened with X? | whole event |
| `timeline` | How did X develop? | whole event, chronological |
| `latest` | What's the latest on X? | last development + one before it for context |
| `date_specific` | What happened on Nov 27? | everything in the date window (search skipped, see below) |
| `compare_sources` | How did papers report X? | whole event, grouped by development, then paper |
| `compare_first_last` | Original vs final? | whole timeline (the "final" version is often a middle step, e.g. a revision, not the last article) |
| `fact` | Who heads the inquiry? | top 4 articles by score |

**Offline:** regex patterns for dates ("23 November", "Nov 27", ISO) and intent keywords.

### 13.2 Hybrid search

Search runs over **chunks**:

- **BM25** (own ~30-line implementation in `text.py`, k1 = 1.5, b = 0.75) catches exact names, places and numbers that embeddings blur.
- **Dense**: query embedding · chunk embeddings (cosine, since vectors are normalised) catches paraphrase ("cut the hike" ≈ "scaled down the increase").
- **Fusion: Reciprocal Rank Fusion**, `score = Σ 1 / (60 + rank)`. RRF uses ranks, not raw scores, so BM25's unbounded scores and cosine's [−1, 1] combine without calibration. Chunks with zero keyword overlap are damped (×0.6).
- Results are collapsed to the best chunk per article (top 20 articles), with the `as_of` and newspaper filters applied.

### 13.3 Date questions bypass search

"What happened on November 27?" has no topic for search to match. For `date_specific`, the
retriever **scans the date window directly**. An article qualifies if its event date falls in the
range, or, when no event date is known, if it was printed in the range or the day after. Search
scores only break ties.

### 13.4 Choosing the events

Article hits are grouped by event. An event's score is its **best hit + 0.3 × its second-best**.
Summing all hits would let a big story with many weak matches outvote a small story with one strong
match.

RRF scores are rank-based: they say which article is *most* relevant, not whether it is relevant
at all. In a small corpus an unrelated story's best chunk scores almost as high as a relevant one.
So, **with Gemini**, the top 5 candidate events, plus any event whose key names appear in the
question, go to the LLM with their titles, summaries and key names, and it picks up to 3 relevant
ones ("Tell me about Ravi Kanthan" → his housing *and* metro stories). **Offline**, events within
75 % of the best score are kept, plus events naming an entity from the question.

### 13.5 Expansion, selection, ordering

- **Expansion:** all articles of the chosen events, re-filtered by `as_of` / dates / papers.
- **Duplicates folded:** copies are removed and listed on the original as "also printed in …".
- **Selection** by intent (13.1), capped at 12 articles.
- **Ordering:** by event rank, then event date, then publication date. `fact` sorts by score; `compare_sources` groups by development, then paper.

---

## 14. Answer generation

**File:** `newsrag/answer.py`

The context sent to the model looks like this:

```
## Story E0006: Lakeview Road Bridge Collapse in Navapur  (status: ongoing, 2026-11-22 to 2026-12-01)
Related stories: E0006 related_to E0005 (shared: vikram sathe, state disaster response force)

[S1] The Civic Post | printed 2026-11-23 | happened 2026-11-22 | page 1 | story E0006, development #1
HEADLINE: Lakeview bridge tragedy: six killed, rescue operations continue overnight
<full text>
```

The system prompt's rules:

1. Use only the numbered sources, and cite every claim as `[S2]`.
2. Answer chronologically when the question is about development, and give dates.
3. Keep *printed* and *happened* dates apart.
4. If papers disagree, say so and attribute each version. If a later report corrects an earlier one, name the confirmed figure.
5. With an *as-of* date, use only what had been printed by then, with no hints of later events.
6. If the answer isn't in the sources, say so. No outside knowledge.

Giving the model both dates fixed a real bug: before, it reported "announced Nov 20" (the print date)
for an announcement made on the 19th.

**Offline fallback:** an extractive timeline (story → [S#] date, paper, page, headline, first line).

---

## 15. HTTP API

**File:** `newsrag/api.py` · `python -m newsrag serve` → `http://127.0.0.1:8000` (interactive docs at `/docs`)

| Method | Path | Returns |
|---|---|---|
| `GET` | `/` | the web UI |
| `GET` | `/api/stats` | counts, newspapers, date range, mode, model, embedder |
| `POST` | `/api/ask` | `{answer, plan, events[], sources[]}` |
| `GET` | `/api/events` | all events (newest first) with key names, counts, papers, relations |
| `GET` | `/api/events/{id}` | one event with its `timeline` (developments → articles) and `related` events |
| `GET` | `/api/articles/{id}` | one article with its event, development, duplicate status, happened date and entities |

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question":"What is the latest on the bridge collapse?"}'
```

```json
{
  "answer": "According to the interim judicial inquiry report … [S2] …",
  "plan": {"intent": "latest", "as_of": null, "date_from": null, "planner": "gemini", "...": "..."},
  "events": [{"event_id": "E0006", "title": "Lakeview Road Bridge Collapse in Navapur", "...": "..."}],
  "sources": [{"id": "S1", "article_id": "ML-2026-11-27-p6-01", "newspaper": "The Morning Ledger",
               "publication_date": "2026-11-27", "happened": "2026-11-26", "page": 6,
               "development": 3, "also_printed_in": []}]
}
```

The server loads the search index at start-up. Restart it after ingesting new articles.

---

## 16. Web interface

**Files:** `newsrag/web/index.html`, `app.css`, `app.js` (served by FastAPI at `/` and `/static`)

### Technology

Plain HTML, CSS and JavaScript with **no framework, no build step and no npm**. The UI has three
views and one panel, which doesn't justify a toolchain. Anyone can open `app.js` and follow it, and
`python -m newsrag serve` is the only command needed.

### Design language

A monochrome interface modelled on Apple's product pages:

- **Type:** the system font stack (`-apple-system`, SF Pro on Apple devices), large tight headlines, slight negative letter-spacing. Article bodies use **New York** (`ui-serif`), Apple News' serif.
- **Colour:** black, white and greys only (`#1d1d1f` ink, `#6e6e73` / `#86868b` secondary, `#f5f5f7` surfaces). **Dark mode** follows the system automatically.
- **Surfaces:** frosted-glass navigation bar (`backdrop-filter`), white cards with soft shadows and 18–28 px radii, pill-shaped search and chips, a segmented control.
- **Motion:** gentle rise-in on cards, lift on hover, a sliding article sheet. All of it is disabled under `prefers-reduced-motion`.

### Views (hash-routed)

| Route | View |
|---|---|
| `#/` | **Ask**: hero, search, example questions, archive stats |
| `#/?q=…` | the answer: intent and date tags, formatted answer with clickable citation chips, sources list, story cards. Shareable and reload-safe. |
| `#/stories` (`?filter=ongoing\|dormant`) | **Stories** grid with status, dates, summary, counts |
| `#/story/E0006` | **Story**: title, summary, facts, key names, vertical **timeline** of developments with their articles, related stories |
| (panel) | **Article reader**: paper, dateline, "reports events of …", serif body, wire-copy note, link to its story |

Clicking a citation chip scrolls to and highlights its source. Clicking a source opens the article.

### Safety and accessibility

- Every server value is HTML-escaped before rendering. The answer's light markdown (paragraphs, nested bullets, bold, italic, `[S#]`) is converted *after* escaping, so article or model text can't inject markup.
- Semantic landmarks, labelled controls, visible focus rings, `Escape` closes the reader, and focus returns to where it was.

---

## 17. Command line

```
python -m newsrag ingest [--file F]   ingest a JSON file in the contract format (default: sample)
python -m newsrag reset               delete the database
python -m newsrag events              list events + relations
python -m newsrag timeline E0003      one event's timeline with every article
python -m newsrag ask "…" [--show-context] [--no-sources]
python -m newsrag eval                linking quality against data/sample/eval_labels.json
python -m newsrag serve [--host H] [--port P]   API + web UI
```

`--show-context` prints exactly what the model sees. It is the fastest way to debug a bad answer:
check whether the right sources were retrieved before blaming the model.

---

## 18. Configuration

Environment variables, or a `.env` file in the project root (see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | (none) | Google AI Studio key. Without it the system runs offline. |
| `NEWSRAG_ANSWER_MODEL` | `gemini-3.5-flash-lite` | Model for planning, story selection and answers |
| `NEWSRAG_EXTRACT_MODEL` | `gemini-3.5-flash-lite` | Model for extraction and linking decisions |
| `NEWSRAG_EMBED_MODEL` | `gemini-embedding-001` | Embedding model |
| `NEWSRAG_EMBED_DIM` | `768` | Embedding size (changing it requires `reset` + `ingest`) |
| `NEWSRAG_RPM` | `10` | Max generation calls per 60 s. Set it to your tier's limit. |
| `NEWSRAG_MODE` | `auto` | `offline` forces the fallbacks even with a key |
| `NEWSRAG_DB` | `data/newsrag.db` | Database path |

Linking and retrieval thresholds are module constants at the top of `linking.py` and `retrieval.py`,
each with a comment explaining it.

---

## 19. Testing, evaluation and CI

**Tests** (`tests/test_pipeline.py`, offline, under a second): schema validation, idempotent
re-ingest, duplicate detection, multi-day grouping, *same minister, different event*, *same
place, different event*, conflicting same-day reports sharing a development, chronological timelines,
the cyclone ↔ satellite relation, *as-of* exclusion, *latest* selection, date questions using event
dates, and person questions spanning stories.

**Linking evaluation** (`python -m newsrag eval`):

- **Purity:** share of each predicted event's articles that belong to its majority true story.
- **Pairwise precision / recall / F1:** over every article pair, "same event?" predicted vs true. Precision drops when stories are wrongly merged, recall when they are wrongly split.
- **Duplicates detected**, plus a list of any split or merged stories.

**CI** (`.github/workflows/tests.yml`): every push and pull request runs the tests offline on Python 3.12. No secrets needed.

---

## 20. Performance, cost and scaling

**Free-tier usage on the sample (23 articles):**

| Step | Gemini calls |
|---|---|
| Extraction | 23 |
| Borderline event / development checks | a handful |
| Event summaries | 7 |
| Relation typing | 1 per related pair |
| Embeddings | 23 batch calls |
| **Per question** | 3 generation + 1 embedding, about 6 s end to end |

Re-ingesting is free for known articles (they are skipped).

**Where it stops scaling, and the fix:**

| Component | Fine up to | Then |
|---|---|---|
| Vector search (NumPy brute force, in memory) | ~100k chunks | pgvector / Qdrant with an HNSW index |
| BM25 (in memory, rebuilt at start-up) | ~100k chunks | PostgreSQL full-text search or Elasticsearch |
| Duplicate check (pairwise shingles in a ±2-day window) | a few thousand articles per day | MinHash + LSH |
| Event scoring (every event within 45 days) | thousands of active events | pre-filter candidates by shared entity or ANN on centroids |
| SQLite (single writer) | one ingest process | PostgreSQL |
| One extraction call per article | free-tier daily quota | batch several articles per call, or a paid tier |

---

## 21. Design decisions

| Decision | Why |
|---|---|
| **Events as first-class records**, not just "similar documents" | Questions about news are mostly about stories over time. Clustering at query time can't give stable timelines, cross-event relations or citations to a development. |
| **Score + LLM verification**, not LLM-only linking | Numbers decide the clear cases cheaply and explainably. The LLM handles only the ambiguous middle, which keeps calls low and keeps results stable across reruns. |
| **Entities weighted by IDF** | "Navapur" appears everywhere and says nothing. "Shrinath Infra Projects" appears in one story and says everything. |
| **Baseline-rescaled cosine** | Makes thresholds portable across embedding models. Without it, every model swap would need retuning. |
| **RRF fusion** | Combines BM25 and cosine without calibrating their scales. |
| **LLM picks the events** | Rank-based scores can't say "irrelevant". One extra call fixed every wrong-story case found in testing. |
| **No LangChain / LlamaIndex** | The interesting logic (linking, temporal filters, event selection) is custom anyway. Frameworks would add abstraction without removing code, and make the flow harder to follow. |
| **Own BM25** | Thirty lines, no dependency, and it works on the exact tokenizer used everywhere else. |
| **SQLite first** | See [§7](#7-storage-sqlite). Every table maps 1:1 onto PostgreSQL. |
| **Offline fallbacks everywhere** | Tests and CI need no key, and an LLM outage degrades quality instead of failing. |
| **Vanilla web UI** | Three views don't justify a build pipeline. |

---

## 22. Limitations and roadmap

**Known limitations**

- Thresholds were tuned on the 23-article sample. Real newspapers (longer stories, more overlap, OCR noise) need a larger labelled set and retuning.
- Events are never split or merged after creation. An early mistake persists until `reset`.
- The heuristic entity extractor is English-only and crude. Gemini extraction is much better.
- The server loads its index at start-up and doesn't pick up new articles until restarted.
- Status (`ongoing` / `dormant`) is a 7-day rule, not a judgement about whether a story has concluded.

**Roadmap**

1. Implement `WebNewsSource` (port the IN-News crawler) and `EPaperPdfSource`.
2. Build a labelled set from real papers. Track `eval` over time.
3. A periodic consolidation pass: merge events with high centroid and entity overlap, split events whose developments drift apart.
4. Move to PostgreSQL + pgvector when the corpus outgrows a laptop.
5. Multilingual support (Hindi and regional papers): the Gemini extractor and embeddings already handle many languages; the heuristics don't.
6. Incremental index refresh in the API instead of a restart.

---

## 23. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Database was built with embedder 'hashing:2048' but 'gemini:…' is active` | You added or removed a key after ingesting. Run `python -m newsrag reset` and `python -m newsrag ingest`. |
| `404 NOT_FOUND … model … no longer available` | The model was retired. List current models with `python -c "from newsrag import llm; [print(m.name) for m in llm.client().models.list()]"`, then set `NEWSRAG_ANSWER_MODEL` / `NEWSRAG_EXTRACT_MODEL`. |
| Repeated `Gemini 503, retrying` | Free-tier demand spike. Retries usually succeed. Otherwise wait, or switch model. |
| `429` / slow ingestion | Rate limit. Lower `NEWSRAG_RPM`, or keep it at your tier's real limit. |
| Answer cites the wrong story | Run `ask "…" --show-context` to see whether retrieval or generation is at fault. Check `events` and `timeline` for a linking problem. |
| Two stories wrongly merged / split | `python -m newsrag timeline <id>` and the `link_method` / `link_score` columns in `article_links` show why. Adjust the constants in `linking.py` and re-run `eval`. |
| New articles don't appear in the web UI | Restart `serve`, since the index is loaded at start-up. |
