"""Plain-text utilities: tokenizing, chunking, shingles, BM25 and a heuristic entity extractor."""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers him his how i if in into is it its itself just me more most my no nor not now
of off on once only or other our out over own same she should so some such than that the their them
then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your said says say on monday tuesday wednesday thursday friday
saturday sunday new one two three four five six seven eight nine ten percent per cent
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-\.]*[A-Za-z0-9]|[A-Za-z0-9]")


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = [t.lower().strip(".") for t in _TOKEN_RE.findall(text)]
    if keep_stopwords:
        return toks
    return [t for t in toks if t and t not in STOPWORDS]


def chunk_article(headline: str, text: str, max_words: int = 160) -> list[str]:
    """Paragraph-aware chunks. Each chunk is prefixed with the headline so it stays
    self-describing when retrieved on its own."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], []
    count = 0
    for para in paragraphs:
        words = len(para.split())
        if current and count + words > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(para)
        count += words
    if current:
        chunks.append(" ".join(current))
    return [f"{headline}. {c}" for c in chunks] or [headline]


def shingles(text: str, n: int = 5) -> set[str]:
    toks = tokenize(text, keep_stopwords=True)
    return {" ".join(toks[i:i + n]) for i in range(max(len(toks) - n + 1, 1))}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# --- heuristic entities (offline fallback for the Gemini extractor) -------------------

_CAP_SEQ = re.compile(
    r"\b(?:(?:Dr|Justice|Mr|Ms|Mrs)\.\s)?"
    r"(?:[A-Z][a-zA-Z0-9\-]+|[A-Z]\.)(?:\s+(?:of\s+the\s+|of\s+|[A-Z][a-zA-Z0-9\-]+|[A-Z]\.))*"
)
_ENTITY_STOP = {"The", "A", "An", "He", "She", "It", "They", "We", "His", "Her", "Its", "Their", "This", "That",
                "Under", "Every", "Two", "Three", "Four", "Five", "Six", "Rescue", "Police", "Residents",
                "Opposition", "Chasing", "Applicants", "Shares", "Net", "Power", "Long", "Hundreds", "Bowing",
                "Agency", "Smart", "Students", "Fishermen", "Rail", "January", "February", "November", "December",
                "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Front", "Page", "PWS",
                "NAVAPUR", "Disaster", "Chief", "Urban", "Development", "Minister", "Managing", "Municipal"}
_TITLES = re.compile(r"^(?:Urban Development Minister|Chief Minister|Opposition leader|Managing director|"
                     r"Disaster Management Commissioner|Municipal Commissioner|Agency chairperson|Chairperson|"
                     r"Navapur Municipal Commissioner|NMRC managing director|Minister)\s+", re.I)


def heuristic_entities(text: str) -> list[str]:
    """Capitalised-phrase extraction. Crude, but good enough for offline linking."""
    found: Counter = Counter()
    for sentence in re.split(r"(?<=[a-z0-9\)][.!?])\s+|(?<=[.!?]\")\s+|\n+", text):
        for m in _CAP_SEQ.finditer(sentence):
            phrase = _TITLES.sub("", m.group(0).strip())
            words = phrase.split()
            while words and words[0] in _ENTITY_STOP:
                words = words[1:]
            while words and words[-1] in {"of", "the"}:
                words = words[:-1]
            if not words:
                continue
            phrase = " ".join(words)
            if len(phrase.replace(".", "")) < 3 or phrase.isdigit():
                continue
            found[phrase] += 1
    return [e for e, _ in found.most_common(25)]


def normalize_entity(e: str) -> str:
    e = re.sub(r"^(?:dr|justice|mr|ms|mrs)\.?\s+", "", e.strip().lower())
    e = re.sub(r"\s+", " ", e)
    return e


# --- BM25 ------------------------------------------------------------------------------

class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.docs, self.lens):
            s = 0.0
            for q in query:
                f = tf.get(q)
                if not f:
                    continue
                s += self.idf[q] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out.append(s)
        return out
