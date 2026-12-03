"""Embedding backends. Gemini (`gemini-embedding-001`) when a key is set, otherwise a
dependency-free hashing embedder so tests run offline. The DB remembers which
backend built its vectors and refuses to mix them."""
from __future__ import annotations

import hashlib

import numpy as np

from . import llm
from .config import settings
from .text import tokenize


class Embedder:
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class GeminiEmbedder(Embedder):
    def __init__(self):
        self.name = f"gemini:{settings.embed_model}:{settings.embed_dim}"

    def embed_documents(self, texts):
        return _normalize(np.array(llm.embed(texts, "RETRIEVAL_DOCUMENT"), dtype=np.float32))

    def embed_query(self, text):
        return _normalize(np.array(llm.embed([text], "RETRIEVAL_QUERY"), dtype=np.float32))[0]


class HashingEmbedder(Embedder):
    """Unigrams + bigrams hashed into a fixed space, sublinear TF, L2-normalised.
    Not semantic, but deterministic and good enough to exercise the pipeline."""

    def __init__(self, dim: int = 2048):
        self.dim = dim
        self.name = f"hashing:{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:4], "little")
            v[h % self.dim] += 1.0 if "_" not in f else 0.5
        return np.log1p(v)

    def embed_documents(self, texts):
        return _normalize(np.stack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, text):
        return _normalize(self._vec(text)[None, :])[0]


def get_embedder() -> Embedder:
    return GeminiEmbedder() if llm.available() else HashingEmbedder()
