"""Google Gemini client (free API tier) with rate limiting, retries and JSON output.

Get a free key at https://aistudio.google.com/apikey and put it in .env as
GEMINI_API_KEY=... . Without a key every caller falls back to offline logic,
so the whole pipeline can still be tested.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from collections import deque
import time

from .config import settings

log = logging.getLogger("newsrag.llm")


class LLMUnavailable(RuntimeError):
    pass


class _RateLimiter:
    """Sliding 60-second window: at most `per_minute` calls in any minute. Short bursts
    (the 3 calls behind one question) go through immediately; long runs (ingesting
    hundreds of articles) are paced to the quota."""

    def __init__(self, per_minute: int):
        self.per_minute = max(per_minute, 1)
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            while True:
                now = time.monotonic()
                while self._calls and now - self._calls[0] >= 60:
                    self._calls.popleft()
                if len(self._calls) < self.per_minute:
                    self._calls.append(now)
                    return
                time.sleep(60 - (now - self._calls[0]) + 0.05)


_client = None
_gen_limiter = _RateLimiter(settings.requests_per_minute)
_embed_limiter = _RateLimiter(60)
_NO_JSON_MODE: set[str] = set()  # models that refused response_mime_type=application/json


def available() -> bool:
    return settings.use_gemini


def client():
    global _client
    if not available():
        raise LLMUnavailable("No GEMINI_API_KEY set (or NEWSRAG_MODE=offline)")
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


def _with_retries(fn, limiter: _RateLimiter, attempts: int = 5):
    from google.genai import errors

    delay = 8.0
    for attempt in range(attempts):
        limiter.wait()
        try:
            return fn()
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            retryable = code in (429, 500, 502, 503, 504)
            if not retryable or attempt == attempts - 1:
                raise
            log.warning("Gemini %s, retrying in %.0fs", code, delay)
            time.sleep(delay)
            delay = min(delay * 2, 60)


def generate(prompt: str, *, system: str | None = None, model: str | None = None,
             temperature: float = 0.2, max_tokens: int = 2048, json_mode: bool = False) -> str:
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        max_output_tokens=max_tokens,
        response_mime_type="application/json" if json_mode else None,
    )
    model = model or settings.answer_model
    resp = _with_retries(
        lambda: client().models.generate_content(model=model, contents=prompt, config=config),
        _gen_limiter,
    )
    return (resp.text or "").strip()


def generate_json(prompt: str, *, system: str | None = None, model: str | None = None,
                  max_tokens: int = 2048) -> dict | list:
    from google.genai import errors

    model = model or settings.extract_model
    use_json_mode = model not in _NO_JSON_MODE
    try:
        text = generate(prompt, system=system, model=model, temperature=0.0,
                        max_tokens=max_tokens, json_mode=use_json_mode)
    except errors.ClientError as exc:
        if not use_json_mode or getattr(exc, "code", None) != 400:
            raise
        # some models (e.g. Gemma) reject response_mime_type: ask for JSON in the prompt instead
        log.info("%s rejected JSON mode; falling back to prompted JSON", model)
        _NO_JSON_MODE.add(model)
        text = generate(prompt + "\n\nRespond with only the JSON object, no other text.", system=system,
                        model=model, temperature=0.0, max_tokens=max_tokens)
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        if match:
            return json.loads(match.group(1))
        raise


def embed(texts: list[str], task_type: str) -> list[list[float]]:
    """task_type: RETRIEVAL_DOCUMENT for stored text, RETRIEVAL_QUERY for questions."""
    from google.genai import types

    out: list[list[float]] = []
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=settings.embed_dim)
    for i in range(0, len(texts), 100):  # API batch limit is 100
        batch = texts[i:i + 100]
        resp = _with_retries(
            lambda: client().models.embed_content(model=settings.embed_model, contents=batch, config=config),
            _embed_limiter,
        )
        out.extend(e.values for e in resp.embeddings)
    return out
