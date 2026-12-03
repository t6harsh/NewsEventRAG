"""Settings, read from environment variables (or a .env file in the project root)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:  # optional
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    # Gemini 3.5 Flash-Lite (free tier) does both the per-article extraction calls
    # and the final answers. Embeddings use gemini-embedding-001.
    answer_model: str = _env("NEWSRAG_ANSWER_MODEL", "gemini-3.5-flash-lite")
    extract_model: str = _env("NEWSRAG_EXTRACT_MODEL", "gemini-3.5-flash-lite")
    embed_model: str = _env("NEWSRAG_EMBED_MODEL", "gemini-embedding-001")
    embed_dim: int = int(_env("NEWSRAG_EMBED_DIM", "768"))
    # Free tier is ~10-15 requests/minute for generation models.
    requests_per_minute: int = int(_env("NEWSRAG_RPM", "10"))
    # "auto" = Gemini if a key is set, otherwise offline fallbacks. "offline" forces fallbacks.
    mode: str = _env("NEWSRAG_MODE", "auto")
    db_path: Path = Path(_env("NEWSRAG_DB", str(ROOT / "data" / "newsrag.db")))

    @property
    def use_gemini(self) -> bool:
        return self.mode != "offline" and bool(self.gemini_api_key)


settings = Settings()
