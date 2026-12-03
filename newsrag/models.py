"""The Article record: the contract between the extraction layer and the RAG system.

Mirrors schema/article.schema.json. Whatever the real newspaper extraction
layer turns into (web scraper, e-paper PDF parser, OCR on scans), it must
produce `Article` objects, and nothing downstream needs to change.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from datetime import date

SOURCE_TYPES = {"sample", "web", "epaper_pdf", "scan_ocr"}


class ArticleValidationError(ValueError):
    pass


def _check_date(value: str | None, name: str, required: bool) -> None:
    if value is None:
        if required:
            raise ArticleValidationError(f"{name} is required")
        return
    try:
        date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ArticleValidationError(f"{name} must be YYYY-MM-DD, got {value!r}") from exc


@dataclass
class Article:
    article_id: str
    newspaper: str
    publication_date: str
    headline: str
    article_text: str
    edition: str | None = None
    event_date: str | None = None
    page_number: int | None = None
    section: str | None = None
    subheadline: str | None = None
    byline: str | None = None
    url: str | None = None
    language: str = "en"
    source_type: str = "sample"
    extra: dict = field(default_factory=dict)

    def validate(self) -> "Article":
        for name in ("article_id", "newspaper", "headline", "article_text"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ArticleValidationError(f"{name} must be a non-empty string ({self.article_id})")
        _check_date(self.publication_date, "publication_date", required=True)
        _check_date(self.event_date, "event_date", required=False)
        if self.page_number is not None and (not isinstance(self.page_number, int) or self.page_number < 1):
            raise ArticleValidationError(f"page_number must be a positive int ({self.article_id})")
        if self.source_type not in SOURCE_TYPES:
            raise ArticleValidationError(f"source_type must be one of {sorted(SOURCE_TYPES)}")
        return self

    @classmethod
    def from_dict(cls, data: dict) -> "Article":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ArticleValidationError(f"unknown fields {sorted(unknown)} in {data.get('article_id')}")
        return cls(**data).validate()

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def effective_event_date(self) -> str:
        """Best guess of when the thing happened (falls back to the print date)."""
        return self.event_date or self.publication_date

    def citation(self) -> str:
        page = f", p.{self.page_number}" if self.page_number else ""
        return f"{self.newspaper}, {self.publication_date}{page}"
