"""Source interface. Every way of getting newspaper content implements `fetch()` and
yields `Article` records in the finalized format (schema/article.schema.json)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from ..models import Article


class NewspaperSource(ABC):
    name: str = "base"

    @abstractmethod
    def fetch(self, **kwargs) -> Iterable[Article]:
        """Yield validated Article objects."""
