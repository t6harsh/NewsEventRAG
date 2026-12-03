"""Loads articles from a JSON file in the finalized format. Used for the sample
dataset now, and for any extraction job that dumps its output to JSON later."""
from __future__ import annotations

import json
from pathlib import Path

from ..config import ROOT
from ..models import Article
from .base import NewspaperSource

SAMPLE_PATH = ROOT / "data" / "sample" / "articles.json"


class JsonFileSource(NewspaperSource):
    name = "json"

    def __init__(self, path: Path | str = SAMPLE_PATH):
        self.path = Path(path)

    def fetch(self, **kwargs):
        data = json.loads(self.path.read_text(encoding="utf-8"))
        records = data["articles"] if isinstance(data, dict) else data
        for rec in records:
            yield Article.from_dict(rec)
