"""PLACEHOLDER: the real newspaper extraction layer.

Nothing here runs yet. It marks where real data enters the system and what it
must produce. Whatever is implemented here only has to yield `Article` objects
(see schema/article.schema.json); ingestion, event linking and retrieval stay
the same.

Planned implementations:

1. WebNewsSource: newspaper websites.
   The IN-News project next door already does this (rag/crawler.py + rag/scraper.py:
   listing-page link discovery + trafilatura extraction for TOI / HT / The Hindu /
   Indian Express). Port it here and map its output onto Article:
       newspaper        <- source name
       publication_date <- trafilatura metadata.date (normalise to YYYY-MM-DD)
       headline         <- metadata.title
       article_text     <- extracted text
       url              <- url
       page_number      <- None (web articles have no page)
       source_type      <- "web"
       article_id       <- f"{paper_code}-{date}-{sha1(url)[:8]}"

2. EPaperPdfSource: digital e-paper PDFs.
   PyMuPDF (fitz) -> page blocks -> group blocks into articles by layout
   (headline font size, column boxes) -> Article with page_number filled and
   source_type "epaper_pdf". Articles that jump pages ("continued on p.7")
   should be stitched into one record.

3. ScanOcrSource: scanned / photographed pages.
   PaddleOCR (or Gemini vision on the page image) -> layout segmentation ->
   Article with source_type "scan_ocr" and extra={"ocr_confidence": ...}.

The publication date always comes from the paper; event_date is optional
(the Gemini extractor in newsrag/extract.py fills it in when it can).
"""
from __future__ import annotations

from .base import NewspaperSource


class WebNewsSource(NewspaperSource):
    name = "web"

    def fetch(self, **kwargs):
        raise NotImplementedError("Web scraping is not wired in yet. See module docstring.")


class EPaperPdfSource(NewspaperSource):
    name = "epaper_pdf"

    def __init__(self, pdf_path: str, newspaper: str, publication_date: str):
        self.pdf_path, self.newspaper, self.publication_date = pdf_path, newspaper, publication_date

    def fetch(self, **kwargs):
        raise NotImplementedError("E-paper PDF extraction is not implemented yet. See module docstring.")


class ScanOcrSource(NewspaperSource):
    name = "scan_ocr"

    def fetch(self, **kwargs):
        raise NotImplementedError("OCR extraction is not implemented yet. See module docstring.")
