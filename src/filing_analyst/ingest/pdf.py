"""PDF text extraction, one record per page.

Page boundaries are kept because retrieval is scored at page level against
FinanceBench's evidence pages, and because answers cite pages. Parsed pages
are cached as JSON Lines next to the PDFs, so chunking experiments don't
re-parse hundreds of filings.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import pypdfium2 as pdfium

PARSER_VERSION = 1  # bump when extraction changes what a page holds; it keys cached indexes (D-034)

_TRAILING_SPACE = re.compile(r"[ \t]+\n")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")
# PDFium is not thread-safe, and the answer runner builds contexts from a
# thread pool: parse one PDF at a time.
_PDFIUM_LOCK = threading.Lock()


@dataclass(frozen=True)
class Page:
    index: int  # 0-based position in the PDF
    text: str


def normalize(text: str) -> str:
    """Normalize line endings and blank space; keep line breaks, since tables depend on them."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _TRAILING_SPACE.sub("\n", text)
    return _MANY_BLANK_LINES.sub("\n\n", text).strip()


def extract_pages(path: Path) -> list[Page]:
    with _PDFIUM_LOCK:
        return _extract_pages(path)


def _extract_pages(path: Path) -> list[Page]:
    pdf = pdfium.PdfDocument(path)
    try:
        pages = []
        for i in range(len(pdf)):
            page = pdf[i]
            textpage = page.get_textpage()
            try:
                pages.append(Page(index=i, text=normalize(textpage.get_text_bounded())))
            finally:
                textpage.close()
                page.close()
        return pages
    finally:
        pdf.close()


def load_or_parse(
    pdf_path: Path, cache_dir: Path, extract: Callable[[Path], list[Page]] | None = None
) -> list[Page]:
    """Pages of a document, parsed once and cached as JSON Lines in `cache_dir`.

    `extract` defaults to PDF extraction; the EDGAR HTML parser passes its own.
    """
    cache = cache_dir / f"{pdf_path.stem}.jsonl"
    if cache.exists() and cache.stat().st_mtime >= pdf_path.stat().st_mtime:
        return [Page(**json.loads(line)) for line in cache.read_text(encoding="utf-8").splitlines()]
    pages = (extract or extract_pages)(pdf_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Write then rename, so a concurrent reader never sees a half-written cache.
    tmp = cache.with_name(f"{cache.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(
        "\n".join(json.dumps(asdict(p), ensure_ascii=False) for p in pages), encoding="utf-8"
    )
    os.replace(tmp, cache)
    return pages
