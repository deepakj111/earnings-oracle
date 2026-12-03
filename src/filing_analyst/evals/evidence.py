"""Evidence-level relevance: does a retrieved page contain the gold evidence text?

FinanceBench names one gold page in one filing, but filings repeat each
other: an annual report wraps the 10-K, an earnings release repeats the
statements, and each 10-K carries prior years. A strict page match counts
retrieving the same evidence from a duplicate source as a miss. This
matcher counts a page as relevant when it contains at least 80% of the
evidence snippet's distinct tokens. Snippets too short for that to be
meaningful fall back to the strict gold page.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from filing_analyst.datasets.financebench import Evidence, pdf_path
from filing_analyst.evals.metrics import (
    EVIDENCE_COVERAGE,
    MIN_EVIDENCE_TOKENS,
    PageRef,
    coverage,
    tokens,
)
from filing_analyst.ingest.pdf import load_or_parse


class EvidenceMatcher:
    """`pages` reads a document's page texts; by default, FinanceBench's parsed PDFs.
    The EDGAR datasets pass their own reader, since their filings are HTML."""

    def __init__(self, root: Path, pages: Callable[[str], list[str]] | None = None) -> None:
        self._root = root
        self._pages = pages or self._financebench_pages

    def _financebench_pages(self, doc_name: str) -> list[str]:
        return [
            p.text for p in load_or_parse(pdf_path(doc_name, self._root), self._root / "parsed")
        ]

    @lru_cache(maxsize=200_000)  # noqa: B019 (one long-lived matcher per run)
    def _page_tokens(self, doc_name: str, page: int) -> frozenset[str]:
        try:
            pages = self._pages(doc_name)
        except (FileNotFoundError, KeyError):
            # An agent cites filings in its own words; one that isn't on disk is simply
            # not evidence, and must not fail the question being scored.
            return frozenset()
        return frozenset(tokens(pages[page])) if 0 <= page < len(pages) else frozenset()

    def relevant(self, ref: PageRef, evidence: tuple[Evidence, ...]) -> bool:
        for ev in evidence:
            if ref == (ev.doc_name, ev.page_num):
                return True
            ev_tokens = tokens(ev.text)
            if len(ev_tokens) < MIN_EVIDENCE_TOKENS:
                continue
            if coverage(ev_tokens, set(self._page_tokens(*ref))) >= EVIDENCE_COVERAGE:
                return True
        return False
