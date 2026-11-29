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

from functools import lru_cache
from pathlib import Path

from finrag.datasets.financebench import Evidence, pdf_path
from finrag.evals.metrics import (
    EVIDENCE_COVERAGE,
    MIN_EVIDENCE_TOKENS,
    PageRef,
    coverage,
    tokens,
)
from finrag.ingest.pdf import load_or_parse


class EvidenceMatcher:
    def __init__(self, root: Path) -> None:
        self._root = root

    @lru_cache(maxsize=200_000)  # noqa: B019 (one long-lived matcher per run)
    def _page_tokens(self, doc_name: str, page: int) -> frozenset[str]:
        pages = load_or_parse(pdf_path(doc_name, self._root), self._root / "parsed")
        return frozenset(tokens(pages[page].text)) if page < len(pages) else frozenset()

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
