"""A citation naming a filing that doesn't exist is not evidence, and not a crash."""

from __future__ import annotations

from pathlib import Path

from filing_analyst.datasets.financebench import Evidence
from filing_analyst.evals.evidence import EvidenceMatcher


def test_an_unknown_filing_or_page_is_not_relevant() -> None:
    def pages(doc: str) -> list[str]:
        if doc != "A":
            raise FileNotFoundError(doc)
        return ["net sales rose on higher volume across every segment this year"]

    matcher = EvidenceMatcher(Path("."), pages=pages)
    evidence = (Evidence("A", 0, "net sales rose on higher volume across every segment this year"),)
    assert matcher.relevant(("A", 0), evidence)
    assert not matcher.relevant(("MISSING_10K", 3), evidence)
    assert not matcher.relevant(("A", -1), evidence) and not matcher.relevant(("A", 9), evidence)
