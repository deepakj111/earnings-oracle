"""Narrative / unanswerable candidates: quotes must be on their page, absences must hold."""

from __future__ import annotations

import csv
from pathlib import Path

from finrag.datasets.edgar_narrative import (
    FIELDS,
    Candidate,
    as_question,
    check_candidate,
    load_candidates,
    verified_questions,
)

PAGES = ["Cover", "We had approximately 42,000\nemployees in 38 countries.", "Risk factors"]


def candidate(**kw: object) -> Candidate:
    base: dict[str, object] = dict(
        id="x", doc_name="NVIDIA_2026_10K", kind="narrative", question="Q?", answer="A",
        evidence_pages=(1,), quote="approximately 42,000 employees", absent="", verified="",
        verified_by="", verified_on="", note="",
    )  # fmt: skip
    return Candidate(**{**base, **kw})  # type: ignore[arg-type]


def test_quote_must_be_on_the_stated_page_ignoring_line_breaks() -> None:
    assert check_candidate(candidate(), PAGES) == []
    [problem] = check_candidate(candidate(evidence_pages=(2,)), PAGES)
    assert problem.startswith("quote not found on pages [2]")


def test_absence_claims_are_checked_across_the_whole_filing() -> None:
    holds = candidate(kind="unanswerable", quote="", evidence_pages=(), absent=r"Brazil")
    assert check_candidate(holds, PAGES) == []
    fails = candidate(kind="unanswerable", quote="", evidence_pages=(), absent=r"\d+ countries")
    assert check_candidate(fails, PAGES) == ["`absent` pattern matches pages [1]"]


def test_kinds_need_their_evidence() -> None:
    assert "an unanswerable question needs an `absent` pattern" in check_candidate(
        candidate(kind="unanswerable", quote=""), PAGES
    )
    assert "a narrative question needs a quote and its page" in check_candidate(
        candidate(quote=""), PAGES
    )
    assert "unknown kind 'opinion'" in check_candidate(candidate(kind="opinion"), PAGES)


def test_only_verified_candidates_become_questions(tmp_path: Path) -> None:
    path = tmp_path / "candidates.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for i, verified in enumerate(["yes", "", "no", "edited"]):
            w.writerow([f"q{i}", "NVIDIA_2026_10K", "narrative", "Q?", "A", "1;3",
                        "quote", "", verified, "", "", ""])  # fmt: skip
    assert load_candidates(path)[0].evidence_pages == (1, 3)
    questions = verified_questions(path)
    assert [q.id for q in questions] == ["q0", "q3"]
    assert [(e.doc_name, e.page_num) for e in questions[0].evidence] == [
        ("NVIDIA_2026_10K", 1),
        ("NVIDIA_2026_10K", 3),
    ]


def test_every_quote_line_must_be_on_an_evidence_page() -> None:
    both = candidate(quote="approximately 42,000 employees\nin 38 countries")
    assert check_candidate(both, PAGES) == []
    one_missing = candidate(quote="approximately 42,000 employees\nin 40 countries")
    assert check_candidate(one_missing, PAGES) == [
        "quote not found on pages [1]: 'in 40 countries'"
    ]


def test_evidence_matching_reads_edgar_pages_for_non_gold_pages(tmp_path: Path) -> None:
    from finrag.evals.evidence import EvidenceMatcher

    quote = (  # long enough (15+ distinct tokens) for snippet coverage, not just the gold page
        "As of the end of fiscal year 2026, we had approximately 42,000 employees in 38 "
        "countries; 31,000 were engaged in research and development"
    )
    pages = {"NVIDIA_2026_10K": ["Cover", "Other text", f"Human capital. We had {quote}."]}
    matcher = EvidenceMatcher(tmp_path / "no-financebench-here", pages=pages.__getitem__)
    [q] = [as_question(candidate(quote=quote, evidence_pages=(1,))) for _ in range(1)]
    assert matcher.relevant(("NVIDIA_2026_10K", 1), q.evidence)  # the gold page
    assert matcher.relevant(("NVIDIA_2026_10K", 2), q.evidence)  # same passage, other page
    assert not matcher.relevant(("NVIDIA_2026_10K", 0), q.evidence)
