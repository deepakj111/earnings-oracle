"""Narrative / unanswerable candidates: mechanical checks, model review, what enters the eval."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from filing_analyst.datasets.edgar_narrative import (
    FIELDS,
    Candidate,
    as_question,
    check_candidate,
    fingerprint,
    load_candidates,
    unsupported,
    verified_questions,
)
from filing_analyst.evals.review_candidates import context, decide, review

PAGES = ["Cover", "We had approximately 42,000\nemployees in 38 countries.", "Risk factors"]


def candidate(**kw: object) -> Candidate:
    base: dict[str, object] = dict(
        id="x", doc_name="NVIDIA_2026_10K", kind="narrative", question="Q?",
        answer="About 42,000 employees.", evidence_pages=(1,),
        quote="approximately 42,000 employees", absent="", note="",
    )  # fmt: skip
    return Candidate(**{**base, **kw})  # type: ignore[arg-type]


def test_quote_must_be_on_the_stated_page_ignoring_line_breaks() -> None:
    assert check_candidate(candidate(), PAGES) == []
    [problem] = check_candidate(candidate(evidence_pages=(2,)), PAGES)
    assert problem.startswith("quote not found on pages [2]")


def test_every_quote_line_must_be_on_an_evidence_page() -> None:
    both = candidate(quote="approximately 42,000 employees\nin 38 countries")
    assert check_candidate(both, PAGES) == []
    one_missing = candidate(quote="approximately 42,000 employees\nin 40 countries")
    expected = "quote not found on pages [1]: 'in 40 countries'"
    assert check_candidate(one_missing, PAGES) == [expected]


def test_absence_claims_are_checked_across_the_whole_filing() -> None:
    absent = dict(kind="unanswerable", quote="", evidence_pages=(), answer="Not disclosed.")
    assert check_candidate(candidate(**absent, absent=r"Brazil"), PAGES) == []
    fails = candidate(**absent, absent=r"\d+ countries")
    assert check_candidate(fails, PAGES) == ["`absent` pattern matches pages [1]"]


def test_answer_numbers_and_names_must_come_from_the_quotes_or_question() -> None:
    stated = candidate(
        answer="About 42,000 employees in 38 countries.",
        quote="approximately 42,000 employees in 38 countries",
    )
    assert unsupported(stated) == []
    assert unsupported(candidate(answer="About 45,000 employees.")) == ["number 45000"]
    named = candidate(answer="Two: Compute & Networking, and Graphics.",
                      quote='segments are "Compute & Networking" and "Graphics."')  # fmt: skip
    assert unsupported(named) == []
    invented = candidate(answer="Mostly in the Graphics segment.")
    assert unsupported(invented) == ["name 'Graphics'"]
    # Facts named in the question count, and "10-K" is a document type, not a number.
    asked = candidate(question="What did the 2025 10-K say about Rubin?",
                      answer="The 2025 10-K says Rubin ships later.")  # fmt: skip
    assert unsupported(asked) == []


def test_kinds_need_their_evidence() -> None:
    assert "an unanswerable question needs an `absent` pattern" in check_candidate(
        candidate(kind="unanswerable", quote="", answer="Not disclosed."), PAGES
    )
    assert "a narrative question needs a quote and its page" in check_candidate(
        candidate(quote="", answer="Not disclosed."), PAGES
    )
    assert "unknown kind 'opinion'" in check_candidate(candidate(kind="opinion"), PAGES)


def test_review_pass_rules_by_kind() -> None:
    good = {"supported": True, "complete": True, "unambiguous": True, "answer_in_text": True}
    assert decide("narrative", good) == "pass"
    assert decide("narrative", {**good, "complete": False}) == "fail"
    assert decide("unanswerable", {**good, "answer_in_text": False}) == "pass"
    assert decide("unanswerable", good) == "fail"  # the filing does answer it
    assert decide("false_premise", {**good, "complete": False}) == "pass"
    assert decide("false_premise", {**good, "unambiguous": False}) == "fail"


def test_unanswerable_questions_are_reviewed_against_the_whole_filing() -> None:
    assert "page 2" not in context(candidate(), PAGES)
    full = context(candidate(kind="unanswerable", evidence_pages=()), PAGES)
    assert all(f"page {i}" in full for i in range(3))


class FakeLLM:
    def __init__(self, text: str) -> None:
        self.text, self.prompts = text, []  # type: ignore[var-annotated]

    def generate(self, prompt: str, **kw: Any) -> SimpleNamespace:
        self.prompts.append(prompt)
        return SimpleNamespace(text=self.text, input_tokens=100, output_tokens=20)


def test_review_records_the_verdict_and_fails_loudly_on_bad_output() -> None:
    verdict = {"supported": True, "complete": True, "unambiguous": True,
               "answer_in_text": True, "issues": ""}  # fmt: skip
    llm = FakeLLM(json.dumps(verdict))
    row = review(candidate(), PAGES, llm, "reviewer")  # type: ignore[arg-type]
    assert row["verdict"] == "pass" and row["input_tokens"] == 100
    assert "42,000" in llm.prompts[0] and "Proposed answer: About 42,000" in llm.prompts[0]
    with pytest.raises(RuntimeError, match="unparseable"):
        review(candidate(), PAGES, FakeLLM("not json"), "reviewer")  # type: ignore[arg-type]


def write_candidates(path: Path, answers: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for i, answer in enumerate(answers):
            w.writerow(
                [f"q{i}", "NVIDIA_2026_10K", "narrative", "Q?", answer, "1;3", "quote", "", ""]
            )


def results(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(json.dumps({"candidates": rows}))
    return path


def test_only_candidates_passing_both_checks_enter_the_eval(tmp_path: Path) -> None:
    path = tmp_path / "candidates.csv"
    write_candidates(path, ["A"] * 4)
    cands = load_candidates(path)
    assert cands[0].evidence_pages == (1, 3)
    fp = {c.id: fingerprint(c) for c in cands}
    checked, reviewed = tmp_path / "check.json", tmp_path / "review.json"
    assert verified_questions(path, checked, reviewed) == []  # nothing reviewed yet
    problems = {"q0": [], "q1": ["quote not found"], "q2": [], "q3": []}
    verdicts = {"q0": "pass", "q1": "pass", "q2": "fail", "q3": "pass"}
    results(checked, [{"id": i, "fingerprint": fp[i], "problems": p} for i, p in problems.items()])
    results(reviewed, [{"id": i, "fingerprint": fp[i], "verdict": v} for i, v in verdicts.items()])
    assert [q.id for q in verified_questions(path, checked, reviewed)] == ["q0", "q3"]


def test_a_candidate_edited_after_passing_loses_its_verdict(tmp_path: Path) -> None:
    path = tmp_path / "candidates.csv"
    write_candidates(path, ["About 42,000 employees."])
    [c] = load_candidates(path)
    checked = results(
        tmp_path / "check.json", [{"id": "q0", "fingerprint": fingerprint(c), "problems": []}]
    )
    reviewed = results(
        tmp_path / "review.json", [{"id": "q0", "fingerprint": fingerprint(c), "verdict": "pass"}]
    )
    assert [q.id for q in verified_questions(path, checked, reviewed)] == ["q0"]
    write_candidates(path, ["About 45,000 employees."])  # edited after both checks ran
    assert verified_questions(path, checked, reviewed) == []


def test_evidence_matching_reads_edgar_pages_for_non_gold_pages(tmp_path: Path) -> None:
    from filing_analyst.evals.evidence import EvidenceMatcher

    quote = (  # long enough (15+ distinct tokens) for snippet coverage, not just the gold page
        "As of the end of fiscal year 2026, we had approximately 42,000 employees in 38 "
        "countries; 31,000 were engaged in research and development"
    )
    pages = {"NVIDIA_2026_10K": ["Cover", "Other text", f"Human capital. We had {quote}."]}
    matcher = EvidenceMatcher(tmp_path / "no-financebench-here", pages=pages.__getitem__)
    q = as_question(candidate(quote=quote, evidence_pages=(1,)))
    assert matcher.relevant(("NVIDIA_2026_10K", 1), q.evidence)  # the gold page
    assert matcher.relevant(("NVIDIA_2026_10K", 2), q.evidence)  # same passage, other page
    assert not matcher.relevant(("NVIDIA_2026_10K", 0), q.evidence)
