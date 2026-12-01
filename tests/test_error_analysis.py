"""Error analysis: outcome patterns, calibration stats, and no miss left without a cause."""

from __future__ import annotations

from typing import Any

import pytest

from filing_analyst.evals.error_analysis import analyse, auto_tag, read_causes


def row(qid: str, label: str, in_context: float = 1.0, cites: float = 1.0) -> dict[str, Any]:
    return {"id": qid, "label": label, "question_type": "metrics-generated",
            "evidence_in_context": in_context, "cites_evidence": cites}  # fmt: skip


RUNS = {
    "closed_book": {"q1": row("q1", "incorrect", 0), "q2": row("q2", "declined", 0),
                    "q3": row("q3", "correct", 0)},
    "oracle": {"q1": row("q1", "correct"), "q2": row("q2", "correct"), "q3": row("q3", "correct")},
    "rag": {"q1": row("q1", "correct", 0, 0), "q2": row("q2", "declined", 0, 0),
            "q3": row("q3", "incorrect")},
}  # fmt: skip
CAUSES = [
    {"id": "q2", "run": "rag", "cause": "retrieval_miss_vocabulary", "explanation": "..."},
    {"id": "q3", "run": "rag", "cause": "gold_error", "explanation": "..."},
]


def test_auto_tags() -> None:
    assert auto_tag(row("q", "declined", 0)) == "retrieval_miss"
    assert auto_tag(row("q", "declined", 1)) == "declined_with_evidence"
    assert auto_tag(row("q", "incorrect", 1)) == "wrong_with_evidence"
    assert auto_tag(row("q", "unjudged", 1)) == "unjudged"


def test_patterns_stats_and_causes() -> None:
    out = analyse(RUNS, CAUSES)
    assert out["runs"] == ["closed_book", "oracle", "rag"]
    assert out["patterns"] == {"icc": 1, "dcd": 1, "cci": 1}
    assert out["per_run"]["closed_book"]["wrong_when_answered"] == 0.5  # 1 of 2 answered
    assert out["per_run"]["rag"]["correct_without_gold_evidence"] == ["q1"]
    assert out["per_run"]["rag"]["correct_citing_evidence"] == "0/1"
    assert out["causes_per_run"]["rag"] == {"retrieval_miss_vocabulary": 1, "gold_error": 1}
    assert {m["auto_tag"] for m in out["misses"]} == {"retrieval_miss", "wrong_with_evidence"}


def test_every_miss_needs_a_cause() -> None:
    with pytest.raises(SystemExit, match="q3:rag"):
        analyse(RUNS, CAUSES[:1])


def test_causes_for_correct_answers_are_rejected() -> None:
    stale = [*CAUSES, {"id": "q1", "run": "oracle", "cause": "gold_error", "explanation": ""}]
    with pytest.raises(SystemExit, match="q1:oracle"):
        analyse(RUNS, stale)


def test_a_causes_row_with_an_unquoted_comma_is_rejected() -> None:
    good = ["id,run,cause,explanation", 'a,rag,context_budget,"fits in 2,000 words"']
    assert read_causes(good)[0]["explanation"] == "fits in 2,000 words"
    with pytest.raises(SystemExit, match="quote the explanation"):
        read_causes(["id,run,cause,explanation", "a,rag,context_budget,fits in 2,000 words"])
