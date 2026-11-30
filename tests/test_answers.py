"""Answer-eval bookkeeping: the context word budget, the summary math, and
one-time loading of the shared index when questions run in parallel."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from finrag.evals import answers
from finrag.evals.answers import ContextBuilder, counts_as_correct, summarize, within_budget
from finrag.ingest.chunk import Chunk


def chunk(n_words: int, name: str = "c") -> Chunk:
    return Chunk(chunk_id=name, doc_name="DOC", page=0, text=" ".join(["w"] * n_words))


def test_budget_keeps_a_rank_prefix() -> None:
    chunks = [chunk(100, "a"), chunk(100, "b"), chunk(300, "c"), chunk(10, "d")]
    # "c" would overflow 250 words; "d" would fit but is not pulled forward.
    assert [c.chunk_id for c in within_budget(chunks, 250)] == ["a", "b"]


def test_budget_includes_an_exact_fit() -> None:
    assert len(within_budget([chunk(100), chunk(150)], 250)) == 2


def test_budget_always_keeps_the_first_chunk() -> None:
    assert [c.chunk_id for c in within_budget([chunk(500, "a"), chunk(5, "b")], 250)] == ["a"]
    assert within_budget([], 250) == []


def row(label: str, qtype: str = "metrics", tokens: int = 10, **kw: Any) -> dict[str, Any]:
    judged = label != "unjudged"
    return {
        "label": label,
        "question_type": qtype,
        "correct": 1.0 if label == "correct" else 0.0,
        "declined": 1.0 if label == "declined" else 0.0,
        "evidence_in_context": 1.0,
        "cites_evidence": 0.0,
        "context_words": 1000,
        "parse_failed": False,
        "gen_input_tokens": tokens,
        "gen_output_tokens": tokens,
        "judge_input_tokens": tokens if judged else 0,
        "judge_output_tokens": tokens if judged else 0,
        **kw,
    }


def test_summary_excludes_unjudged_answers() -> None:
    rows = [
        row("correct", "metrics"),
        row("correct", "novel"),
        row("incorrect", "novel"),
        row("declined", "metrics"),
        row("unjudged", tokens=1000),  # an answer the judge never saw
    ]
    out = summarize(rows, "gemini-3.8-flash", "gemini-4-argon")
    assert (out["n"], out["unjudged"]) == (4, 1)
    assert out["correct"]["mean"] == 0.5
    assert out["declined"]["mean"] == 0.25
    assert out["incorrect"] == 0.25  # 1 - correct - declined
    assert out["correct_by_type"] == {"metrics": 0.5, "novel": 0.5}
    # Token counts and cost cover the judged answers only.
    assert out["tokens"] == {"gen_in": 40, "gen_out": 40, "judge_in": 40, "judge_out": 40}


def test_summary_ci_brackets_the_mean() -> None:
    rows = [row("correct")] * 30 + [row("incorrect")] * 10
    out = summarize(rows, "gemini-3.8-flash", "gemini-4-argon")
    lo, hi = out["correct"]["ci95"]
    assert lo < out["correct"]["mean"] == 0.75 < hi


def test_index_is_loaded_once_under_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    loads = []

    def slow_get_index(*args: Any) -> tuple[object, list[str]]:
        loads.append(threading.get_ident())
        time.sleep(0.05)  # wide window for a second thread to start a load too
        return object(), []

    monkeypatch.setattr(answers, "get_index", slow_get_index)
    monkeypatch.setattr(answers, "make_router", lambda index: ("router for", index))
    builder = ContextBuilder.__new__(ContextBuilder)  # skip loading FinanceBench metadata
    builder.llm = None  # type: ignore[assignment]
    builder.scope = "all_docs"
    builder._retriever = None
    builder._retriever_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: builder.retriever(), range(8)))
    assert len(loads) == 1
    index, router = results[0]
    assert all(r is results[0] for r in results) and router == ("router for", index)


def test_summary_reports_numeric_score_and_judge_agreement() -> None:
    def scored(judge: str, numeric: str) -> dict[str, Any]:
        return row(judge, numeric_label=numeric, numeric_correct=float(numeric == "correct"))

    rows = [
        scored("correct", "correct"),
        scored("correct", "incorrect"),  # the judge was more lenient than the gold value
        scored("incorrect", "incorrect"),
        scored("declined", "declined"),
        scored("correct", "unparsed"),  # no number with the right unit: left out of agreement
    ]
    out = summarize(rows, "gemini-3.8-flash", "gemini-4-argon")
    assert out["numeric_correct"]["mean"] == 0.2
    assert out["numeric_labels"] == {"correct": 1, "incorrect": 2, "declined": 1, "unparsed": 1}
    assert out["judge_agrees_with_numeric"] == 0.75


def test_financebench_summaries_have_no_numeric_fields() -> None:
    out = summarize([row("correct"), row("incorrect")], "gemini-3.8-flash", "gemini-4-argon")
    assert "numeric_correct" not in out and "judge_agrees_with_numeric" not in out


def test_declining_is_correct_only_on_unanswerable_questions() -> None:
    assert counts_as_correct("edgar-unanswerable", "declined")
    assert counts_as_correct("edgar-unanswerable", "correct")  # e.g. says it isn't disclosed
    assert not counts_as_correct("edgar-unanswerable", "incorrect")  # invented a number
    assert not counts_as_correct("edgar-false_premise", "declined")
    assert not counts_as_correct("metrics-generated", "declined")


def test_declined_unanswerable_rows_are_counted_once() -> None:
    rows = [
        row("declined", "edgar-unanswerable", correct=1.0, declined=0.0),
        row("incorrect", "edgar-unanswerable"),
        row("declined", "edgar-narrative"),
        row("correct", "edgar-narrative"),
    ]
    out = summarize(rows, "gemini-3.8-flash", "gemini-4-argon")
    parts = (out["correct"]["mean"], out["declined"]["mean"], out["incorrect"])
    assert parts == (0.5, 0.25, 0.25) and sum(parts) == 1.0 and min(parts) >= 0
    assert out["declined_on_unanswerable"] == 1
