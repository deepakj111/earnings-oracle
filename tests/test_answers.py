"""Answer-eval bookkeeping: the context word budget, the summary math, and
one-time loading of the shared index when questions run in parallel."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from filing_analyst import pipeline
from filing_analyst.evals import answers
from filing_analyst.evals.answers import counts_as_correct, evaluate_safely, output_dir, summarize
from filing_analyst.ingest.chunk import Chunk
from filing_analyst.pipeline import within_budget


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
        "excerpts": 3,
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
    # Generation was paid for on the unjudged answer too, so its tokens count.
    assert out["tokens"] == {"gen_in": 1040, "gen_out": 1040, "judge_in": 40, "judge_out": 40}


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

    monkeypatch.setattr(pipeline, "get_index", slow_get_index)
    monkeypatch.setattr(pipeline, "make_router", lambda index: ("router for", index))
    monkeypatch.setattr(pipeline, "companies", lambda scope: {})
    retriever = pipeline.Retriever(None, "all_docs")  # type: ignore[arg-type]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: retriever.load(), range(8)))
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
    assert counts_as_correct("analyst-unanswerable", "declined")  # D-034
    assert not counts_as_correct("analyst-unanswerable", "incorrect")
    assert not counts_as_correct("analyst-false_premise", "declined")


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


def test_failed_questions_are_counted_not_scored() -> None:
    rows = [row("correct"), {"id": "x", "question_type": "metrics", "label": "error",
                             "error": "ClientError: 400"}]  # fmt: skip
    out = summarize(rows, "gemini-3.8-flash", "gemini-4-argon")
    assert (out["n"], out["unjudged"], out["errors"]) == (1, 0, 1)
    assert out["correct"]["mean"] == 1.0
    only_failures = summarize(rows[1:], "gemini-3.8-flash", "gemini-4-argon")
    assert only_failures == {"n": 0, "unjudged": 0, "errors": 1}


def test_one_failing_question_does_not_stop_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from filing_analyst.datasets.financebench import Question

    def evaluate(q: Question, **kwargs: Any) -> dict[str, Any]:
        if q.id == "bad":
            raise RuntimeError("prompt too long")
        return {"id": q.id, "label": "correct"}

    monkeypatch.setattr(answers, "evaluate_question", evaluate)
    qs = [Question(id=i, company="C", doc_name="D", question="?", answer="",
                   question_type="t", question_reasoning=None, evidence=())
          for i in ("ok", "bad")]  # fmt: skip
    out = [evaluate_safely(q) for q in qs]
    assert out[0]["label"] == "correct"
    assert out[1]["label"] == "error" and "prompt too long" in out[1]["error"]


def test_summary_reports_no_context_rows_and_latency() -> None:
    rows = [row("correct", latency_s=1.0), row("correct", excerpts=0, latency_s=3.0),
            row("incorrect", latency_s=None)]  # fmt: skip
    out = summarize(rows, "gemini-3.8-flash", "gemini-4-argon")
    assert out["no_context"] == 1
    assert out["generation_latency_s"] == {"n": 2, "p50": 2.0, "p95": 2.9}
    assert "generation_latency_s" not in summarize([row("correct")], "m", "j")


def test_summary_counts_cut_off_replies_only_when_there_are_some() -> None:
    rows = [row("correct", finish_reason="MAX_TOKENS"), row("declined", finish_reason="MAX_TOKENS"),
            row("correct", finish_reason="STOP")]  # fmt: skip
    out = summarize(rows, "m", "j")
    assert out["cut_off"] == {"n": 2, "judged_correct": 1}
    assert "cut_off" not in summarize([row("correct", finish_reason="STOP")], "m", "j")


def test_repeats_write_to_their_own_directory() -> None:
    assert output_dir("cfg", {"name": "rag"}).parts[-2:] == ("cfg", "rag")
    assert output_dir("cfg", {"name": "rag", "repeat": 1}).name == "rag_r1"
    assert output_dir("cfg", {"name": "rag"}, limit=5).parts[-2] == "cfg_first5"


def test_oracle_skips_a_gold_page_past_the_end() -> None:
    from filing_analyst.datasets.financebench import Evidence, Question

    builder = answers.ContextBuilder.__new__(answers.ContextBuilder)
    builder.companies = {"D": "C"}
    builder.pages = lambda doc_name: ["p0", "p1"]  # type: ignore[method-assign]
    evidence = (Evidence("D", 1, "x"), Evidence("D", 7, "y"), Evidence("D", 1, "x"))
    q = Question(id="q", company="C", doc_name="D", question="?", answer="",
                 question_type="t", question_reasoning=None, evidence=evidence)  # fmt: skip
    assert [(e.page, e.text) for e in builder.oracle(q)] == [(1, "p1")]


def test_the_start_gate_spaces_question_starts() -> None:
    import time

    from filing_analyst.evals.answers import StartGate

    gate = StartGate(0.05)
    t0 = time.monotonic()
    for _ in range(4):
        gate.wait()
    assert time.monotonic() - t0 >= 0.15  # three gaps between four starts
    StartGate(0).wait()  # no gap: returns at once
