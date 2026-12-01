"""Candidate arms (D-026): abbreviation expansion, the fiscal-year note, and the
paired comparison with its keep rule."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from filing_analyst import pipeline
from filing_analyst.datasets.financebench import Question
from filing_analyst.evals import answers
from filing_analyst.evals.answers import arm_applied, retrieval_query
from filing_analyst.evals.compare import compare_pair, keep
from filing_analyst.evals.stats import mcnemar_exact
from filing_analyst.generate.answer import (
    FISCAL_YEAR_NOTE,
    SYSTEM,
    SYSTEM_CLOSED_BOOK,
    Excerpt,
    answer_question,
)
from filing_analyst.ingest.chunk import Chunk
from filing_analyst.llm import LLM
from filing_analyst.retrieve.expand import expand

EXCERPTS = [Excerpt("ULTA_2023_10K", "Ulta Beauty", 40, "Net sales $10,208.6 million")]


class FakeModels:
    def __init__(self, reply: str) -> None:
        self.reply, self.systems = reply, []  # type: ignore[var-annotated]

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.systems.append(config.system_instruction)
        usage = SimpleNamespace(
            prompt_token_count=100, candidates_token_count=20, thoughts_token_count=0
        )
        return SimpleNamespace(text=self.reply, usage_metadata=usage)


def test_expand_spells_out_abbreviations_in_place() -> None:
    assert expand("Did Pfizer grow its PPNE between FY20 and FY21?") == (
        "Did Pfizer grow its PPNE (property, plant and equipment) between FY20 and FY21?"
    )
    assert expand("EBITDA less capex") == (
        "EBITDA (earnings before interest, taxes, depreciation and amortization) "
        "less capex (capital expenditures)"
    )


def test_expand_matches_whole_tokens_only() -> None:
    assert expand("SG&A rose") == "SG&A (selling, general and administrative expenses) rose"
    for unchanged in ("the next steps", "EBITDAR margin", "PPEs", "eps"):
        assert expand(unchanged) == unchanged


def test_expand_adds_each_spelling_once_and_skips_ones_already_there() -> None:
    assert expand("free cash flow (FCF) is FCF") == "free cash flow (FCF) is FCF"
    assert expand("PP&E and PPE") == "PP&E (property, plant and equipment) and PPE"


def test_arm_flags_follow_what_the_arm_changes() -> None:
    abbrev = {"expand_abbreviations": True}
    assert retrieval_query("What was COGS?", abbrev) == "What was COGS (cost of goods sold)?"
    assert retrieval_query("What was COGS?", {}) == "What was COGS?"
    assert arm_applied("What was COGS?", abbrev) is True
    assert arm_applied("What was revenue?", abbrev) is False
    assert arm_applied("What was revenue?", {"fiscal_year_note": True}) is True
    assert arm_applied("What was revenue?", {"thinking_budget": 0}) is True  # 0 is a setting
    assert arm_applied("What was COGS?", {}) is None  # not an arm run


def test_fiscal_year_note_is_added_only_when_asked_and_only_with_excerpts() -> None:
    models = FakeModels(json.dumps({"answer": "x", "citations": [1], "answerable": True}))
    llm = LLM(client=SimpleNamespace(models=models))
    answer_question(llm, "q?", EXCERPTS, model="m", fiscal_year_note=True)
    answer_question(llm, "q?", EXCERPTS, model="m")
    answer_question(llm, "q?", [], model="m", fiscal_year_note=True)
    assert models.systems == [
        SYSTEM + FISCAL_YEAR_NOTE,
        SYSTEM,
        SYSTEM_CLOSED_BOOK,
    ]


def test_mcnemar_exact_matches_the_binomial() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(2 / 32)
    assert mcnemar_exact(1, 6) == pytest.approx(2 * 8 / 128)


def rows(spec: dict[str, tuple[str, float, bool | None]]) -> dict[str, dict[str, Any]]:
    out = {}
    for i, (label, correct, applied) in spec.items():
        row: dict[str, Any] = {"id": i, "label": label, "correct": correct}
        if applied is not None:
            row["arm_applied"] = applied
        out[i] = row
    return out


def test_flips_are_split_by_whether_the_arm_touched_the_question() -> None:
    base = rows({"a": ("incorrect", 0, None), "b": ("correct", 1, None),
                 "c": ("correct", 1, None), "d": ("declined", 0, None),
                 "e": ("correct", 1, None)})  # fmt: skip
    arm = rows({"a": ("correct", 1, True), "b": ("correct", 1, True),
                "c": ("incorrect", 0, False), "d": ("unjudged", 0, True),
                "e": ("correct", 1, False)})  # fmt: skip
    out = compare_pair(base, arm)
    assert (out["paired"], out["unjudged_or_failed"]) == (4, 1)
    c = out["correct"]
    assert c["touched"] == {"n": 2, "wins": 1, "losses": 0, "win_ids": ["a"], "loss_ids": []}
    assert c["untouched"]["loss_ids"] == ["c"]  # run-to-run noise, not the arm
    assert (c["wins"], c["losses"], c["diff"]) == (1, 1, 0.0)
    assert keep({"dev": out})["keep"] is True


def test_keep_rule_rejects_any_exact_numeric_loss() -> None:
    base = rows({"a": ("incorrect", 0, None), "b": ("correct", 1, None)})
    arm = rows({"a": ("correct", 1, True), "b": ("correct", 1, True)})
    for r, n in zip((base, arm), ((0.0, 1.0), (1.0, 0.0)), strict=True):
        r["a"]["numeric_correct"], r["b"]["numeric_correct"] = n
    decision = keep({"edgar": compare_pair(base, arm)})
    assert (decision["touched_wins"], decision["numeric_losses"]) == (1, 1)
    assert decision["keep"] is False


def test_a_failed_question_does_not_switch_off_the_numeric_veto() -> None:
    base = rows({"a": ("correct", 1, None), "b": ("correct", 1, None), "c": ("correct", 1, None)})
    arm = rows({"a": ("correct", 1, True), "b": ("incorrect", 0, True), "c": ("error", 0, True)})
    for r in (base, arm):
        for i in ("a", "b"):
            r[i]["numeric_correct"] = r[i]["correct"]
    base["c"]["numeric_correct"] = 1.0  # the arm's "c" failed, so it has no score
    out = compare_pair(base, arm)
    assert out["numeric_correct"]["losses"] == 1 and out["numeric_correct"]["missing"] == 1
    assert keep({"edgar": out})["keep"] is False


def test_a_failed_question_alone_blocks_the_decision() -> None:
    base = rows({"a": ("incorrect", 0, None), "b": ("correct", 1, None)})
    arm = rows({"a": ("correct", 1, True), "b": ("error", 0, True)})
    base["a"]["numeric_correct"], arm["a"]["numeric_correct"] = 0.0, 1.0
    base["b"]["numeric_correct"] = 1.0  # the only possible numeric loss is the failed one
    decision = keep({"edgar": compare_pair(base, arm)})
    assert (decision["touched_wins"], decision["numeric_losses"]) == (1, 0)
    assert decision["keep"] is False and "1 failed" in decision["incomplete"]


def test_nothing_paired_gives_an_empty_comparison() -> None:
    base = rows({"a": ("unjudged", 0, None)})
    out = compare_pair(base, rows({"a": ("correct", 1, True)}))
    assert out["paired"] == 0 and out["correct"]["touched"]["wins"] == 0


def test_comparison_refuses_runs_that_are_not_a_pair() -> None:
    base = rows({"a": ("correct", 1, None)})
    with pytest.raises(SystemExit, match="different questions"):
        compare_pair(base, rows({"b": ("correct", 1, True)}))
    with pytest.raises(SystemExit, match="arm_applied"):
        compare_pair(base, rows({"a": ("correct", 1, None)}))


def test_describe_compares_two_settings_without_an_arm() -> None:
    base = rows({"a": ("correct", 1, None), "b": ("incorrect", 0, None)})
    other = rows({"a": ("correct", 1, None), "b": ("correct", 1, None)})
    out = compare_pair(base, other, describe=True)
    assert (out["correct"]["wins"], out["correct"]["losses"]) == (1, 0)
    assert "touched" not in out["correct"]
    assert out["correct"]["win_ids"] == ["b"]


def test_routing_ignores_the_rewritten_query(monkeypatch: pytest.MonkeyPatch) -> None:
    chunk = Chunk("c0", "PFIZER_2021_10K", 3, "Property, plant and equipment")
    index = SimpleNamespace(chunks=[chunk], doc_mask=lambda docs: None)
    seen: dict[str, str] = {}

    class Router:
        def route(self, text: str, level: str) -> set[str]:
            seen["routed"] = text
            return {"PFIZER_2021_10K"}

    class Embedder:
        def embed(self, texts: list[str], **kw: Any) -> list[list[float]]:
            seen["embedded"] = texts[0]
            return [[1.0]]

    monkeypatch.setattr(pipeline, "companies", lambda scope: {})
    builder = answers.ContextBuilder.__new__(answers.ContextBuilder)
    builder.retriever = pipeline.Retriever(Embedder(), "all_docs")  # type: ignore[arg-type]
    builder.retriever._loaded = (index, Router())  # type: ignore[assignment]
    monkeypatch.setattr(pipeline, "dense_search", lambda *a, **k: [0])
    q = Question("x", "Pfizer", "PFIZER_2021_10K", "Did Pfizer grow its PPNE?", "", "", None,
                 (), "")  # fmt: skip
    [excerpt] = builder.build(q, {"context": "retrieval", "expand_abbreviations": True})
    assert seen == {"embedded": expand(q.question), "routed": q.question}
    assert excerpt.page == 3


def test_retrieval_eval_searches_the_expanded_text(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from filing_analyst.datasets.financebench import Evidence
    from filing_analyst.evals import retrieval

    searched: list[str] = []

    def fake_search(index: Any, text: str, *a: Any, **k: Any) -> list[int]:
        searched.append(text)
        return [0]

    monkeypatch.setattr(retrieval, "search", fake_search)
    chunk = Chunk("c0", "PFIZER_2021_10K", 3, "Property, plant and equipment")
    index = SimpleNamespace(chunks=[chunk], doc_names=["PFIZER_2021_10K"])
    ev = (Evidence("PFIZER_2021_10K", 3, "Property, plant and equipment"),)
    q = Question("x", "Pfizer", "PFIZER_2021_10K", "Did Pfizer grow its PPNE?", "", "", None, ev)
    vectors = np.zeros((1, 2), dtype=np.float32)
    queries = [expand(q.question)]
    [row] = retrieval.evaluate(index, [q], vectors, "bm25", True, queries=queries)
    assert searched == [expand(q.question)] and row["hit@1"] == 1.0
