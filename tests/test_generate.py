from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from filing_analyst.evals.judge import judge
from filing_analyst.generate.answer import (
    SYSTEM,
    SYSTEM_CLOSED_BOOK,
    Excerpt,
    answer_question,
    build_prompt,
    parse_answer,
)
from filing_analyst.llm import LLM

EXCERPTS = [
    Excerpt("3M_2018_10K", "3M", 59, "Purchases of property, plant and equipment (1,577)"),
    Excerpt("3M_2018_10K", "3M", 60, "Dividends paid (3,193)"),
]


class FakeModels:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"contents": contents, "system": config.system_instruction})
        usage = SimpleNamespace(
            prompt_token_count=100, candidates_token_count=20, thoughts_token_count=5
        )
        return SimpleNamespace(text=self.reply, usage_metadata=usage)


def fake_llm(reply: str) -> tuple[LLM, FakeModels]:
    models = FakeModels(reply)
    return LLM(client=SimpleNamespace(models=models)), models


def test_prompt_numbers_excerpts_with_their_source() -> None:
    prompt = build_prompt("What was capex?", EXCERPTS)
    assert "[1] 3M | 3M 2018 10K | page 60\nPurchases" in prompt
    assert "[2] 3M | 3M 2018 10K | page 61" in prompt
    assert prompt.endswith("Question: What was capex?")


def test_parse_maps_citations_to_pages_and_drops_invalid_ones() -> None:
    raw = json.dumps(
        {"answer": "$1,577 million [1]", "citations": [1, 1, 7, 0], "answerable": True}
    )
    a = parse_answer(raw, EXCERPTS)
    assert a.citations == [1]
    assert a.cited_pages == [("3M_2018_10K", 59)]
    assert not a.parse_failed


def test_parse_falls_back_to_raw_text() -> None:
    a = parse_answer("Capex was $1,577 million [2].", EXCERPTS)
    assert a.parse_failed and a.text.startswith("Capex") and a.cited_pages == [("3M_2018_10K", 60)]


def test_closed_book_uses_its_own_prompt() -> None:
    llm, models = fake_llm(json.dumps({"answer": "x", "citations": [], "answerable": False}))
    a = answer_question(llm, "q?", [], model="m")
    assert (
        models.calls[0]["system"] == SYSTEM_CLOSED_BOOK
        and models.calls[0]["contents"] == "Question: q?"
    )
    assert (a.input_tokens, a.output_tokens, a.answerable) == (100, 25, False)
    answer_question(llm, "q?", EXCERPTS, model="m")
    assert models.calls[1]["system"] == SYSTEM


def test_judge_returns_label() -> None:
    llm, _ = fake_llm(json.dumps({"label": "correct", "reason": "matches"}))
    v = judge(llm, "q", "$1577", "", "$1,577 million", model="j")
    assert (v.label, v.reason) == ("correct", "matches")


@pytest.mark.parametrize("reply", ["not json", json.dumps({"label": "partly", "reason": "?"})])
def test_judge_fails_loudly_on_bad_output(reply: str) -> None:
    llm, _ = fake_llm(reply)
    with pytest.raises(RuntimeError):
        judge(llm, "q", "gold", "", "candidate", model="j")
