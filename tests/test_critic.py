"""The critic (D-036): when its revision replaces the answer, and what it counts."""

from __future__ import annotations

from typing import Any

from filing_analyst.agent.critic import criticise, evidence
from filing_analyst.agent.loop import AgentResult
from filing_analyst.generate.answer import Answer
from filing_analyst.llm import Step


class Model:
    def __init__(self, args: dict[str, Any]) -> None:
        self.args = args
        self.read = ""

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Step:
        self.read = messages[0]["text"]
        return Step("", [{"name": "review", "args": self.args}], "m", 50, 5, False, "STOP", 2.0)


def review(args: dict[str, Any]) -> tuple[AgentResult, Model]:
    answer = Answer("Acme: $1.", True, [], input_tokens=100, latency_s=1.0)
    model = Model(args)
    result = AgentResult(answer, [], results=["xbrl_facts({}) -> 2"])
    return criticise(model, "Q?", result, model="m"), model  # type: ignore[arg-type]


def test_a_revision_replaces_the_answer_and_is_counted() -> None:
    r, model = review({"verdict": "revise", "answer": "Acme: $2."})
    assert r.answer.text == "Acme: $2." and r.trace[-1]["revised"]
    assert r.answer.input_tokens == 150 and r.answer.latency_s == 3.0
    assert "xbrl_facts({}) -> 2" in model.read and "Acme: $1." in model.read


def test_ok_or_a_revision_without_a_number_keeps_the_answer() -> None:
    for args in ({"verdict": "ok", "answer": "Acme: $3."},
                 {"verdict": "revise", "answer": "Let me check."}):  # fmt: skip
        r, _ = review(args)
        assert r.answer.text == "Acme: $1." and not r.trace[-1]["revised"]


def test_long_results_are_cut_to_equal_shares() -> None:
    assert evidence(["a" * 50, "b" * 5], limit=20) == "a" * 10 + " [cut]\n\nbbbbb"
