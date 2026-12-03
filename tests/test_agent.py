"""The agent loop, its limits and its tools' contracts (D-035). A scripted model stands in
for Gemini; the loop, the tool dispatch and the trace run for real."""

from __future__ import annotations

from typing import Any

import pytest

from filing_analyst.agent import toolset as ts
from filing_analyst.agent.loop import run_agent
from filing_analyst.agent.toolset import FINAL, Tool
from filing_analyst.llm import Step


def step(*calls: tuple[str, dict[str, Any]], text: str = "", tokens: int = 100) -> Step:
    return Step(
        text, [{"name": n, "args": a} for n, a in calls], "m", tokens, 10, False, "STOP", 0.1
    )


class Script:
    """Replies in order; records what the loop sent on each turn."""

    def __init__(self, *replies: Step) -> None:
        self.replies = list(replies)
        self.seen: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Step:
        self.seen.append({"n_messages": len(messages), "only_tool": kw["only_tool"],
                          "tools": [t["name"] for t in kw["tools"]]})  # fmt: skip
        return self.replies.pop(0)


def final(answer: str = "42", **extra: Any) -> tuple[str, dict[str, Any]]:
    return FINAL, {"answer": answer, "answerable": True, "citations": [], **extra}


def adder() -> Tool:
    return Tool("add", "adds", {"type": "object", "properties": {}},
                lambda a, b: {"sum": a + b})  # fmt: skip


def test_a_tool_call_then_a_final_answer_with_a_trace() -> None:
    llm = Script(step(("add", {"a": 1, "b": 2})), step(final("3")))
    r = run_agent(llm, "1+2?", [adder()], model="m")  # type: ignore[arg-type]
    assert r.answer.text == "3" and r.answer.answerable and r.stopped == "answered"
    assert (r.steps, r.tool_calls) == (2, 1)
    assert llm.seen[0]["tools"] == ["add", FINAL] and llm.seen[1]["n_messages"] == 3
    call = next(t for t in r.trace if "tool" in t)
    assert call["tool"] == "add" and call["args"] == {"a": 1, "b": 2} and not call["error"]
    assert r.answer.input_tokens == 200


def test_citations_become_zero_based_pages() -> None:
    cite = [{"filing": "WMT_FY2026_10K", "page": 36}, {"fact": "NetIncomeLoss FY2026 acc-1"}]
    llm = Script(step(final(citations=cite)))
    r = run_agent(llm, "q", [], model="m")  # type: ignore[arg-type]
    assert r.answer.cited_pages == [("WMT_FY2026_10K", 35)]


def test_a_failing_tool_reports_the_error_to_the_model_and_the_run_goes_on() -> None:
    llm = Script(step(("add", {"a": 1})), step(("nope", {})), step(final()))
    r = run_agent(llm, "q", [adder()], model="m")  # type: ignore[arg-type]
    assert r.stopped == "answered"
    errors = [t for t in r.trace if t.get("error")]
    assert [e["tool"] for e in errors] == ["add", "nope"]


def test_the_last_step_may_only_call_final_answer() -> None:
    llm = Script(
        step(("add", {"a": 1, "b": 1})),
        step(("add", {"a": 1, "b": 1})),
        step(final("A late but complete answer.")),
    )
    r = run_agent(llm, "q", [adder()], model="m", step_limit=3)  # type: ignore[arg-type]
    assert [s["only_tool"] for s in llm.seen] == [None, None, FINAL]
    assert r.answer.text == "A late but complete answer." and r.stopped == "step_limit"


def test_a_spent_token_budget_forces_the_final_answer() -> None:
    llm = Script(
        step(("add", {"a": 1, "b": 1}), tokens=500),
        step(final("An answer given when out of budget.")),
    )
    r = run_agent(llm, "q", [adder()], model="m", token_budget=400)  # type: ignore[arg-type]
    assert llm.seen[1]["only_tool"] == FINAL and r.stopped == "token_budget"


def test_the_time_limit_counts_recorded_model_latency_not_the_wall_clock() -> None:
    slow = Step("", [{"name": "add", "args": {"a": 1, "b": 1}}], "m", 10, 1, False, "STOP", 400.0)
    llm = Script(slow, slow, step(final("An answer given when out of budget.")))
    r = run_agent(llm, "q", [adder()], model="m", time_limit_s=600)  # type: ignore[arg-type]
    assert [s["only_tool"] for s in llm.seen] == [None, None, FINAL] and r.stopped == "time_limit"


def test_a_placeholder_final_is_retried_once_with_the_reason_spelled_out() -> None:
    llm = Script(
        step(("add", {"a": 1, "b": 1})),
        step(final("dummy")),
        step(final("The sum is 2, from both inputs.")),
    )
    r = run_agent(llm, "q", [adder()], model="m", step_limit=2)  # type: ignore[arg-type]
    assert r.answer.text.startswith("The sum is 2") and r.stopped == "step_limit"
    assert [s["only_tool"] for s in llm.seen] == [None, FINAL, FINAL]
    assert any(t.get("empty_final") for t in r.trace)


def test_a_second_placeholder_is_kept_not_retried_again() -> None:
    llm = Script(step(final("test")), step(final("N/A")))
    r = run_agent(llm, "q", [], model="m", step_limit=1)  # type: ignore[arg-type]
    assert r.answer.text == "N/A" and len(llm.seen) == 2


def test_the_forced_turn_gets_the_note_and_ordinary_turns_do_not() -> None:
    seen: list[str] = []

    class Spy(Script):
        def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Step:
            seen.append(kw["system"])
            return super().chat(messages, **kw)

    run_agent(
        Spy(step(("add", {"a": 1, "b": 1})), step(final("A full answer, long enough."))),
        "q",
        [adder()],
        model="m",
        step_limit=2,
    )  # type: ignore[arg-type]
    assert "out of steps" not in seen[0] and "out of steps" in seen[1]


def test_an_empty_turn_is_asked_for_a_final_answer_not_scored_as_silence() -> None:
    llm = Script(step(), step(final("The filings do not report this line item at all.")))
    r = run_agent(llm, "q", [], model="m")  # type: ignore[arg-type]
    assert r.answer.text.startswith("The filings do not") and r.stopped == "empty_turn"
    assert [s["only_tool"] for s in llm.seen] == [None, FINAL]
    assert any(t.get("empty_turn") for t in r.trace)


def test_a_plain_text_reply_is_the_answer() -> None:
    r = run_agent(Script(step(text="Revenue was 5.")), "q", [], model="m")  # type: ignore[arg-type]
    assert r.answer.text == "Revenue was 5." and r.answer.answerable and r.stopped == "answered"
    # Nothing at all, even after the forced answer and its retry: recorded as no answer.
    r = run_agent(Script(step(), step(), step()), "q", [], model="m")  # type: ignore[arg-type]
    assert r.stopped == "no_answer"


def test_malformed_final_arguments_are_flagged_not_dropped() -> None:
    r = run_agent(Script(step((FINAL, {"answer": "x"}))), "q", [], model="m")  # type: ignore[arg-type]
    assert r.answer.parse_failed and r.answer.text == "x"


def test_a_long_result_is_cut_with_a_note() -> None:
    big = ts.serialize({"text": "x" * (ts.MAX_RESULT_CHARS + 10)})
    assert big["truncated"] is True and len(big["partial"]) == ts.MAX_RESULT_CHARS
    assert ts.serialize({"a": 1}) == {"a": 1}


def test_what_the_tools_showed_counts_as_context_with_zero_based_pages() -> None:
    found = ts.seen_excerpts("search_filing", {"filing": "A_FY2025_10K", "passages": [
        {"page": 3, "text": "one two"}, {"page": 9, "text": "three"}]})  # fmt: skip
    assert [(e.doc_name, e.page) for e in found] == [("A_FY2025_10K", 2), ("A_FY2025_10K", 8)]
    section = {"found": True, "filing": "A_FY2025_10K", "pages": [10, 11], "text": "a b c"}
    pages = ts.seen_excerpts("read_section", section)
    assert [e.page for e in pages] == [9, 10] and pages[0].text == "a b c" and pages[1].text == ""
    assert ts.seen_excerpts("xbrl_facts", {"rows": []}) == []
    assert ts.seen_excerpts("read_section", {"found": False}) == []


def test_every_arm_has_known_tools_and_a_calculator_where_it_computes() -> None:
    for name, tools in ts.ARMS.items():
        assert all(
            t in {"xbrl_facts", "search_filing", "read_section", "calculator"} for t in tools
        )
        assert "calculator" in tools, name
    with pytest.raises(ValueError, match="unknown tool arm"):
        ts.toolset("everything", None)  # type: ignore[arg-type]


def test_declarations_name_every_tool_once() -> None:
    declared = [t.declaration() for t in ts.toolset("all", None)]  # type: ignore[arg-type]
    names = [d["name"] for d in declared]
    assert len(names) == len(set(names)) == 4
    assert all(d["parameters"]["type"] == "object" for d in declared)


def test_the_verifier_sends_unconfirmed_figures_back_once() -> None:
    llm = Script(
        step(final("Revenue was $5 million in fiscal 2025.")),
        step(final("Revenue was $6 million in fiscal 2025.")),
    )
    r = run_agent(llm, "q", [], model="m", check=lambda a: ["$5 million"])  # type: ignore[arg-type]
    assert r.answer.text.startswith("Revenue was $6") and r.flagged == 1 and r.steps == 1
    assert llm.seen[1]["only_tool"] == FINAL and llm.seen[1]["n_messages"] == 3
    assert r.answer.input_tokens == 200
    assert next(t for t in r.trace if "verify" in t)["revised"]


def test_the_verifier_adds_no_turn_when_every_figure_is_confirmed() -> None:
    llm = Script(step(final("Revenue was $5 million in fiscal 2025.")))
    r = run_agent(llm, "q", [], model="m", check=lambda a: [])  # type: ignore[arg-type]
    assert r.flagged == 0 and len(llm.seen) == 1


def test_a_placeholder_revision_leaves_the_first_answer() -> None:
    llm = Script(step(final("Revenue was $5 million in fiscal 2025.")), step(final("test")))
    r = run_agent(llm, "q", [], model="m", check=lambda a: ["$5 million"])  # type: ignore[arg-type]
    assert r.answer.text.startswith("Revenue was $5")
    assert not next(t for t in r.trace if "verify" in t)["revised"]


def test_a_revision_that_drops_every_number_leaves_the_first_answer() -> None:
    llm = Script(
        step(final("Revenue was $5 million in fiscal 2025.")),
        step(final("I need to retrieve the facts first.")),
    )
    r = run_agent(llm, "q", [], model="m", check=lambda a: ["$5 million"])  # type: ignore[arg-type]
    assert r.answer.text.startswith("Revenue was $5")
