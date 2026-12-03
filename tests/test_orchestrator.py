"""The orchestrator (D-036): when it splits, what the combiner sees, and what it counts.
A scripted model stands in for Gemini."""

from __future__ import annotations

import threading
from typing import Any

from filing_analyst.agent.orchestrator import run_orchestrator
from filing_analyst.agent.toolset import FINAL, Tool
from filing_analyst.llm import Step


def turn(name: str, args: dict[str, Any], latency: float = 1.0) -> Step:
    return Step("", [{"name": name, "args": args}], "m", 100, 10, False, "STOP", latency)


def final(answer: str, citations: list[dict[str, Any]] | None = None, latency: float = 1.0) -> Step:
    args = {"answer": answer, "answerable": True, "citations": citations or []}
    return turn(FINAL, args, latency)


class Model:
    """Replies by what is asked, since workers run in any order."""

    def __init__(self, companies: list[str]) -> None:
        self.companies = companies
        self.tasks: list[tuple[str, list[str]]] = []
        self._lock = threading.Lock()

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Step:
        task = messages[0]["text"]
        if kw["only_tool"] == "list_companies":
            return turn("list_companies", {"companies": self.companies})
        if kw["only_tool"] == "write_plan":
            return turn("write_plan", {"plan": "Query revenue, then compare."}, latency=2.0)
        with self._lock:
            self.tasks.append((task, [t["name"] for t in kw["tools"]]))
        if "Research only Acme" in task:
            return final("Acme: $1 million.", [{"filing": "ACME_10K", "page": 3}], latency=5.0)
        if "Research only Bolt" in task:
            return final("Bolt: $2 million.", [{"filing": "BOLT_10K", "fact": "Revenues"}])
        return final("Bolt is larger: $2 million.")


def tool(name: str) -> Tool:
    return Tool(name, name, {"type": "object", "properties": {}}, lambda: {})


def run(model: Model, **kw: Any) -> Any:
    tools = [tool("xbrl_facts"), tool("calculator")]
    return run_orchestrator(model, "Which is larger?", tools, model="m", **kw)  # type: ignore[arg-type]


def test_each_company_gets_a_worker_and_the_combiner_only_calculates() -> None:
    model = Model(["Acme", "Bolt", "Acme"])
    r = run(model)
    assert r.answer.text.startswith("Bolt is larger") and len(model.tasks) == 3
    combine, offered = model.tasks[-1]
    assert offered == ["calculator", FINAL]
    assert "Acme: $1 million." in combine and '"page": 3' in combine
    assert '"fact": "Revenues"' in combine
    # naming call + two workers + combiner; latency counts only the slowest worker
    assert r.answer.input_tokens == 400 and r.answer.latency_s == 7.0
    assert r.trace[0]["companies"] == ["Acme", "Bolt"] and r.steps == 3


def test_one_company_goes_to_the_single_agent() -> None:
    model = Model(["Acme"])
    r = run(model)
    assert [t for t, _ in model.tasks] == ["Which is larger?"]
    assert r.answer.input_tokens == 200 and r.steps == 1


def test_every_agent_gets_the_plan_and_it_is_counted() -> None:
    model = Model(["Acme", "Bolt"])
    r = run(model, plan=True)
    assert len(model.tasks) == 3
    assert all("Query revenue, then compare." in task for task, _ in model.tasks)
    assert r.answer.input_tokens == 500 and r.answer.latency_s == 9.0
    assert r.trace[1]["plan"] == "Query revenue, then compare."
