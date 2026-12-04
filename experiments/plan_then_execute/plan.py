"""Plan-then-execute: tried on the orchestrator and not kept (see README.md).

Not imported by the package. This is the planning call and its prompts as evaluated.
"""

from __future__ import annotations

from typing import Any

from filing_analyst.agent.toolset import Tool
from filing_analyst.llm import LLM

PLAN_SYSTEM = (
    "Write a short plan for answering a question about public companies from their SEC "
    "filings: the companies and fiscal years, which tool gets each figure and which XBRL "
    "concept or filing section to look for, and the calculation. At most 150 words. Do not "
    "answer the question and do not state any figure."
)
WRITE_PLAN = {
    "name": "write_plan",
    "description": "The plan for answering the question.",
    "parameters": {
        "type": "object",
        "properties": {"plan": {"type": "string"}},
        "required": ["plan"],
    },
}

PLAN_NOTE = (
    "\n\nA plan written before any research:\n{plan}\n"
    "Follow it where it holds. If a filing or a result shows it is wrong, depart from it "
    "and say why in your answer."
)


def plan_for(
    llm: LLM, question: str, tools: list[Tool], model: str, thinking_budget: int | None
) -> Any:
    listed = "\n".join(f"- {t.name}: {t.description}" for t in tools)
    turn = llm.chat(
        [{"role": "user", "text": f"Question: {question}\n\nTools available:\n{listed}"}],
        model=model, system=PLAN_SYSTEM, tools=[WRITE_PLAN], only_tool="write_plan",
        thinking_budget=thinking_budget,
    )  # fmt: skip
    args = turn.calls[0]["args"] if turn.calls else {}
    return str(args.get("plan") or "").strip(), turn
