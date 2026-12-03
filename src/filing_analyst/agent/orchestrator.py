"""Orchestrator with parallel workers (D-036): one worker per company, then a combiner.

One call names the companies the question needs. With fewer than two, the single agent
answers as usual. Otherwise each company gets a worker, the single agent's loop asked
only about that company, and the workers run at the same time. A last agent, with only
the calculator, compares their reports and gives the answer; the verifier, if on, checks
that final answer.

With `plan`, one more call first writes a short plan, and every agent gets it with its
task; an agent may depart from it and says why.

The recorded latency is the naming call, plus the planning call, plus the slowest
worker, plus the combiner.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from filing_analyst.agent.loop import AgentResult, run_agent
from filing_analyst.agent.toolset import Tool
from filing_analyst.generate.answer import Answer
from filing_analyst.llm import LLM

MAX_COMPANIES = 12

SPLIT_SYSTEM = (
    "List the companies whose filings are needed to answer the question, as the question "
    "names them. Do not add companies it does not name."
)
LIST_COMPANIES = {
    "name": "list_companies",
    "description": "The companies the question needs filings from.",
    "parameters": {
        "type": "object",
        "properties": {"companies": {"type": "array", "items": {"type": "string"}}},
        "required": ["companies"],
    },
}

WORKER_TASK = (
    "A question compares several companies:\n{question}\n\n"
    "Research only {company}; others are researched separately. Report every figure of "
    "{company} the question needs, with its unit and fiscal period, and any ratio or change "
    "the question asks about for it. Cite each source. Do not answer the comparison."
)

COMBINE_TASK = (
    "{question}\n\nEach company was researched separately; the reports follow as JSON. "
    "Answer the question from them. Use the calculator for any comparison or sum across "
    "companies, and carry over the citations of the figures you use. If a report lacks "
    "what is needed, say which company and what is missing; do not guess.\n\n{reports}"
)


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


def companies_in(llm: LLM, question: str, model: str, thinking_budget: int | None) -> Any:
    turn = llm.chat(
        [{"role": "user", "text": question}], model=model, system=SPLIT_SYSTEM,
        tools=[LIST_COMPANIES], only_tool="list_companies", thinking_budget=thinking_budget,
    )  # fmt: skip
    args = turn.calls[0]["args"] if turn.calls else {}
    names = args.get("companies")
    names = names if isinstance(names, list) else []
    return list(dict.fromkeys(str(n).strip() for n in names if str(n).strip())), turn


def report(company: str, result: AgentResult) -> dict[str, Any]:
    """What the combiner sees of one worker: its answer and its citations."""
    answer = result.answer
    citations: list[dict[str, Any]] = [
        {"filing": doc, "page": page + 1} for doc, page in dict.fromkeys(answer.cited_pages)
    ]
    citations += [{"filing": doc, "fact": fact} for doc, fact in answer.cited_facts]
    return {"company": company, "report": answer.text, "citations": citations}


def run_orchestrator(
    llm: LLM,
    question: str,
    tools: list[Tool],
    *,
    model: str,
    step_limit: int = 6,
    thinking_budget: int | None = None,
    check: Callable[[Answer], list[str]] | None = None,
    plan: bool = False,
) -> AgentResult:
    def agent(task: str, tools: list[Tool], **kw: Any) -> AgentResult:
        return run_agent(llm, task, tools, model=model, step_limit=step_limit,
                         thinking_budget=thinking_budget, **kw)  # fmt: skip

    names, split = companies_in(llm, question, model, thinking_budget)
    naming = {"step": 0, "companies": names, "input_tokens": split.input_tokens,
              "output_tokens": split.output_tokens, "latency_s": split.latency_s}  # fmt: skip

    before = [naming]
    calls = [split]
    note = ""
    if plan:
        text, planned = plan_for(llm, question, tools, model, thinking_budget)
        note = PLAN_NOTE.format(plan=text) if text else ""
        before.append({"step": 0, "plan": text, "input_tokens": planned.input_tokens,
                       "output_tokens": planned.output_tokens,
                       "latency_s": planned.latency_s})  # fmt: skip
        calls.append(planned)

    if not 2 <= len(names) <= MAX_COMPANIES:
        single = agent(question + note, tools, check=check)
        workers: list[AgentResult] = []
    else:
        tasks = [WORKER_TASK.format(question=question, company=n) + note for n in names]
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            workers = list(pool.map(lambda t: agent(t, tools), tasks))
        reports = [report(n, w) for n, w in zip(names, workers, strict=True)]
        task = COMBINE_TASK.format(question=question, reports=json.dumps(reports, indent=1))
        calculator = [t for t in tools if t.name == "calculator"]
        single = agent(task + note, calculator, check=check)

    answer = single.answer
    answer.input_tokens += sum(c.input_tokens for c in calls)
    answer.input_tokens += sum(w.answer.input_tokens for w in workers)
    answer.output_tokens += sum(c.output_tokens for c in calls)
    answer.output_tokens += sum(w.answer.output_tokens for w in workers)
    slowest = max((w.answer.latency_s or 0.0 for w in workers), default=0.0)
    first = sum(c.latency_s or 0.0 for c in calls)
    answer.latency_s = round(first + slowest + (answer.latency_s or 0.0), 3)
    trace = before
    for name, worker in zip(names, workers, strict=False):
        trace += [{**t, "worker": name} for t in worker.trace]
    return AgentResult(
        answer=answer,
        excerpts=[e for w in workers for e in w.excerpts] + single.excerpts,
        trace=trace + single.trace,
        steps=single.steps + sum(w.steps for w in workers),
        tool_calls=single.tool_calls + sum(w.tool_calls for w in workers),
        stopped=single.stopped,
        flagged=single.flagged,
    )
