"""The agent loop (D-035): the model calls tools until it calls `final_answer`.

Limits per question: a step limit, a total input-token budget and a time limit. The time
limit counts the model's own call latency, which is recorded with each cached turn, and
not the wall clock: a replay from the cache then stops at the same step the live run did. On the
last allowed step, or once a budget is spent, the model may only call `final_answer`, so
a question that runs out of budget still gets the best answer the model can give.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from filing_analyst.agent.toolset import (
    FINAL,
    FINAL_ANSWER,
    Tool,
    seen_excerpts,
    serialize,
)
from filing_analyst.generate.answer import Answer, Excerpt
from filing_analyst.llm import LLM, Step

SYSTEM = (
    "You are a careful research analyst answering questions about public companies from "
    "their SEC filings, using the tools provided.\n\n"
    "How to work:\n"
    "- Fiscal years are the company's own labels: Target's fiscal 2024 ended February 1, "
    "2025. The xbrl_facts fiscal_year column and the filing tools use the same labels.\n"
    "- For a reported figure, query xbrl_facts when it is available. A figure for fiscal "
    "year N comes from that year's own 10-K (form = '10-K', the accession of that filing, "
    "a period of about 365 days). A change between two years takes both years from the "
    "later 10-K. Values are in USD, not millions.\n"
    "- For several companies or years, write one query that covers them all instead of one "
    "query each.\n"
    "- Use search_filing or read_section for explanations, text, and anything XBRL does not "
    "hold. The latest quarter's earnings release is searched with search_filing and "
    "form = earnings_release.\n"
    "- Compute every ratio, margin, growth rate and difference with the calculator, and "
    "give the inputs.\n"
    "- Round as the question asks, and state units and the fiscal period of each figure.\n"
    "- If the filings do not report what is asked, or the premise of the question is "
    "false, say so plainly and give the facts instead. Do not guess.\n"
    "- Call final_answer once, when done, with every source cited."
)


# On a forced final turn the model has to call final_answer whether or not it has finished
# researching. Without this note, run 1 of the tool arms returned placeholders ("dummy",
# "test", "N/A", an empty string) in 15 answers (D-035).
FORCED_NOTE = (
    "\n\nYou are out of steps or budget, so call final_answer now with what you have found. "
    "Write the full answer in the answer field: the figures you found, with units and fiscal "
    "periods. If the filings you read do not contain what the question needs, say what is "
    "missing and set answerable to false. Never leave the answer empty or use a placeholder."
)
RETRY_NOTE = " Your previous attempt gave an empty or placeholder answer; write a real answer."
MIN_ANSWER_CHARS = 25

# The verifier (D-036): sent once, when figures in the answer are not found in what it cites.
VERIFY_NOTE = (
    "A program looked for each figure of your answer in the pages and XBRL facts you cite "
    "and did not find these: {figures}. Call final_answer again with the complete answer. "
    "For each of them: correct it if it is wrong; cite the page, or the filing and XBRL "
    "concept, that holds it; or drop it if no source you read holds it. A figure you "
    "computed may stay if the answer shows the inputs. Keep your conclusion unless a "
    "corrected figure changes it."
)


@dataclass
class AgentResult:
    answer: Answer
    excerpts: list[Excerpt]
    trace: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    tool_calls: int = 0
    stopped: str = "answered"  # answered | step_limit | token_budget | time_limit | no_answer
    flagged: int | None = None  # figures the verifier sent back; None when it did not run
    results: list[str] = field(default_factory=list)  # each tool call and what it returned


def _real_answer(turn: Step) -> bool:
    final = next((c for c in turn.calls if c["name"] == FINAL), None)
    return (
        final is not None and len(str(final["args"].get("answer", "")).strip()) >= MIN_ANSWER_CHARS
    )


def _final(args: dict[str, Any]) -> Answer:
    try:
        cites = [c for c in args.get("citations", []) if isinstance(c, dict)]
        return Answer(
            text=str(args["answer"]),
            answerable=bool(args["answerable"]),
            citations=[],
            cited_pages=[
                (str(c["filing"]), int(c["page"]) - 1)
                for c in cites
                if c.get("filing") and c.get("page")
            ],
            cited_facts=[
                (str(c.get("filing", "")), str(c["fact"])) for c in cites if c.get("fact")
            ],
        )
    except (KeyError, TypeError, ValueError):
        return Answer(text=str(args.get("answer", "")), answerable=True, citations=[],
                      parse_failed=True)  # fmt: skip


def run_agent(
    llm: LLM,
    question: str,
    tools: list[Tool],
    *,
    model: str,
    step_limit: int = 12,
    token_budget: int = 400_000,
    time_limit_s: float = 600.0,
    thinking_budget: int | None = None,
    check: Callable[[Answer], list[str]] | None = None,
) -> AgentResult:
    """With `check` (the verifier), the figures it returns for the final answer are sent
    back once, for one more final_answer turn outside the step limit."""
    by_name = {t.name: t for t in tools}
    declared = [t.declaration() for t in tools] + [FINAL_ANSWER]
    messages: list[dict[str, Any]] = [{"role": "user", "text": question}]
    excerpts: list[Excerpt] = []
    trace: list[dict[str, Any]] = []
    seen: list[str] = []
    in_tokens = out_tokens = n_calls = 0
    model_time = 0.0
    stopped = "answered"
    finish = ""

    for step in range(1, step_limit + 1):
        elapsed = model_time
        reason = (
            "time_limit" if elapsed >= time_limit_s
            else "token_budget" if in_tokens >= token_budget
            else "step_limit" if step == step_limit else None
        )  # fmt: skip
        if reason:
            stopped = reason
        system = SYSTEM + (FORCED_NOTE if reason else "")
        turn = llm.chat(
            messages, model=model, system=system, tools=declared,
            only_tool=FINAL if reason else None, thinking_budget=thinking_budget,
        )  # fmt: skip
        if not reason and not turn.calls and not turn.text:
            # A turn that returned nothing (the model used its whole output budget thinking):
            # ask for the final answer now instead of scoring silence as a decline.
            in_tokens += turn.input_tokens
            out_tokens += turn.output_tokens
            model_time += turn.latency_s or 0.0
            trace.append({"step": step, "calls": [], "empty_turn": True})
            stopped = "empty_turn"
            system = SYSTEM + FORCED_NOTE
            turn = llm.chat(
                messages, model=model, system=system, tools=declared,
                only_tool=FINAL, thinking_budget=thinking_budget,
            )  # fmt: skip
            reason = reason or "empty_turn"
        if reason and not _real_answer(turn):  # one retry with the reason spelled out
            in_tokens += turn.input_tokens
            out_tokens += turn.output_tokens
            model_time += turn.latency_s or 0.0
            trace.append({"step": step, "calls": ["final_answer"], "empty_final": True})
            turn = llm.chat(
                messages, model=model, system=system + RETRY_NOTE, tools=declared,
                only_tool=FINAL, thinking_budget=thinking_budget,
            )  # fmt: skip
        in_tokens += turn.input_tokens
        out_tokens += turn.output_tokens
        finish = turn.finish_reason
        model_time += turn.latency_s or 0.0
        trace.append({"step": step, "calls": [c["name"] for c in turn.calls],
                      "input_tokens": turn.input_tokens, "output_tokens": turn.output_tokens,
                      "latency_s": turn.latency_s})  # fmt: skip
        final = next((c for c in turn.calls if c["name"] == FINAL), None)
        if final is not None or not turn.calls:
            answer = _final(final["args"]) if final else Answer(turn.text, True, [])
            if final is None:
                stopped = "answered" if turn.text else "no_answer"
            break
        messages.append({"role": "model", "text": turn.text, "calls": turn.calls})
        results = []
        for call in turn.calls:
            n_calls += 1
            t0 = time.perf_counter()
            tool = by_name.get(call["name"])
            if tool is None:
                result: dict[str, Any] = {"error": f"unknown tool {call['name']!r}"}
            else:
                try:
                    result = tool.run(**call["args"])
                except Exception as exc:  # the model sees the error and can correct itself
                    result = {"error": f"{type(exc).__name__}: {exc}"[:500]}
            excerpts += seen_excerpts(call["name"], result)
            sent = serialize(result)
            results.append({"name": call["name"], "response": sent})
            seen.append(f"{call['name']}({json.dumps(call['args'])}) -> {json.dumps(sent)}")
            trace.append({"step": step, "tool": call["name"], "args": call["args"],
                          "result_chars": len(str(sent)), "error": "error" in result,
                          "latency_s": round(time.perf_counter() - t0, 3)})  # fmt: skip
        messages.append({"role": "tool", "results": results})
    else:  # unreachable: the last step forces a final answer
        answer = Answer("", False, [])
        stopped = "no_answer"

    flagged = None
    if check is not None and final is not None and not answer.parse_failed:
        problems = check(answer)
        flagged = len(problems)
        if problems:
            note = VERIFY_NOTE.format(figures="; ".join(problems))
            messages.append({"role": "model", "text": turn.text, "calls": [final]})
            messages.append(
                {"role": "tool", "results": [{"name": FINAL, "response": {"error": note}}]}
            )
            turn = llm.chat(
                messages, model=model, system=SYSTEM, tools=declared,
                only_tool=FINAL, thinking_budget=thinking_budget,
            )  # fmt: skip
            in_tokens += turn.input_tokens
            out_tokens += turn.output_tokens
            model_time += turn.latency_s or 0.0
            revised = _real_answer(turn)
            if revised:
                new = _final(next(c for c in turn.calls if c["name"] == FINAL)["args"])
                # A revision with no number in it has dropped the answer, not corrected
                # it ("I need to retrieve the facts first."): the first answer stands.
                revised = any(ch.isdigit() for ch in new.text)
                if revised:
                    answer, finish = new, turn.finish_reason
            trace.append({"step": step, "verify": problems, "revised": revised,
                          "input_tokens": turn.input_tokens,
                          "output_tokens": turn.output_tokens,
                          "latency_s": turn.latency_s})  # fmt: skip

    answer.input_tokens = in_tokens
    answer.output_tokens = out_tokens
    answer.finish_reason = finish
    # The model's recorded call time, so a replay reports the live run's latency; the tools
    # (local queries, a cached or fresh embedding) add seconds at most.
    answer.latency_s = round(model_time, 3)
    return AgentResult(
        answer, excerpts, trace, len(set(t["step"] for t in trace)), n_calls, stopped, flagged, seen
    )
