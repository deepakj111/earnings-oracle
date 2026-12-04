"""The critic (D-036): one call reads the question, what the tools returned and the
answer, and either accepts the answer or gives a revised one.
"""

from __future__ import annotations

from filing_analyst.agent.loop import AgentResult
from filing_analyst.llm import LLM

MAX_EVIDENCE_CHARS = 300_000

SYSTEM = (
    "You review another analyst's answer to a question about public companies' SEC filings. "
    "You are given the question, every tool call they made with what it returned, and their "
    "answer. Check that each company and fiscal period asked about is covered, that each "
    "figure matches the tool results and is the line the question means, that the "
    "arithmetic and the comparison are right, and that the conclusion follows. Reply ok "
    "unless you find an error that the tool results show. Do not rewrite for style, and do "
    "not use knowledge that is not in the tool results. When revising, give the complete "
    "answer, with its figures."
)
REVIEW = {
    "name": "review",
    "description": "Accept the answer, or replace it.",
    "parameters": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["ok", "revise"]},
            "problem": {"type": "string", "description": "What is wrong, when revising."},
            "answer": {"type": "string", "description": "The complete revised answer."},
            "answerable": {"type": "boolean"},
        },
        "required": ["verdict"],
    },
}


def evidence(results: list[str], limit: int = MAX_EVIDENCE_CHARS) -> str:
    """The tool results, each cut to an equal share when together they are too long."""
    if sum(map(len, results)) > limit:
        share = limit // len(results)
        results = [r if len(r) <= share else r[:share] + " [cut]" for r in results]
    return "\n\n".join(results)


def criticise(
    llm: LLM,
    question: str,
    result: AgentResult,
    *,
    model: str,
    thinking_budget: int | None = None,
) -> AgentResult:
    """`result` with the critic's call counted, and its revision in place when it gave one
    that states a figure. Citations stay as they were."""
    answer = result.answer
    text = (
        f"Question:\n{question}\n\nTool calls and results:\n{evidence(result.results)}"
        f"\n\nAnswer under review:\n{answer.text}"
    )
    turn = llm.chat(
        [{"role": "user", "text": text}], model=model, system=SYSTEM, tools=[REVIEW],
        only_tool="review", thinking_budget=thinking_budget, max_output_tokens=8192,
    )  # fmt: skip
    args = turn.calls[0]["args"] if turn.calls else {}
    new = str(args.get("answer") or "")
    # As with the verifier, a revision with no number has dropped the answer.
    revised = args.get("verdict") == "revise" and any(c.isdigit() for c in new)
    if revised:
        answer.text = new
        answer.answerable = bool(args.get("answerable", True))
        answer.finish_reason = turn.finish_reason
    answer.input_tokens += turn.input_tokens
    answer.output_tokens += turn.output_tokens
    answer.latency_s = round((answer.latency_s or 0.0) + (turn.latency_s or 0.0), 3)
    result.trace.append(
        {"critic": args.get("verdict"), "problem": str(args.get("problem") or ""),
         "revised": revised, "input_tokens": turn.input_tokens,
         "output_tokens": turn.output_tokens, "latency_s": turn.latency_s}
    )  # fmt: skip
    return result
