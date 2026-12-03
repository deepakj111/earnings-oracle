"""Answer a question from numbered filing excerpts, citing the excerpts used.

The model returns structured JSON: the answer, the excerpt numbers it relied
on, and whether the excerpts were enough to answer. Excerpt numbers map back
to (filing, page), so every citation points at a real page. When the
excerpts don't support an answer, the model is asked to say so rather than
guess. With no excerpts at all (the closed-book baseline), it answers from
its own knowledge, so that baseline measures what the model already knows.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from filing_analyst.llm import LLM

PROMPT_VERSION = "answer-v1"  # recorded in run summaries; the prompt text itself is cache-keyed


@dataclass(frozen=True)
class Excerpt:
    doc_name: str
    company: str
    page: int  # 0-based
    text: str

    def label(self) -> str:
        return f"{self.company} | {self.doc_name.replace('_', ' ')} | page {self.page + 1}"


@dataclass
class Answer:
    text: str
    answerable: bool
    citations: list[int]  # 1-based excerpt numbers, as the model wrote them
    cited_pages: list[tuple[str, int]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    parse_failed: bool = False
    finish_reason: str = ""
    latency_s: float | None = None  # generation call only; None if never timed
    # An agent's XBRL citations: (filing, the model's description of the fact).
    cited_facts: list[tuple[str, str]] = field(default_factory=list)


SYSTEM = """You are a careful financial analyst answering questions about company filings.

Use only the numbered excerpts provided. Each excerpt shows its company, filing and page.
- Give a direct answer first, then a brief justification. Show the calculation for ratios,
  margins or changes, using the figures from the excerpts.
- State units and scale exactly as the filing reports them (for example "USD millions").
- Cite every excerpt you relied on by its number.
- If the excerpts do not contain what is needed, set "answerable" to false, say what is
  missing, and do not guess."""

# Candidate arm (D-026): companies whose fiscal year ends early in a calendar year
# name it differently from many readers. Ulta's "fiscal 2022" ends January 28, 2023,
# and a question may call it FY2023 (D-025).
FISCAL_YEAR_NOTE = """
- Fiscal years are named two ways. A question's "FY2023" may be the year the company
  itself calls fiscal 2023, or the fiscal year that ends in calendar 2023. The two differ
  for some companies whose year ends in January or February: a retailer's fiscal 2022 can
  end in January 2023. Prefer the company's own naming; if the excerpts don't cover that
  year but cover the other reading, answer for it and say which reading you used."""

SYSTEM_CLOSED_BOOK = """You are a careful financial analyst answering questions about public
companies from your own knowledge. No documents are provided.
- Give a direct answer first, then a brief justification. Show calculations.
- If you do not know or are not confident, set "answerable" to false and say so."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
        "answerable": {"type": "boolean"},
    },
    "required": ["answer", "citations", "answerable"],
}


def format_excerpts(excerpts: list[Excerpt]) -> str:
    return "\n\n".join(f"[{i}] {e.label()}\n{e.text}" for i, e in enumerate(excerpts, start=1))


def build_prompt(question: str, excerpts: list[Excerpt]) -> str:
    if not excerpts:
        return f"Question: {question}"
    return f"Excerpts:\n\n{format_excerpts(excerpts)}\n\nQuestion: {question}"


_CITATION = re.compile(r"\[(\d+)\]")


def parse_answer(raw: str, excerpts: list[Excerpt]) -> Answer:
    try:
        data = json.loads(raw)
        answer = Answer(
            text=str(data["answer"]),
            answerable=bool(data["answerable"]),
            citations=[int(c) for c in data.get("citations", [])],
        )
    except (ValueError, KeyError, TypeError):
        # Fall back to the raw text and any [n] markers in it.
        answer = Answer(
            text=raw.strip(),
            answerable=True,
            citations=[int(c) for c in _CITATION.findall(raw)],
            parse_failed=True,
        )
    valid = [c for c in dict.fromkeys(answer.citations) if 1 <= c <= len(excerpts)]
    answer.citations = valid
    answer.cited_pages = [(excerpts[c - 1].doc_name, excerpts[c - 1].page) for c in valid]
    return answer


def answer_question(
    llm: LLM,
    question: str,
    excerpts: list[Excerpt],
    *,
    model: str,
    max_output_tokens: int = 4096,
    thinking_budget: int | None = None,
    fiscal_year_note: bool = False,
) -> Answer:
    system = SYSTEM + (FISCAL_YEAR_NOTE if fiscal_year_note else "")
    completion = llm.generate(
        build_prompt(question, excerpts),
        model=model,
        system=system if excerpts else SYSTEM_CLOSED_BOOK,
        temperature=0.0,
        max_output_tokens=max_output_tokens,
        json_schema=SCHEMA,
        thinking_budget=thinking_budget,
    )
    answer = parse_answer(completion.text, excerpts)
    answer.input_tokens = completion.input_tokens
    answer.output_tokens = completion.output_tokens
    answer.finish_reason = completion.finish_reason
    answer.latency_s = completion.latency_s
    return answer
