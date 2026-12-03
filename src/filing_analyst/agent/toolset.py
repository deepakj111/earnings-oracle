"""The agent's tools as the model sees them: a name, a description, JSON-schema
parameters, and the function that runs them (D-035).

Every tool returns a JSON object. A tool that fails returns {"error": "..."} so the
model can correct itself instead of the run ending. A result longer than
`MAX_RESULT_CHARS` is cut, with a note saying so.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from filing_analyst.agent import financebench_search
from filing_analyst.generate.answer import Excerpt
from filing_analyst.llm import LLM
from filing_analyst.tools import calc, facts, search, sections

MAX_RESULT_CHARS = 40_000

FINAL = "final_answer"


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[..., dict[str, Any]]

    def declaration(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def _obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


FINAL_ANSWER = {
    "name": FINAL,
    "description": (
        "Give the final answer and end. Call it exactly once, when you can answer or when "
        "the filings do not support an answer."
    ),
    "parameters": _obj(
        {
            "answer": {
                "type": "string",
                "description": "The direct answer first, then a brief justification with the "
                "figures, their units and fiscal periods, and any calculation.",
            },
            "answerable": {
                "type": "boolean",
                "description": "False if the filings do not contain what is needed; then say "
                "what is missing in the answer, and do not guess.",
            },
            "citations": {
                "type": "array",
                "description": "Every source the answer relies on.",
                "items": _obj(
                    {
                        "filing": {
                            "type": "string",
                            "description": "Filing name, e.g. WMT_FY2026_10K",
                        },
                        "page": {"type": "integer", "description": "1-based page, for text"},
                        "fact": {
                            "type": "string",
                            "description": "For an XBRL figure: concept, fiscal year and accession",
                        },
                    },
                    [],
                ),
            },
        },
        ["answer", "answerable", "citations"],
    ),
}


def _tools(embed_llm: LLM) -> dict[str, Tool]:
    def xbrl_facts(sql: str) -> dict[str, Any]:
        return facts.sql(sql)

    def search_filing(
        ticker: str, fiscal_year: int, query: str, form: str = "10-K"
    ) -> dict[str, Any]:
        return search.search_filing(ticker, int(fiscal_year), query, llm=embed_llm, form=form)

    def read_section(ticker: str, fiscal_year: int, item: str, offset: int = 0) -> dict[str, Any]:
        return sections.read_section(ticker, int(fiscal_year), item, int(offset))

    def calculator(expression: str, inputs: dict[str, float] | None = None) -> dict[str, Any]:
        return calc.calculate(expression, inputs)

    return {
        "xbrl_facts": Tool(
            "xbrl_facts",
            "Run one read-only SQL SELECT over figures companies reported in XBRL. Best for "
            "any reported number, and for comparing many companies or years in one query. "
            "Returns at most 200 rows.\n" + facts.SCHEMA,
            _obj({"sql": {"type": "string", "description": "One SELECT statement"}}, ["sql"]),
            xbrl_facts,
        ),
        "search_filing": Tool(
            "search_filing",
            "Search one company's 10-K for a fiscal year (the company's own label) and "
            "return the best matching passages with page numbers. For text, explanations "
            "and figures XBRL does not hold. With form earnings_release, search the earnings "
            "release of the company's latest quarter instead.",
            _obj(
                {
                    "ticker": {"type": "string"},
                    "fiscal_year": {"type": "integer"},
                    "query": {"type": "string", "description": "What to look for"},
                    "form": {"type": "string", "enum": ["10-K", "earnings_release"]},
                },
                ["ticker", "fiscal_year", "query"],
            ),
            search_filing,
        ),
        "read_section": Tool(
            "read_section",
            "Read one whole item of a company's 10-K (1, 1A, 1B, 2, 3, 7, 7A, 8, 9A, ...), "
            "6,000 words at a time. Use next_offset to read on.",
            _obj(
                {
                    "ticker": {"type": "string"},
                    "fiscal_year": {"type": "integer"},
                    "item": {"type": "string", "description": "For example 7 or 1A"},
                    "offset": {"type": "integer", "description": "Word to start from"},
                },
                ["ticker", "fiscal_year", "item"],
            ),
            read_section,
        ),
        "calculator": Tool(
            "calculator",
            "Arithmetic on named inputs: + - * / ** and parentheses. Use it for every ratio, "
            "margin, growth rate and difference; the steps are recorded.",
            _obj(
                {
                    "expression": {"type": "string", "description": "For example (a - b) / b"},
                    "inputs": {
                        "type": "object",
                        "description": "Name to number, for the names used in the expression",
                    },
                },
                ["expression"],
            ),
            calculator,
        ),
    }


def _financebench_search(embed_llm: LLM) -> Tool:
    return Tool(
        "search_filing",
        "Search one company's filing for a year and return the best matching passages with "
        "page numbers. Give the company's name or ticker, the filing's year and its form "
        "(10-K, 10-Q, 8-K or earnings_release). A wrong choice returns the list of filings "
        "that exist for the company.",
        _obj(
            {
                "ticker": {"type": "string", "description": "Company name or ticker"},
                "fiscal_year": {"type": "integer"},
                "query": {"type": "string", "description": "What to look for"},
                "form": {"type": "string", "enum": ["10-K", "10-Q", "8-K", "earnings_release"]},
            },
            ["ticker", "fiscal_year", "query"],
        ),
        financebench_search.FinanceBenchSearch(embed_llm),
    )


ARMS: dict[str, list[str]] = {
    "all": ["xbrl_facts", "search_filing", "read_section", "calculator"],
    "no_sections": ["xbrl_facts", "search_filing", "calculator"],
    "no_search": ["xbrl_facts", "read_section", "calculator"],
    "xbrl_only": ["xbrl_facts", "calculator"],
    "search_only": ["search_filing", "calculator"],
}


def toolset(arm: str, embed_llm: LLM, corpus: str = "analyst") -> list[Tool]:
    """An arm's tools. With `corpus="financebench"`, `search_filing` searches the
    benchmark's own filings (D-035's regression check); the other tools are unchanged."""
    if arm not in ARMS:
        raise ValueError(f"unknown tool arm {arm!r}; choose from {sorted(ARMS)}")
    available = _tools(embed_llm)
    if corpus == "financebench":
        available["search_filing"] = _financebench_search(embed_llm)
    elif corpus != "analyst":
        raise ValueError(f"unknown corpus {corpus!r}")
    return [available[name] for name in ARMS[arm]]


def serialize(result: dict[str, Any]) -> dict[str, Any]:
    """The result as sent to the model: cut to MAX_RESULT_CHARS, with a note when it is."""
    text = json.dumps(result, default=str)
    if len(text) <= MAX_RESULT_CHARS:
        return json.loads(text)  # type: ignore[no-any-return]
    return {"truncated": True, "note": f"result cut to {MAX_RESULT_CHARS} characters; narrow "
            "the request", "partial": text[:MAX_RESULT_CHARS]}  # fmt: skip


def seen_excerpts(tool: str, result: dict[str, Any]) -> list[Excerpt]:
    """The filing pages a tool result put in front of the model, for context accounting."""
    if tool == "search_filing" and "passages" in result:
        return [Excerpt(result["filing"], "", p["page"] - 1, p["text"]) for p in result["passages"]]
    if tool == "read_section" and result.get("found"):
        pages = result["pages"]
        return [
            Excerpt(result["filing"], "", page - 1, result["text"] if i == 0 else "")
            for i, page in enumerate(pages)
        ]
    return []
