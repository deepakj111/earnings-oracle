"""Tests for the FinanceBench gold check. The model is a fake; everything else is real."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from filing_analyst.cache import ResponseCache
from filing_analyst.datasets.financebench import Evidence, Question
from filing_analyst.evals.gold_check import build_prompt, check, evidence_text, parse, summarize
from filing_analyst.llm import LLM


def question(qid: str = "q1", qtype: str = "metrics-generated") -> Question:
    ev = Evidence("DOC_2022_10K", 1, "Capex was $1,577 million.")
    return Question(qid, "Co", "DOC_2022_10K", "What was capex?", "$1577.00", qtype, None,
                    (ev, ev), justification="From the cash flow statement.")  # fmt: skip


PAGES = {"DOC_2022_10K": ["cover page", "Cash flow statement ... capex 1,577"]}


def test_evidence_gives_excerpts_and_each_page_once() -> None:
    text = evidence_text(question(), PAGES)
    assert "Capex was $1,577 million." in text
    assert text.count("[DOC_2022_10K, page 1]") == 1
    assert "cover page" not in text


def test_prompt_has_question_gold_and_justification() -> None:
    prompt = build_prompt(question(), "EVIDENCE")
    for part in ("EVIDENCE", "What was capex?", "$1577.00", "From the cash flow statement."):
        assert part in prompt


@pytest.mark.parametrize("text", ["not json", '{"verdict": "maybe"}', "[]"])
def test_parse_rejects_bad_output(text: str) -> None:
    with pytest.raises(RuntimeError):
        parse(text)


def test_check_with_a_fake_model(tmp_path: Path) -> None:
    reply = {"own_answer": "1577", "verdict": "supported", "issue": ""}

    class Models:
        def generate_content(self, **kwargs: Any) -> Any:
            usage = SimpleNamespace(prompt_token_count=3, candidates_token_count=2,
                                    thoughts_token_count=0)  # fmt: skip
            return SimpleNamespace(text=json.dumps(reply), usage_metadata=usage)

    llm = LLM(client=SimpleNamespace(models=Models()), cache=ResponseCache(tmp_path / "c.db"))
    row = check(question(), PAGES, llm, "m")
    assert (row["id"], row["verdict"], row["gold"]) == ("q1", "supported", "$1577.00")


def test_summary_rates_disputes_and_dev_crosstab() -> None:
    rows = [
        {"id": "a", "question_type": "t1", "verdict": "supported"},
        {"id": "b", "question_type": "t1", "verdict": "wrong"},
        {"id": "c", "question_type": "t2", "verdict": "ambiguous"},
        {"id": "d", "question_type": "t2", "verdict": "supported"},
    ]
    assignment = {"a": "dev", "b": "dev", "c": "test", "d": "test"}
    out = summarize(rows, assignment, {"b", "d"}, {"a": "correct", "b": "incorrect"})
    assert out["all"]["flagged"] == 2 and out["all"]["rate"] == 0.5
    assert out["by_split"]["dev"]["flagged"] == 1
    assert out["by_type"]["t2"]["ambiguous"] == 1
    assert out["known_disputes_flagged"] == {"b": True, "d": False}
    assert out["dev_label_vs_flag"] == {"correct/not_flagged": 1, "incorrect/flagged": 1}
