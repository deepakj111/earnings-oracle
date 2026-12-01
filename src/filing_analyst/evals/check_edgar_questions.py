"""Offline checks of the EDGAR numeric set before any model sees it (D-022).

    python -m filing_analyst.evals.check_edgar_questions

Writes evals/results/edgar/questions_check.json. Per question:
- routing: the filings company + fiscal-year routing keeps, and whether the
  question's own filing is among them;
- oracle: the pages the oracle setting puts in context, and whether every
  gold input value is printed in that context.
No API calls; needs the EDGAR filings and the companyfacts files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from filing_analyst.datasets import edgar
from filing_analyst.datasets.edgar_questions import NumericQuestion, as_question, load_questions
from filing_analyst.evals.answers import ContextBuilder
from filing_analyst.evals.check_companyfacts import printed
from filing_analyst.retrieve.route import Router, filing_from_name

OUT = Path("evals/results/edgar/questions_check.json")


def input_printed(value: float, unit: str, text: str) -> bool:
    if unit == "USD/shares":
        return re.search(rf"(?<![\d.]){re.escape(f'{value:.2f}')}(?!\d)", text) is not None
    return printed(value, text) is not None


def check(questions: list[NumericQuestion]) -> dict[str, Any]:
    router = Router(
        [filing_from_name(f.doc_name, f.company, f.fiscal_year) for f in edgar.filings()]
    )
    contexts = ContextBuilder(None, "edgar_numeric")  # type: ignore[arg-type]  # oracle needs no LLM
    rows: list[dict[str, Any]] = []
    for gold in questions:
        q = as_question(gold)
        kept = sorted(router.route(q.question, "company_year") or [])
        excerpts = contexts.build(q, {"context": "oracle"})
        text = "\n".join(e.text for e in excerpts)
        unit = "USD/shares" if gold.unit == "USD/shares" else "USD"
        rows.append(
            {
                "id": gold.id,
                "doc_name": gold.doc_name,
                "routed_to": kept,
                "own_filing_kept": gold.doc_name in kept,
                "oracle_pages": [e.page for e in excerpts],
                "all_inputs_in_oracle_context": all(
                    input_printed(i.value, unit, text) for i in gold.inputs
                ),
            }
        )
    summary = {
        "questions": len(rows),
        "own_filing_kept_by_routing": sum(r["own_filing_kept"] for r in rows),
        "routed_to_one_filing": sum(len(r["routed_to"]) == 1 for r in rows),
        "oracle_contexts_with_all_inputs": sum(r["all_inputs_in_oracle_context"] for r in rows),
        "mean_oracle_pages": round(sum(len(r["oracle_pages"]) for r in rows) / len(rows), 2),
    }
    return {"summary": summary, "questions": rows}


def main() -> None:
    report = check(load_questions())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
