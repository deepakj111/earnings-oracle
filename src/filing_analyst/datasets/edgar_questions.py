"""Numeric questions over the EDGAR corpus, with gold answers from SEC XBRL.

    python -m filing_analyst.datasets.edgar_questions  # writes evals/datasets/edgar_numeric.jsonl

No model writes or answers anything here. For each company's latest 10-K:
revenue, net income, diluted EPS, operating cash flow, revenue growth and
operating margin. For the 10-K before it: revenue and net income.

- Every input value is the one reported in the filing the question is about
  (matched by accession), not a later restatement: after a stock split, a
  later 10-K restates EPS, but the question's filing shows the original.
- A question is kept only if each input number is printed in that filing's
  parsed text. The pages where it appears are recorded as evidence pages, so
  retrieval on this set is scored exactly like FinanceBench.
- Tolerances follow the judge rubric (judge-v2): money within 1%; percentages
  and per-share amounts within one unit of the stated decimal.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from filing_analyst.datasets.edgar import Filing, filings, pages
from filing_analyst.datasets.financebench import Evidence, Question
from filing_analyst.evals.check_companyfacts import printed
from filing_analyst.facts.companyfacts import REVENUE, Fact, annual_values, load
from filing_analyst.ingest.pdf import Page

OUT = Path("evals/datasets/edgar_numeric.jsonl")
NAMES = {"NVDA": "NVIDIA", "WMT": "Walmart", "NFLX": "Netflix", "UNH": "UnitedHealth Group"}


@dataclass
class Input:
    concept: str
    fiscal_year: int
    value: float
    accession: str
    pages: list[int] = field(default_factory=list)


@dataclass
class NumericQuestion:
    id: str
    ticker: str
    doc_name: str
    fiscal_year: int
    kind: str  # lookup | derived
    metric: str
    question: str
    answer: str
    value: float
    unit: str
    tolerance: dict[str, float]
    inputs: list[Input]
    evidence_pages: list[int]
    filed: str


def reported(
    data: dict[str, Any], concepts: list[str], filing: Filing, year: int, unit: str = "USD"
) -> Fact | None:
    """The value for fiscal `year` as reported in `filing` itself."""
    for concept in concepts:
        for f in annual_values(data, concept, unit):
            if f.accession == filing.accession and f.end.year == year:
                return f
    return None


def pages_with(value: float, unit: str, doc: list[Page]) -> list[int]:
    if unit == "USD/shares":
        pattern = re.compile(rf"(?<![\d.]){re.escape(f'{value:.2f}')}(?![\d])")
        return [p.index for p in doc if pattern.search(p.text)]
    return [p.index for p in doc if printed(value, p.text)]


def pct_change(new: float, old: float) -> float:
    return round((new / old - 1) * 100, 1)


def margin(part: float, whole: float) -> float:
    return round(part / whole * 100, 1)


def millions(value: float) -> str:
    """Display text in whole millions; the exact value (Netflix reports in thousands) stays in
    the question's `value` field, and scoring uses a 1% tolerance."""
    return f"${value / 1e6:,.0f} million"


# metric -> (concepts per input, unit, kind, question template, combine)
Metric = tuple[list[list[str]], str, str, str, Callable[..., float] | None]
METRICS: dict[str, Metric] = {
    "revenue": ([REVENUE], "USD", "lookup",
                "What were {name}'s total revenues for fiscal year {fy} ({period}), "
                "in millions of US dollars?", None),
    "net_income": ([["NetIncomeLoss"]], "USD", "lookup",
                   "What was net income attributable to {name} for fiscal year {fy} ({period}), "
                   "in millions of US dollars?", None),
    "eps_diluted": ([["EarningsPerShareDiluted"]], "USD/shares", "lookup",
                    "What were {name}'s diluted earnings per share for fiscal year {fy} "
                    "({period})?", None),
    "operating_cash_flow": ([["NetCashProvidedByUsedInOperatingActivities"]], "USD", "lookup",
                            "How much net cash did {name} provide from operating activities in "
                            "fiscal year {fy} ({period}), in millions of US dollars?", None),
    "revenue_growth": ([REVENUE, REVENUE], "percent", "derived",
                       "By what percentage did {name}'s total revenues change from fiscal year "
                       "{prev} to fiscal year {fy}? Round to one decimal place.", pct_change),
    "operating_margin": ([["OperatingIncomeLoss"], REVENUE], "percent", "derived",
                         "What was {name}'s operating margin (operating income as a percentage "
                         "of total revenues) for fiscal year {fy}? Round to one decimal place.",
                         margin),
}  # fmt: skip
LATEST = ["revenue", "net_income", "eps_diluted", "operating_cash_flow", "revenue_growth",
          "operating_margin"]  # fmt: skip
PREVIOUS = ["revenue", "net_income"]


def build(
    metric: str, filing: Filing, data: dict[str, Any], doc: list[Page]
) -> NumericQuestion | None:
    concept_lists, unit, kind, template, combine = METRICS[metric]
    fact_unit = "USD/shares" if unit == "USD/shares" else "USD"
    years = (
        [filing.fiscal_year, filing.fiscal_year - 1]
        if metric == "revenue_growth"
        else [filing.fiscal_year] * len(concept_lists)
    )
    inputs = []
    for concepts, year in zip(concept_lists, years, strict=True):
        fact = reported(data, concepts, filing, year, fact_unit)
        if fact is None:
            return None
        found = pages_with(fact.value, fact_unit, doc)
        if not found:
            return None  # not printed in the filing: can't serve as gold
        inputs.append(Input(fact.concept, year, fact.value, fact.accession, found))

    if combine is None:
        value = inputs[0].value
        if unit == "USD":
            answer, value, tol = millions(value), value / 1e6, {"relative": 0.01}
        else:
            answer, tol = f"${value:.2f}", {"absolute": 0.01}
    else:
        value = combine(*(i.value for i in inputs))
        answer, tol = f"{value:.1f}%", {"absolute": 0.1}
    period = (
        f"the year ended {filing.period_end:%B} {filing.period_end.day}, {filing.period_end.year}"
    )
    question = template.format(
        name=NAMES[filing.ticker], fy=filing.fiscal_year, prev=filing.fiscal_year - 1, period=period
    )
    evidence = sorted({p for i in inputs for p in i.pages})
    return NumericQuestion(
        id="", ticker=filing.ticker, doc_name=filing.doc_name, fiscal_year=filing.fiscal_year,
        kind=kind, metric=metric, question=question, answer=answer, value=value,
        unit="USD millions" if unit == "USD" else unit, tolerance=tol, inputs=inputs,
        evidence_pages=evidence, filed=str(filing.filed),
    )  # fmt: skip


def generate() -> tuple[list[NumericQuestion], list[str]]:
    by_ticker: dict[str, list[Filing]] = {}
    for f in filings():
        by_ticker.setdefault(f.ticker, []).append(f)
    questions, dropped = [], []
    for ticker in NAMES:
        data = load(ticker)
        ordered = sorted(by_ticker.get(ticker, []), key=lambda f: f.fiscal_year)
        plan = [(ordered[-1], LATEST)] + ([(ordered[-2], PREVIOUS)] if len(ordered) > 1 else [])
        for filing, metrics in plan:
            doc = pages(filing)
            for metric in metrics:
                q = build(metric, filing, data, doc)
                if q is None:
                    dropped.append(f"{filing.doc_name}:{metric}")
                else:
                    questions.append(q)
    for i, q in enumerate(questions, 1):
        q.id = f"edgar_num_{i:03d}"
    return questions, dropped


def load_questions(path: Path = OUT) -> list[NumericQuestion]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        record["inputs"] = [Input(**i) for i in record["inputs"]]
        out.append(NumericQuestion(**record))
    return out


def as_question(q: NumericQuestion) -> Question:
    """The same question in the runner's FinanceBench form.

    Evidence pages carry no snippet, so evidence matching is strict: the pages
    where the input numbers are printed. The justification tells the judge where
    the gold value comes from, as FinanceBench's justifications do.
    """
    parts = [
        f"{i.concept} FY{i.fiscal_year} = {i.value:,.2f}" if q.unit == "USD/shares"
        else f"{i.concept} FY{i.fiscal_year} = {i.value / 1e6:,.1f} million"
        for i in q.inputs
    ]  # fmt: skip
    return Question(
        id=q.id,
        company=NAMES[q.ticker],
        doc_name=q.doc_name,
        question=q.question,
        answer=q.answer,
        question_type=f"edgar-{q.kind}",
        question_reasoning=None,
        evidence=tuple(Evidence(q.doc_name, page, "") for page in q.evidence_pages),
        justification=f"SEC XBRL, as reported in {q.doc_name}: " + "; ".join(parts),
    )


def main() -> None:
    questions, dropped = generate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(asdict(q)) + "\n" for q in questions))
    for q in questions:
        print(f"{q.id} {q.doc_name:22} {q.metric:20} {q.answer:>18}  pages {q.evidence_pages[:5]}")
    print(f"{len(questions)} questions written to {OUT}; dropped: {dropped or 'none'}")


if __name__ == "__main__":
    main()
