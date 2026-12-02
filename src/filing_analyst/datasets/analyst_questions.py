"""Numeric questions for the analyst set, with gold answers from SEC XBRL (D-032).

    python -m filing_analyst.datasets.analyst_questions

Writes evals/datasets/analyst_numeric.jsonl.

No model writes or answers anything here. Seven question types:
- single: one reported figure for one company and fiscal year;
- trend: the percentage change in a figure between two fiscal years;
- ratio: a ratio of two figures, such as operating margin or capex to operating cash flow;
- peer: which of three peers had the highest or lowest value of a ratio;
- screen: which of a list of companies had a ratio fall from one year to the next;
- unanswerable: a line the company doesn't report and that can't be computed from what
  it does (a bank's gross margin, Netflix's inventory turnover). The XBRL concepts must
  be absent and the filing's text must never name the line;
- false_premise: asks why a figure moved one way when it moved the other by 5% or more.

Gold rules:
- Every value is the one reported in a specific 10-K, matched by accession number:
  a single figure or ratio comes from that year's own 10-K; a trend or screen takes
  both years from the later 10-K, as the company itself compares them.
- A candidate is kept only if every input number is printed in its 10-K's text. The
  pages where it appears are its evidence. This catches a wrong concept or sign.
- Peer and screen questions leave out any comparison that is too close to call
  (gap under 0.5 points between the top two, or a change under 0.3 points), so
  gold doesn't depend on rounding.
- Fiscal years are the company's own labels (`analyst_filings`). Peer and screen
  questions say "each company's fiscal 2025", since their years end on different dates.

Tolerances follow the judge rubric (judge-v2): money within 1%; percentages within
0.1 points, or 0.2 for a percentage change; per-share amounts within one cent.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from filing_analyst.datasets.analyst_filings import (
    AnnualReport,
    Company,
    companies,
    facts,
    pages,
    path_for,
    report_for,
)
from filing_analyst.evals.check_companyfacts import printed
from filing_analyst.facts.companyfacts import Fact, annual_values
from filing_analyst.ingest.pdf import Page

OUT = Path("evals/datasets/analyst_numeric.jsonl")
REPORT_OUT = Path("evals/results/analyst/numeric_build.json")


@dataclass(frozen=True)
class Metric:
    label: str  # how a question names it
    concepts: tuple[str, ...]  # tried in order; companies tag the same line differently
    unit: str = "USD"  # USD or USD/shares
    banks: bool = False  # True: also asked of banks; most of these lines don't apply to them


METRICS = {
    "revenue": Metric("total revenue", ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "RevenuesNetOfInterestExpense"), banks=True),  # noqa: E501
    "gross_profit": Metric("gross profit", ("GrossProfit",)),
    "operating_income": Metric("operating income", ("OperatingIncomeLoss",)),
    "net_income": Metric("net income attributable to shareholders", ("NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"), banks=True),  # noqa: E501
    "eps_diluted": Metric("diluted earnings per share", ("EarningsPerShareDiluted",), "USD/shares", banks=True),  # noqa: E501
    "operating_cash_flow": Metric("net cash provided by operating activities", ("NetCashProvidedByUsedInOperatingActivities",)),  # noqa: E501
    "capex": Metric("capital expenditures (payments for property, plant and equipment)", ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets", "PaymentsToAcquireOilAndGasPropertyAndEquipment")),  # noqa: E501
    "rnd": Metric("research and development expense", ("ResearchAndDevelopmentExpense",)),
    "buybacks": Metric("cash spent repurchasing common stock", ("PaymentsForRepurchaseOfCommonStock",), banks=True),  # noqa: E501
    "dividends": Metric("cash dividends paid", ("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"), banks=True),  # noqa: E501
    "total_assets": Metric("total assets", ("Assets",), banks=True),
    "net_interest_income": Metric("net interest income", ("InterestIncomeExpenseNet",), banks=True),
}  # fmt: skip
FLOW_ONLY = {"total_assets"}  # balance-sheet items: a 10-K shows two years, not three


@dataclass(frozen=True)
class Ratio:
    label: str
    parts: tuple[str, str]  # metric names: numerator, denominator (or two addends)
    combine: Callable[[float, float], float]
    unit: str  # percent or USD


def pct(a: float, b: float) -> float:
    return a / b * 100


RATIOS = {
    "gross_margin": Ratio("gross margin (gross profit as a percentage of total revenue)", ("gross_profit", "revenue"), pct, "percent"),  # noqa: E501
    "operating_margin": Ratio("operating margin (operating income as a percentage of total revenue)", ("operating_income", "revenue"), pct, "percent"),  # noqa: E501
    "net_margin": Ratio("net margin (net income attributable to shareholders as a percentage of total revenue)", ("net_income", "revenue"), pct, "percent"),  # noqa: E501
    "capex_intensity": Ratio("capital expenditures as a percentage of total revenue", ("capex", "revenue"), pct, "percent"),  # noqa: E501
    "capex_to_ocf": Ratio("capital expenditures as a percentage of net cash provided by operating activities", ("capex", "operating_cash_flow"), pct, "percent"),  # noqa: E501
    "rnd_intensity": Ratio("research and development expense as a percentage of total revenue", ("rnd", "revenue"), pct, "percent"),  # noqa: E501
    "free_cash_flow": Ratio("free cash flow (net cash provided by operating activities minus capital expenditures)", ("operating_cash_flow", "capex"), lambda a, b: a - b, "USD"),  # noqa: E501
    "shareholder_returns": Ratio("cash returned to shareholders (stock repurchases plus dividends paid)", ("buybacks", "dividends"), lambda a, b: a + b, "USD"),  # noqa: E501
}  # fmt: skip


@dataclass
class Input:
    ticker: str
    metric: str
    concept: str
    fiscal_year: int
    period_end: str
    value: float
    doc_name: str
    accession: str
    pages: list[int] = field(default_factory=list)


@dataclass
class AnalystQuestion:
    id: str
    type: str  # single | trend | ratio | peer | screen
    question: str
    answer: str  # gold, as text
    value: Any  # number, company name, or list of names
    unit: str  # USD millions | USD/shares | percent | company | companies
    tolerance: dict[str, float]
    tickers: list[str]
    fiscal_years: list[int]
    inputs: list[Input]
    detail: str  # how the gold was computed, for the judge and for review


class Build:
    """Values as reported in a given 10-K, with the pages that print them."""

    def __init__(self) -> None:
        self.by_ticker = {c.ticker: c for c in companies()}
        self._pages: dict[str, list[Page]] = {}
        self.dropped: list[str] = []

    def doc(self, report: AnnualReport) -> list[Page]:
        if report.doc_name not in self._pages:
            self._pages[report.doc_name] = pages(report) if path_for(report).exists() else []
        return self._pages[report.doc_name]

    def value(self, ticker: str, metric: str, year: int, source: AnnualReport) -> Input | None:
        """`metric` for fiscal `year`, as reported in the 10-K `source`."""
        company = self.by_ticker[ticker]
        if company.peer_group == "banks" and not METRICS[metric].banks:
            return None
        own = report_for(company, year)
        if own is None:
            return None
        m = METRICS[metric]
        unit = m.unit
        for concept in m.concepts:
            for f in annual_values(facts(company.cik), concept, unit):
                if f.accession == source.accession and f.end == own.period_end:
                    found = pages_with(f, self.doc(source))
                    if not found:
                        self.dropped.append(f"{source.doc_name}:{metric}:FY{year}: not printed")
                        return None
                    return Input(ticker, metric, concept, year, str(f.end), f.value,
                                 source.doc_name, source.accession, found)  # fmt: skip
        return None


def pages_with(fact: Fact, doc: list[Page]) -> list[int]:
    if fact.unit == "USD/shares":
        number = f"{abs(fact.value):.2f}"
        pattern = re.compile(rf"(?<![\d.]){re.escape(number)}(?!\d)")
        return [p.index for p in doc if pattern.search(p.text)]
    value = abs(fact.value)
    # Some filers (Starbucks) print millions with one decimal: $36,176.2.
    tenth = f"{value / 1e6:,.1f}" if value % 1e5 == 0 else None
    one_decimal = re.compile(rf"(?<![\d,.]){re.escape(tenth)}(?!\d)") if tenth else None
    return [
        p.index
        for p in doc
        if printed(value, p.text) or (one_decimal is not None and one_decimal.search(p.text))
    ]


def money(value: float) -> str:
    return f"${value / 1e6:,.0f} million"


def rng(kind: str) -> random.Random:
    # Not for security: a fixed seed per question type, so the selection never changes.
    return random.Random(int(hashlib.sha256(kind.encode()).hexdigest()[:8], 16))  # noqa: S311


def name(b: Build, ticker: str) -> str:
    return b.by_ticker[ticker].name


def owner(b: Build, ticker: str) -> str:
    """The possessive: Walmart's, McDonald's (not McDonald's's)."""
    n = name(b, ticker)
    return n if n.endswith("'s") else f"{n}'s"


def single(b: Build, ticker: str, metric: str, year: int) -> AnalystQuestion | None:
    report = report_for(b.by_ticker[ticker], year)
    if report is None:
        return None
    i = b.value(ticker, metric, year, report)
    if i is None:
        return None
    m = METRICS[metric]
    if m.unit == "USD/shares":
        answer, value, unit, tol = f"${i.value:.2f}", i.value, "USD/shares", {"absolute": 0.01}
    else:
        answer, value, unit, tol = money(i.value), i.value / 1e6, "USD millions", {"relative": 0.01}
    q = f"What was {owner(b, ticker)} {m.label} for fiscal {year}?"
    detail = f"{i.concept} FY{year} = {i.value:,.2f}, as reported in {i.doc_name}"
    return AnalystQuestion("", "single", q, answer, value, unit, tol, [ticker], [year], [i], detail)


def pct_change(before: float, after: float) -> float | None:
    """Percentage change, or None from a base of zero or less: a loss of $2.2B growing to
    $11.8B is "+436%" by the formula, though it got worse."""
    if before <= 0:
        return None
    return (after / before - 1) * 100


def trend(b: Build, ticker: str, metric: str, y0: int, y1: int) -> AnalystQuestion | None:
    source = report_for(b.by_ticker[ticker], y1)
    if source is None:
        return None
    a, c = b.value(ticker, metric, y0, source), b.value(ticker, metric, y1, source)
    if a is None or c is None or (change := pct_change(a.value, c.value)) is None:
        return None
    q = (f"By what percentage did {owner(b, ticker)} {METRICS[metric].label} change from "
         f"fiscal {y0} to fiscal {y1}? Round to one decimal place.")  # fmt: skip
    detail = f"{c.value:,.0f} / {a.value:,.0f} - 1, both as reported in {c.doc_name}"
    return AnalystQuestion("", "trend", q, f"{change:+.1f}%", round(change, 1), "percent",
                           {"absolute": 0.2}, [ticker], [y0, y1], [a, c], detail)  # fmt: skip


def ratio_inputs(
    b: Build, ticker: str, ratio: str, year: int, source: AnnualReport
) -> list[Input] | None:
    found = [b.value(ticker, part, year, source) for part in RATIOS[ratio].parts]
    if any(i is None for i in found):
        return None
    return [i for i in found if i is not None]


def ratio_value(ratio: str, inputs: list[Input]) -> float | None:
    if RATIOS[ratio].unit == "percent" and inputs[1].value <= 0:
        # A share of a negative base has no meaning: Boeing's FY2024 operating cash flow
        # was negative, which would make its capex "-18.5% of operating cash flow".
        return None
    # Payments are tagged as positive outflows, so free cash flow is OCF minus capex.
    return RATIOS[ratio].combine(inputs[0].value, inputs[1].value)


def ratio_q(b: Build, ticker: str, ratio: str, year: int) -> AnalystQuestion | None:
    source = report_for(b.by_ticker[ticker], year)
    if source is None:
        return None
    inputs = ratio_inputs(b, ticker, ratio, year, source)
    if inputs is None or (v := ratio_value(ratio, inputs)) is None:
        return None
    r = RATIOS[ratio]
    if r.unit == "percent":
        answer, value, unit, tol = f"{v:.1f}%", round(v, 1), "percent", {"absolute": 0.1}
        rounding = " Round to one decimal place."
    else:
        answer, value, unit, tol = money(v), v / 1e6, "USD millions", {"relative": 0.01}
        rounding = ""
    q = f"What was {owner(b, ticker)} {r.label} for fiscal {year}?{rounding}"
    detail = "; ".join(f"{i.concept} = {i.value:,.0f}" for i in inputs) + f" ({source.doc_name})"
    return AnalystQuestion(
        "", "ratio", q, answer, value, unit, tol, [ticker], [year], inputs, detail
    )


def too_close(first: float, second: float, unit: str) -> bool:
    """A peer ranking too close to call: under 0.5 points for a percentage, under 2% of
    the leader's value for an amount."""
    gap = abs(first - second)
    return gap < 0.5 if unit == "percent" else gap < 0.02 * abs(first)


MIN_CHANGE = 0.3  # points: a smaller change in a screen is too close to call
MIN_SCREENED = 8  # companies left in a screen's list


def screen_outcome(changes: dict[str, tuple[float, float]]) -> tuple[list[str], list[str]] | None:
    """Which companies a screen lists and which of them fell. A company whose change is under
    MIN_CHANGE is left out of the list; the screen needs MIN_SCREENED companies, and at
    least one that fell and one that didn't."""
    kept = [t for t, (v0, v1) in changes.items() if abs(v1 - v0) >= MIN_CHANGE]
    fell = [t for t in kept if changes[t][1] < changes[t][0]]
    if len(kept) < MIN_SCREENED or not fell or len(fell) == len(kept):
        return None
    return kept, fell


def peer(
    b: Build, group: list[str], ratio: str, year: int, highest: bool
) -> AnalystQuestion | None:
    scored = []
    inputs: list[Input] = []
    for t in group:
        source = report_for(b.by_ticker[t], year)
        found = ratio_inputs(b, t, ratio, year, source) if source else None
        if found is None or (v := ratio_value(ratio, found)) is None:
            return None  # every peer must have the figure, or the question is unfair
        scored.append((v, t))
        inputs += found
    scored.sort(reverse=highest)
    if too_close(scored[0][0], scored[1][0], RATIOS[ratio].unit):
        b.dropped.append(f"peer:{'/'.join(group)}:{ratio}:FY{year}: too close")
        return None
    names = [name(b, t) for t in group]
    word = "highest" if highest else "lowest"
    q = (f"Comparing each company's fiscal {year}, which of {names[0]}, {names[1]} and {names[2]} "
         f"had the {word} {RATIOS[ratio].label}?")  # fmt: skip
    detail = "; ".join(
        f"{name(b, t)} {v:.1f}" + ("%" if RATIOS[ratio].unit == "percent" else "")
        for v, t in scored
    )
    winner = name(b, scored[0][1])
    return AnalystQuestion("", "peer", q, winner, winner, "company", {}, list(group), [year],
                           inputs, detail)  # fmt: skip


def screen(b: Build, tickers: list[str], ratio: str, y0: int, y1: int) -> AnalystQuestion | None:
    changes: dict[str, tuple[float, float]] = {}
    used: dict[str, list[Input]] = {}
    for t in tickers:
        source = report_for(b.by_ticker[t], y1)
        if source is None:
            continue
        before = ratio_inputs(b, t, ratio, y0, source)
        after = ratio_inputs(b, t, ratio, y1, source)
        if before is None or after is None:
            continue
        v0, v1 = ratio_value(ratio, before), ratio_value(ratio, after)
        if v0 is None or v1 is None:
            continue
        changes[t], used[t] = (v0, v1), before + after
    outcome = screen_outcome(changes)
    if outcome is None:
        b.dropped.append(f"screen:{ratio}:FY{y0}-{y1}: {len(changes)} companies with the ratio")
        return None
    kept, fallers = outcome
    fell = [name(b, t) for t in fallers]
    inputs = [i for t in kept for i in used[t]]
    lines = [f"{name(b, t)} {changes[t][0]:.1f} -> {changes[t][1]:.1f}" for t in kept]
    listed = ", ".join(name(b, t) for t in kept)
    q = (f"Of the following companies, which had a lower {RATIOS[ratio].label} in their fiscal "
         f"{y1} than in their fiscal {y0}: {listed}? List every one that did.")  # fmt: skip
    return AnalystQuestion("", "screen", q, ", ".join(sorted(fell)), sorted(fell), "companies",
                           {}, kept, [y0, y1], inputs, "; ".join(lines))  # fmt: skip


@dataclass(frozen=True)
class Missing:
    question: str  # with {owner} and {year}
    line: str  # what the filing doesn't report
    concepts: tuple[str, ...]  # none may be reported for the year
    absent: tuple[str, ...]  # regexes that must match nowhere in the 10-K's text


MISSING = {
    "gross_margin": Missing(
        "What was {owner} gross margin for fiscal {year}?",
        "gross profit or cost of revenue, so gross margin can't be computed",
        ("GrossProfit", "CostOfRevenue", "CostOfGoodsAndServicesSold"),
        (r"gross (profit|margin)", r"cost of (goods|sales|revenue)"),
    ),
    "operating_income": Missing(
        "What was {owner} operating income for fiscal {year}?",
        "an operating income line",
        ("OperatingIncomeLoss",),
        (r"operating income|income from operations|operating profit",),
    ),
    "inventory_turnover": Missing(
        "What was {owner} inventory turnover for fiscal {year}?",
        "inventory, so inventory turnover doesn't apply",
        ("InventoryNet",),
        (r"\binventor(y|ies)\b",),
    ),
}


def unanswerable(b: Build, ticker: str, kind: str) -> AnalystQuestion | None:
    """On the company's latest 10-K in the set."""
    company = b.by_ticker[ticker]
    reports = [r for r in annual_reports_in_set(company)]
    if not reports:
        return None
    report = reports[-1]
    m = MISSING[kind]
    data = facts(company.cik)
    for concept in m.concepts:
        if any(f.accession == report.accession for f in annual_values(data, concept)):
            return None
    text = "\n".join(p.text for p in b.doc(report))
    if not text or any(re.search(pattern, text, re.IGNORECASE) for pattern in m.absent):
        return None
    q = m.question.format(owner=owner(b, ticker), year=report.label)
    answer = f"Not reported: {owner(b, ticker)} fiscal {report.label} 10-K reports no {m.line}."
    detail = (f"No {'/'.join(m.concepts)} in XBRL for {report.doc_name}; "
              f"no match for {' or '.join(m.absent)} in its text")  # fmt: skip
    return AnalystQuestion("", "unanswerable", q, answer, None, "none", {}, [ticker],
                           [report.label], [], detail)  # fmt: skip


def false_premise(b: Build, ticker: str, metric: str, y0: int, y1: int) -> AnalystQuestion | None:
    t = trend(b, ticker, metric, y0, y1)
    if t is None or abs(t.value) < 5:
        return None
    a, c = t.inputs
    said, did = ("decline", "rose") if t.value > 0 else ("increase", "fell")
    q = (f"Why did {owner(b, ticker)} {METRICS[metric].label} {said} from fiscal {y0} to "
         f"fiscal {y1}?")  # fmt: skip
    answer = (f"False premise: it {did}, from {money(a.value)} to {money(c.value)} "
              f"({t.value:+.1f}%).")  # fmt: skip
    return AnalystQuestion("", "false_premise", q, answer, t.value, "percent", {"absolute": 0.2},
                           [ticker], [y0, y1], [a, c], t.detail)  # fmt: skip


def annual_reports_in_set(company: Company) -> list[AnnualReport]:
    return [r for r in (report_for(company, y) for y in (2023, 2024, 2025, 2026)) if r]


def generate() -> tuple[list[AnalystQuestion], list[str]]:
    b = Build()
    cos = companies()
    tickers = [c.ticker for c in cos]
    out: list[AnalystQuestion] = []

    r = rng("single")
    for t in tickers:  # two figures per company, different metrics and years
        options = [(m, y) for m in METRICS for y in (2023, 2024, 2025, 2026)]
        r.shuffle(options)
        made = 0
        for m, y in options:
            if made == 2:
                break
            if (q := single(b, t, m, y)) is not None:
                out.append(q)
                made += 1

    r = rng("trend")
    for t in tickers:  # one per company: a flow over one or two years
        spans = [(m, y1 - span, y1) for m in METRICS for y1 in (2024, 2025, 2026)
                   for span in (1, 2) if not (m in FLOW_ONLY and span > 1)]  # fmt: skip
        r.shuffle(spans)
        for m, y0, y1 in spans:
            if (q := trend(b, t, m, y0, y1)) is not None:
                out.append(q)
                break

    r = rng("ratio")
    for t in tickers:  # two per company
        options = [(k, y) for k in RATIOS for y in (2023, 2024, 2025, 2026)]
        r.shuffle(options)
        made = 0
        seen: set[str] = set()
        for k, y in options:
            if made == 2:
                break
            if k in seen:
                continue
            if (q := ratio_q(b, t, k, y)) is not None:
                out.append(q)
                seen.add(k)
                made += 1

    r = rng("peer")
    groups: dict[str, list[str]] = {}
    for c in cos:
        groups.setdefault(c.peer_group, []).append(c.ticker)
    for members in groups.values():  # up to three per peer group
        choices = [(k, y, h) for k in RATIOS for y in (2024, 2025) for h in (True, False)]
        r.shuffle(choices)
        made = 0
        used: set[str] = set()
        for k, y, h in choices:
            if made == 3:
                break
            if k in used:
                continue
            if (q := peer(b, members, k, y, h)) is not None:
                out.append(q)
                used.add(k)
                made += 1

    r = rng("screen")
    non_banks = [t for t in tickers if b.by_ticker[t].peer_group != "banks"]
    for k in ("gross_margin", "operating_margin", "net_margin", "capex_intensity", "rnd_intensity",
              "capex_to_ocf"):  # fmt: skip
        for y0, y1 in ((2023, 2024), (2024, 2025)):
            pool = non_banks[:]
            r.shuffle(pool)
            if (q := screen(b, pool[:14], k, y0, y1)) is not None:
                out.append(q)

    for t in tickers:
        for kind in MISSING:
            if (q := unanswerable(b, t, kind)) is not None:
                out.append(q)

    r = rng("false_premise")
    for t in tickers[::2]:  # every other company: one each
        spans = [(m, y1 - 1, y1) for m in ("revenue", "net_income", "operating_cash_flow")
                 for y1 in (2024, 2025, 2026)]  # fmt: skip
        r.shuffle(spans)
        for m, y0, y1 in spans:
            if (q := false_premise(b, t, m, y0, y1)) is not None:
                out.append(q)
                break

    counts: dict[str, int] = {}
    for q in out:
        counts[q.type] = counts.get(q.type, 0) + 1
        q.id = f"analyst_{q.type}_{counts[q.type]:03d}"
    return out, b.dropped


def main() -> None:
    questions, dropped = generate()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(asdict(q)) + "\n" for q in questions))
    by_type: dict[str, int] = {}
    for q in questions:
        by_type[q.type] = by_type.get(q.type, 0) + 1
    report: dict[str, Any] = {
        "questions": len(questions),
        "by_type": by_type,
        "dropped": sorted(set(dropped)),
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n")
    for q in questions:
        print(f"{q.id:22} {q.answer[:40]:40} {q.question[:90]}")
    print(
        json.dumps({k: v for k, v in report.items() if k != "dropped"}),
        len(report["dropped"]),
        "dropped",
    )


if __name__ == "__main__":
    main()
