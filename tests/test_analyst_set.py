"""Fiscal-year labels and gold matching for the analyst set (D-032)."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from filing_analyst.datasets import analyst_filings
from filing_analyst.datasets.analyst_filings import Company, annual_reports, nominal_year
from filing_analyst.datasets.analyst_questions import pages_with
from filing_analyst.facts.companyfacts import Fact
from filing_analyst.ingest.pdf import Page


def companyfacts(years: list[tuple[str, int | None]]) -> dict[str, Any]:
    """One 10-K per (period end, SEC fy), each reporting total assets."""
    entries = [
        {"val": 1.0, "end": end, "form": "10-K", "filed": end, "accn": f"acc-{i}", "fy": fy}
        for i, (end, fy) in enumerate(years)
    ]
    return {"facts": {"us-gaap": {"Assets": {"units": {"USD": entries}}}}}


def labels(monkeypatch: pytest.MonkeyPatch, years: list[tuple[str, int | None]]) -> list[int]:
    monkeypatch.setattr(analyst_filings, "facts", lambda cik: companyfacts(years))
    company = Company("X", "X", "0", "", "")
    return [r.label for r in annual_reports(company)]


def test_a_year_ending_on_january_first_belongs_to_the_december_before() -> None:
    assert nominal_year(date(2023, 1, 1)) == 2022
    assert nominal_year(date(2025, 2, 1)) == 2025
    assert nominal_year(date(2025, 12, 27)) == 2025


def test_labels_follow_the_companys_own_naming(monkeypatch: pytest.MonkeyPatch) -> None:
    # Target-style: a year is named by the calendar year it starts in.
    target = [("2024-02-03", 2023), ("2025-02-01", 2024), ("2026-01-31", 2025)]
    assert labels(monkeypatch, target) == [2023, 2024, 2025]
    # Johnson & Johnson-style 52/53-week year ending on January 1.
    jnj = [("2023-01-01", 2022), ("2023-12-31", 2023), ("2024-12-29", 2024)]
    assert labels(monkeypatch, jnj) == [2022, 2023, 2024]


def test_one_wrong_sec_label_is_outvoted(monkeypatch: pytest.MonkeyPatch) -> None:
    # Salesforce: SEC lists the year ended January 31, 2026 as 2025.
    crm = [("2024-01-31", 2024), ("2025-01-31", 2025), ("2026-01-31", 2025)]
    assert labels(monkeypatch, crm) == [2024, 2025, 2026]


def fact(value: float, unit: str = "USD") -> Fact:
    return Fact("C", value, unit, None, date(2025, 1, 1), "10-K", date(2025, 3, 1), "a")


def test_gold_must_be_printed_at_the_filings_scale() -> None:
    doc = [Page(0, "Revenue 12,345 9,876"), Page(1, "Net loss (1,234)"), Page(2, "EPS 3.10")]
    assert pages_with(fact(12_345e6), doc) == [0]
    assert pages_with(fact(-1_234e6), doc) == [1]  # a loss printed in parentheses
    assert pages_with(fact(3.1, "USD/shares"), doc) == [2]
    assert pages_with(fact(55_555e6), doc) == []  # not printed: the question is dropped


def test_millions_printed_with_one_decimal_count_as_printed() -> None:
    doc = [Page(0, "Total net revenues $ 36,176.2 $ 35,975.6")]
    assert pages_with(fact(36_176.2e6), doc) == [0]
    assert pages_with(fact(36_176.3e6), doc) == []


def test_split_is_stratified_and_depends_only_on_question_text() -> None:
    from filing_analyst.datasets.analyst_set import assign

    items = [{"id": f"a{i}", "type": "single", "question": f"q{i}"} for i in range(9)]
    items += [{"id": f"b{i}", "type": "peer", "question": f"p{i}"} for i in range(3)]
    first = assign(items)
    assert sum(v == "dev" for k, v in first.items() if k.startswith("a")) == 3
    assert sum(v == "dev" for k, v in first.items() if k.startswith("b")) == 1
    renumbered = [{**q, "id": q["id"] + "x"} for q in reversed(items)]
    again = assign(renumbered)
    assert all(again[q["id"] + "x"] == first[q["id"]] for q in items)


def test_the_committed_set_matches_its_frozen_split() -> None:
    from filing_analyst.datasets.analyst_set import check

    assert check() == []
