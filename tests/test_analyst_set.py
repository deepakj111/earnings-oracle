"""Fiscal-year labels and gold matching for the analyst set (D-032)."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from filing_analyst.datasets import analyst_filings, analyst_set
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


# ── Numeric gold rules ──────────────────────────────────────────────────────


def test_percentage_change_needs_a_positive_base() -> None:
    from filing_analyst.datasets.analyst_questions import pct_change

    assert pct_change(100.0, 110.0) == pytest.approx(10.0)
    assert pct_change(-2.2e9, -11.8e9) is None  # a deeper loss isn't "+436%"
    assert pct_change(0.0, 5.0) is None


def test_a_share_of_a_negative_base_is_not_computed() -> None:
    from filing_analyst.datasets.analyst_questions import Input, ratio_value

    def inp(v: float) -> Input:
        return Input("BA", "m", "C", 2024, "2024-12-31", v, "d", "a")

    assert ratio_value("capex_to_ocf", [inp(2.2e9), inp(-12.08e9)]) is None  # Boeing FY2024
    assert ratio_value("operating_margin", [inp(-10e9), inp(66.5e9)]) == pytest.approx(-15.04, 0.01)
    assert ratio_value("free_cash_flow", [inp(-12.08e9), inp(2.2e9)]) == pytest.approx(-14.28e9)


def test_peer_rankings_too_close_to_call_are_dropped() -> None:
    from filing_analyst.datasets.analyst_questions import too_close

    assert too_close(24.6, 24.2, "percent") and not too_close(24.6, 24.0, "percent")
    assert too_close(100e9, 98.5e9, "USD") and not too_close(100e9, 97e9, "USD")


def test_screens_leave_out_small_changes_and_need_a_mix() -> None:
    from filing_analyst.datasets.analyst_questions import screen_outcome

    changes = {f"T{i}": (10.0, 11.0) for i in range(7)} | {"F": (10.0, 9.0), "S": (10.0, 10.2)}
    kept, fell = screen_outcome(changes) or ([], [])
    assert "S" not in kept and fell == ["F"] and len(kept) == 8
    assert screen_outcome({f"T{i}": (10.0, 11.0) for i in range(9)}) is None  # nothing fell
    assert screen_outcome(dict(list(changes.items())[:6])) is None  # too few companies


# ── Narrative filters ───────────────────────────────────────────────────────


def test_a_heading_glued_onto_a_driver_sentence_is_removed() -> None:
    from filing_analyst.datasets.analyst_narrative import driver

    d = driver("Europe Europe net sales increased during 2026 compared to 2025 primarily due to "
               "higher net sales of iPhone and Services.", 2026)  # fmt: skip
    assert d is not None and d["subject"] == "Europe net sales"
    assert d["sentence"].startswith("Europe net sales increased")
    # The quote starts where the line does, even when the line's name comes up again later.
    d = driver("Services Services revenue increased 9% primarily due to higher Services revenue "
               "from advertising and the App Store.", 2026)  # fmt: skip
    assert d is not None and d["sentence"].startswith("Services revenue increased 9%")
    assert d["sentence"].endswith("App Store.")


def test_driver_sentences_about_two_directions_or_other_years_are_rejected() -> None:
    from filing_analyst.datasets.analyst_narrative import driver

    both = ("Operating income decreased 13 basis points for fiscal 2026 and increased 15 basis "
            "points for fiscal 2025, primarily due to the factors described above.")  # fmt: skip
    assert driver(both, 2026) is None
    older = ("Cost of sales as a percentage of revenues increased in 2024 compared to 2023 "
             "primarily due to charges on fixed-price contracts.")  # fmt: skip
    assert driver(older, 2025) is None and driver(older, 2024) is not None


def test_a_line_explained_twice_is_dropped_in_either_direction() -> None:
    from filing_analyst.datasets.analyst_narrative import unique_lines

    found = [{"subject": "Total gross margin", "direction": "increased"},
             {"subject": "total gross margin", "direction": "decreased"},
             {"subject": "Product gross margin", "direction": "increased"}]  # fmt: skip
    assert [f["subject"] for f in unique_lines(found)] == ["Product gross margin"]


# ── Earnings releases ───────────────────────────────────────────────────────


def test_release_exhibits_are_found_by_type_not_file_name() -> None:
    from filing_analyst.datasets.analyst_releases import exhibit_documents

    def row(doc: str, kind: str) -> str:
        return f'<td><a href="/Archives/x/{doc}">{doc}</a></td>\n<td scope="row">{kind}</td>'

    page = "\n".join([row("wmt-8k.htm", "8-K"), row("earningsreleasefy27q3.htm", "EX-99.1"),
                      row("deck.htm", "EX-99.2")])  # fmt: skip
    assert exhibit_documents(page, "EX-99.1") == ["earningsreleasefy27q3.htm"]
    assert exhibit_documents(row("a.htm", "EX-99"), "EX-99.1") == ["a.htm"]  # Target, Pfizer
    assert exhibit_documents(row("b.htm", "EX-99.01"), "EX-99.1") == ["b.htm"]


def test_quarters_are_named_by_the_companys_fiscal_year() -> None:
    from filing_analyst.datasets.analyst_releases import quarter_after

    # Microsoft: fiscal 2026 ended June 30, 2026, so September is Q1 of fiscal 2027.
    assert quarter_after(date(2026, 6, 30), 2026, date(2026, 9, 30)) == (2027, 1)
    # Target names years by their start: fiscal 2025 ended January 31, 2026.
    assert quarter_after(date(2026, 1, 31), 2025, date(2026, 10, 31)) == (2026, 3)
    # Costco: 12-week third quarter ending in May, after a year ending August 31.
    assert quarter_after(date(2025, 8, 31), 2025, date(2026, 5, 10)) == (2026, 3)


def test_a_sentences_own_opening_stays_in_the_quote() -> None:
    from filing_analyst.datasets.analyst_narrative import driver

    d = driver("In 2025, consolidated selling, general and administrative expense increased 6% "
               "primarily due to higher technology and incentive costs.", 2025)  # fmt: skip
    assert d is not None and d["sentence"].startswith("In 2025, consolidated")


def test_the_runner_reads_each_question_in_its_own_form() -> None:
    dev = analyst_set.for_split("dev")
    assert len(dev) == 100
    assert len(analyst_set.for_split("test")) == 196
    by_type = {q["type"]: q for q in dev}
    single = analyst_set.as_question(by_type["single"])
    assert single.question_type == "analyst-single" and single.evidence
    assert all(e.text == "" for e in single.evidence)  # strict page evidence
    assert analyst_set.numeric_gold(by_type["single"]) is not None
    # Companies and lists of companies are judged, not scored as numbers.
    assert analyst_set.numeric_gold(by_type["peer"]) is None
    assert analyst_set.numeric_gold(by_type["screen"]) is None
    assert analyst_set.numeric_gold(by_type["unanswerable"]) is None
    unanswerable = analyst_set.as_question(by_type["unanswerable"])
    assert unanswerable.evidence == () and unanswerable.doc_name == ""
    peer = analyst_set.as_question(by_type["peer"])
    assert len({e.doc_name for e in peer.evidence}) == 3
