"""calculator and read_section (D-033). No network."""

from __future__ import annotations

import pytest

from filing_analyst.ingest.pdf import Page
from filing_analyst.tools.calc import CalcError, calculate
from filing_analyst.tools.sections import heading_of, sections


def test_ratios_and_growth_with_steps() -> None:
    out = calculate("capex / ocf * 100", {"capex": 2_821e6, "ocf": 12_885e6})
    assert out["result"] == pytest.approx(21.894, abs=1e-3) and len(out["steps"]) == 2
    cagr = calculate("((end / start) ** (1 / 3) - 1) * 100", {"end": 133.0, "start": 100.0})
    assert cagr["result"] == pytest.approx(9.97, abs=0.01)
    assert calculate("-a + 2", {"a": 5})["result"] == -3


@pytest.mark.parametrize("expression", [
    "__import__('os').system('ls')", "open('x')", "a.b", "[1, 2]", "x if y else z",
    "unknown * 2", "1 / 0", "2 ** 1000", "(-8) ** 0.5", "1 +",
])  # fmt: skip
def test_anything_but_arithmetic_on_given_inputs_is_refused(expression: str) -> None:
    with pytest.raises(CalcError):
        calculate(expression, {"a": 1.0})


def test_headings_on_their_own_line_count_and_contents_rows_do_not() -> None:
    assert heading_of("Item 7. Management's Discussion and Analysis") == (
        "7", "Management's Discussion and Analysis")  # fmt: skip
    assert heading_of("ITEM 7.MANAGEMENT'S DISCUSSION AND ANALYSIS")[0] == "7"  # type: ignore[index]
    assert heading_of("Item 1A—Risk Factors") == ("1A", "Risk Factors")
    assert heading_of("ITEM 1A. | RISK FACTORS") == ("1A", "RISK FACTORS")  # two-cell heading
    assert heading_of("Item 1A | Risk Factors | 14") is None  # contents row
    assert heading_of("Item 7. Management's Discussion and Analysis 28") is None  # page number


def doc(*pages: str) -> list[Page]:
    return [Page(i, t) for i, t in enumerate(pages)]


def test_the_section_is_the_longest_match_not_the_table_of_contents() -> None:
    filing = doc(
        "Contents\nItem 1A. Risk Factors\nItem 7. Management's Discussion",
        "Item 1A. Risk Factors\n" + "risk " * 300,
        "Item 7. Management's Discussion and Analysis\n" + "revenue grew " * 200,
        "Item 8. Financial Statements\n" + "balance " * 50,
    )
    found = sections(filing)
    assert found["1A"].pages == [1] and found["1A"].text.count("risk") == 300
    assert found["7"].pages == [2] and found["7"].title.startswith("Management")
    assert found["8"].pages == [3]


def test_companies_without_item_labels_are_found_by_title() -> None:
    filing = doc(
        "Risk Factors\n" + "risk " * 100, "Management's Discussion and Analysis\n" + "x " * 80
    )
    found = sections(filing)
    assert set(found) == {"1A", "7"} and found["7"].pages == [1]
