"""Which figures an answer states, and what confirms one (D-036). No network."""

from __future__ import annotations

from typing import Any

from filing_analyst.evals import faithfulness as f


def values(text: str) -> list[float]:
    return [x.value for x in f.figures(text)]


def test_money_and_large_counts_are_figures_and_nothing_else_is() -> None:
    text = "In fiscal 2025 (page 48, 8 companies), margin was 12.4% on $1,069 million."
    assert values(text) == [1_069_000_000]
    assert values("Revenue was $2.5 billion; headcount 12,000.") == [2.5e9, 12_000]
    assert values(r"\frac{\$439,538\text{ thousand}}{\$7,361{,}364\text{ thousand}}") == [
        439_538_000,
        7_361_364_000,
    ]
    assert values("$636 million, again $636 million") == [636_000_000]  # counted once


def test_a_figure_is_confirmed_at_the_precision_it_is_written_with() -> None:
    [rounded] = f.figures("$2.5 billion")
    assert f.confirmed(rounded, [], [2_544_000_000])
    assert not f.confirmed(rounded, [], [2_560_000_000])
    [exact] = f.figures("$9,447 million")
    assert f.confirmed(exact, [9447.0], [])  # a page's table, in millions
    assert f.confirmed(exact, [], [-9_447_000_000])  # signs are ignored
    assert not f.confirmed(exact, [9448.0], [9_448_000_000])
    [bare] = f.figures("$9,447")  # under an "in millions" heading
    assert f.confirmed(bare, [], [9_447_000_000])
    assert not f.confirmed(exact, [], [9_447])  # a scale word fixes the unit


def test_only_cited_sources_confirm_and_the_citations_own_numbers_do_not() -> None:
    row: dict[str, Any] = {
        "answer": "Capex was $1,069 million and cash flow $28,090 million; tax $5 million.",
        "cited_pages": [["A_10K", 3]],
        "cited_facts": [["B_10K", "Revenues: 5,000,000"]],
    }
    pages = {("A_10K", 3): "Purchases (1,069)"}
    got = f.score_row(row, lambda d, p: pages[(d, p)], lambda filing, text: [28_090e6])
    assert got == (2, 3)


def test_cut_off_and_failed_answers_are_left_out() -> None:
    rows = [
        {"id": "a", "answer": "none", "cited_pages": []},
        {"id": "b", "answer": "$5 million", "parse_failed": True},
        {"id": "c", "label": "error"},
    ]
    report = f.score_run(rows)
    assert (report["answers"], report["cut_off_left_out"], report["share"]) == (1, 1, None)
