"""The FinanceBench form of `search_filing` (D-035's regression check). No network."""

from __future__ import annotations

from typing import Any

import pytest

from filing_analyst.agent import financebench_search as fbs
from filing_analyst.datasets.financebench import Document

DOCS = [
    Document("3M_2022_10K", "3M", "Industrials", "10k", 2022),
    Document("3M_2023Q1_10Q", "3M", "Industrials", "10q", 2023),
    Document("3M_2023Q2_10Q", "3M", "Industrials", "10q", 2023),
    Document("BESTBUY_2023_10K", "Best Buy", "Retail", "10k", 2023),
]


def tool() -> fbs.FinanceBenchSearch:
    return fbs.FinanceBenchSearch(None, DOCS)  # type: ignore[arg-type]


def test_a_company_is_found_by_name_or_ticker() -> None:
    assert tool().company("best buy") == "Best Buy"
    assert tool().company("MMM") == "3M" and tool().company("BBY") == "Best Buy"
    with pytest.raises(LookupError, match="no company"):
        tool().company("Initech")


def test_a_missing_filing_lists_what_exists() -> None:
    assert [d.doc_name for d in tool().find("3M", 2022, "10-K")] == ["3M_2022_10K"]
    with pytest.raises(LookupError, match=r"available: \['2022 10k', '2023 10q', '2023 10q'\]"):
        tool().find("3M", 2018, "10-K")
    with pytest.raises(ValueError, match="form must be"):
        tool().find("3M", 2022, "S-1")


def test_of_several_filings_the_best_scoring_one_is_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores = {"3M_2023Q1_10Q": 0.4, "3M_2023Q2_10Q": 0.9}
    monkeypatch.setattr(fbs, "load_or_parse", lambda *a: [])

    def search_document(doc: str, *a: Any, **k: Any) -> dict[str, Any]:
        return {"filing": doc, "passages": [{"page": 1, "score": scores[doc], "text": "x"}]}

    monkeypatch.setattr(fbs.search, "search_document", search_document)
    out = tool()("3M", 2023, "cash", form="10-Q")
    assert out["filing"] == "3M_2023Q2_10Q"
    assert out["other_filings_of_this_form_and_year"] == ["3M_2023Q1_10Q"]
