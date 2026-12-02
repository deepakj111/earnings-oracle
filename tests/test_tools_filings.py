"""The filing resolver and read_section's citations (D-033). No network."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from filing_analyst.ingest.pdf import Page
from filing_analyst.tools import edgar, filings, sections

CIK = "0000354950"


@pytest.fixture
def sec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, object]:
    """A company outside the analyst set, with two 10-Ks and an Exhibit 13 in one of them."""
    saved: dict[str, object] = {"downloads": []}
    monkeypatch.setattr(filings, "from_analyst_set", lambda t, y: None)
    monkeypatch.setattr(edgar, "company", lambda t: edgar.CompanyId("HD", CIK, "Home Depot"))
    monkeypatch.setattr(filings, "fiscal_years",
                        lambda t: ((date(2025, 2, 2), 2024), (date(2026, 2, 1), 2025)))  # fmt: skip

    def tenk(acc: str, filed: str, report: str) -> edgar.Filing:
        return edgar.Filing(CIK, "10-K", date.fromisoformat(filed), date.fromisoformat(report),
                            acc, f"{acc}.htm", ())  # fmt: skip

    monkeypatch.setattr(edgar, "filings", lambda cik, forms=None: [
        tenk("a-2024", "2025-03-20", "2025-02-02"),
        tenk("a-2025", "2026-03-19", "2026-02-01"),
        tenk("a-2025-amended", "2026-04-02", "2026-01-30"),  # within a week: the later one wins
    ])  # fmt: skip
    monkeypatch.setattr(edgar, "filing_documents", lambda cik, acc: [
        (f"{acc}.htm", "10-K"), ("annual-report.htm", "EX-13"), ("ex21.htm", "EX-21"),
    ])  # fmt: skip

    def document(cik: str, acc: str, name: str) -> bytes:
        saved["downloads"].append(name)  # type: ignore[attr-defined]
        return b"<html></html>"

    monkeypatch.setattr(edgar, "document", document)
    monkeypatch.setattr(filings, "get_settings", lambda: type("S", (), {"data_dir": tmp_path})())
    return saved


def test_the_10k_is_the_one_ending_within_a_week_of_the_fiscal_year(sec: dict[str, object]) -> None:
    f = filings.annual_filing("HD", 2025)
    assert f.accession == "a-2025-amended" and f.period_end == date(2026, 2, 1)
    assert [p.name.split("_", 1)[1] for p in f.paths] == ["a-2025-amended.htm", "annual-report.htm"]
    assert sec["downloads"] == ["a-2025-amended.htm", "annual-report.htm"]  # not Exhibit 21


def test_a_year_without_xbrl_or_without_a_10k_is_an_error(
    sec: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(LookupError, match="no fiscal 2019"):
        filings.annual_filing("HD", 2019)
    monkeypatch.setattr(edgar, "filings", lambda cik, forms=None: [])
    with pytest.raises(LookupError, match="no 10-K found"):
        filings.annual_filing("HD", 2025)


def test_pages_run_on_from_the_10k_into_its_exhibit(monkeypatch: pytest.MonkeyPatch) -> None:
    parsed = {"main.htm": [Page(0, "cover"), Page(1, "item 1")],
              "ex13.htm": [Page(0, "statements"), Page(1, "notes")]}  # fmt: skip
    monkeypatch.setattr(filings, "load_or_parse_html", lambda path, cache: parsed[path.name])
    f = filings.AnnualFiling("X", "X", 2025, date(2025, 12, 31), "a",
                             (Path("d/f/main.htm"), Path("d/f/ex13.htm")))  # fmt: skip
    assert [(p.index, p.text) for p in filings.pages(f)] == [
        (0, "cover"), (1, "item 1"), (2, "statements"), (3, "notes")]  # fmt: skip


def test_read_section_cites_pages_one_based_and_pages_through_long_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f = filings.AnnualFiling("X", "X", 2025, date(2025, 12, 31), "acc", (Path("x"),))
    monkeypatch.setattr(filings, "annual_filing", lambda t, y: f)
    monkeypatch.setattr(filings, "pages", lambda filing: [
        Page(0, "Contents"), Page(1, "Item 1A. Risk Factors\n" + "risk " * 30),
        Page(2, "more " * 30), Page(3, "Item 7. MD&A\n" + "x " * 10)])  # fmt: skip
    out = sections.read_section("X", 2025, "item 1a.", max_words=40)
    assert out["found"] and out["pages"] == [2, 3]  # PDF-style page numbers, from 1
    assert out["words"] == 64 and out["next_offset"] == 40
    rest = sections.read_section("X", 2025, "1A", offset=40, max_words=40)
    assert rest["next_offset"] is None and rest["text"].endswith("more")
    missing = sections.read_section("X", 2025, "8")
    assert not missing["found"] and missing["items_found"] == ["1A", "7"]
