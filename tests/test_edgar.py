"""EDGAR corpus: tying local filings to SEC accessions, and numeric gold answers."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from filing_analyst.datasets.edgar import Filing, footer_offsets, identify, revenue_pages
from filing_analyst.datasets.edgar_questions import build, margin, pages_with, pct_change, reported
from filing_analyst.ingest.pdf import Page

FY26 = ("2025-01-27", "2026-01-25")
FY25 = ("2024-01-29", "2025-01-26")


def fact(val: float, period: tuple[str | None, str], accn: str, filed: str) -> dict[str, Any]:
    start, end = period
    e = {"val": val, "end": end, "form": "10-K", "filed": filed, "accn": accn, "fy": 2026}
    if start:
        e["start"] = start
    return e


NEW, OLD = ("A-26", "2026-02-25"), ("B-25", "2025-02-26")
DATA = {
    "facts": {
        "us-gaap": {
            "Revenues": {"units": {"USD": [
                fact(215_938e6, FY26, *NEW), fact(130_497e6, FY25, *NEW),
                fact(130_497e6, FY25, *OLD),
            ]}},
            "NetIncomeLoss": {"units": {"USD": [
                fact(120_067e6, FY26, *NEW), fact(72_880e6, FY25, *NEW), fact(72_880e6, FY25, *OLD),
            ]}},
            "Assets": {"units": {"USD": [
                fact(206_803e6, (None, FY26[1]), *NEW), fact(111_601e6, (None, FY25[1]), *OLD),
            ]}},
            # A 10-for-1 split after FY2025: the newer filing restates FY2025 EPS.
            "EarningsPerShareDiluted": {"units": {"USD/shares": [
                fact(4.90, FY26, *NEW), fact(2.94, FY25, *NEW), fact(29.40, FY25, *OLD),
            ]}},
        }
    }
}  # fmt: skip


def filing(accn: str, filed: str, end: str) -> Filing:
    year = int(end[:4])
    return Filing(f"NVIDIA_{year}_10K", "NVDA", "NVIDIA", "10-K", year, date.fromisoformat(end),
                  date.fromisoformat(filed), accn, Path("x.htm"))  # fmt: skip


def test_identify_uses_the_filing_date_and_ignores_comparatives() -> None:
    f = identify(Path("NVDA_10-K_2026-02-25_0001045810.htm"), DATA)
    assert (f.doc_name, f.fiscal_year, f.accession) == ("NVIDIA_2026_10K", 2026, "A-26")
    assert f.period_end == date(2026, 1, 25)


def test_identify_rejects_unknown_filings_and_names() -> None:
    with pytest.raises(ValueError, match="expected one 10-K"):
        identify(Path("NVDA_10-K_2023-02-24_0001045810.htm"), DATA)
    with pytest.raises(ValueError, match="unexpected filing name"):
        identify(Path("nvda-annual-report.htm"), DATA)


def test_gold_comes_from_the_question_s_own_filing_not_a_restatement() -> None:
    old = filing(*OLD, FY25[1])
    eps = reported(DATA, ["EarningsPerShareDiluted"], old, 2025, "USD/shares")
    assert eps is not None and eps.value == 29.40  # the pre-split figure the filing shows
    new = filing(*NEW, FY26[1])
    restated = reported(DATA, ["EarningsPerShareDiluted"], new, 2025, "USD/shares")
    assert restated is not None and restated.value == 2.94


def test_per_share_amounts_match_whole_numbers_only() -> None:
    doc = [Page(0, "Diluted | $4.90 | $2.94"), Page(1, "14.90 and 4.901"), Page(2, "4.9")]
    assert pages_with(4.90, "USD/shares", doc) == [0]


def test_derived_values() -> None:
    assert pct_change(215_938, 130_497) == 65.5
    assert margin(130_387, 215_938) == 60.4


def test_build_records_evidence_pages_and_drops_unprinted_values() -> None:
    new = filing(*NEW, FY26[1])
    doc = [
        Page(0, "Cover"),
        Page(1, "Revenue | $215,938 | $130,497"),
        Page(2, "Net income | 120,067"),
    ]
    q = build("revenue_growth", new, DATA, doc)
    assert q is not None
    assert (q.value, q.answer, q.evidence_pages) == (65.5, "65.5%", [1])
    assert q.tolerance == {"absolute": 0.1}
    lookup = build("net_income", new, DATA, doc)
    assert lookup is not None and (lookup.value, lookup.answer) == (120_067, "$120,067 million")
    assert "year ended January 25, 2026" in lookup.question
    assert build("eps_diluted", new, DATA, doc) is None  # $4.90 is not printed in this text


def test_footer_offsets_reveal_a_missed_page_break() -> None:
    good = [Page(0, "Cover"), Page(1, "Text\n1"), Page(2, "More\n2")]
    assert dict(footer_offsets(good)) == {0: 2}
    merged = [Page(0, "Text\n1"), Page(1, "Two pages run together\n3")]
    assert dict(footer_offsets(merged)) == {1: 1, 2: 1}


def test_revenue_check_uses_the_filing_s_own_year_and_accession() -> None:
    new = filing(*NEW, FY26[1])
    doc = [Page(0, "Revenue | $215,938 | $130,497"), Page(1, "Prior year only: 130,497")]
    assert revenue_pages(new, DATA, doc) == (215_938e6, [0])
    missing = filing("C-27", "2027-02-24", "2027-01-31")
    assert revenue_pages(missing, DATA, doc) == (None, [])


def test_annual_report_finds_the_10k_whose_own_year_matches() -> None:
    from filing_analyst.datasets.edgar import annual_report

    assert annual_report(DATA, 2026) == ("A-26", date(2026, 2, 25))
    assert annual_report(DATA, 2025) == ("B-25", date(2025, 2, 26))  # not A-26's comparative
    with pytest.raises(ValueError, match="expected one 10-K"):
        annual_report(DATA, 2024)


def test_primary_document_checks_the_form() -> None:
    from filing_analyst.datasets.edgar import primary_document

    subs = {"filings": {"recent": {
        "accessionNumber": ["A-26", "Q-26"], "form": ["10-K", "10-Q"],
        "primaryDocument": ["nvda-20260125.htm", "nvda-20260426.htm"],
    }}}  # fmt: skip
    assert primary_document(subs, "A-26") == "nvda-20260125.htm"
    with pytest.raises(ValueError, match="not a 10-K"):
        primary_document(subs, "Q-26")
    with pytest.raises(ValueError, match="not among"):
        primary_document(subs, "Z-99")
