"""The 4-company EDGAR corpus: NVIDIA, Walmart, Netflix and UnitedHealth 10-Ks.

    python -m filing_analyst.datasets.edgar                  # list and check filings (see below)
    python -m filing_analyst.datasets.edgar fetch UNH 2024   # download one 10-K from SEC
    python -m filing_analyst.datasets.edgar page NVIDIA_2026_10K 10   # print a parsed page

The listing doubles as the corpus check, saved to
evals/results/edgar/corpus_check.json: per filing, the page count, how printed
page numbers line up with page indices, and the pages where that year's
companyfacts revenue appears in the parsed text.

Filings are SEC's primary HTML documents, stored as
data/edgar/filings/<TICKER>_<FORM>_<filing date>_<CIK>.htm. Each one is tied
to its SEC accession number and fiscal year through the companyfacts data
(facts carry the accession, form and filing date of the filing that reported
them), so every answer can cite an exact, checkable filing.

Documents are named like FinanceBench's (NVIDIA_2026_10K), so the router,
chunker, index and page-level metrics work unchanged. Pages come from the
filings' own page breaks (ingest/html.py).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from filing_analyst.config import get_settings
from filing_analyst.facts.companyfacts import COMPANIES, REVENUE, annual_values, load, sec_get
from filing_analyst.ingest.html import load_or_parse_html
from filing_analyst.ingest.pdf import Page

FILE_NAME = re.compile(r"(?P<ticker>[A-Z]+)_(?P<form>10-K)_(?P<filed>\d{4}-\d{2}-\d{2})_\d{10}")
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{document}"
CHECK_OUT = Path("evals/results/edgar/corpus_check.json")
DOC_NAME_COMPANY = {"NVDA": "NVIDIA", "WMT": "WALMART", "NFLX": "NETFLIX", "UNH": "UNITEDHEALTH"}


@dataclass(frozen=True)
class Filing:
    doc_name: str  # e.g. NVIDIA_2026_10K
    ticker: str
    company: str
    form: str
    fiscal_year: int  # calendar year the fiscal year ends in (D-020)
    period_end: date
    filed: date
    accession: str
    path: Path


def default_dir() -> Path:
    return get_settings().data_dir / "edgar"


def identify(path: Path, data: dict) -> Filing:
    """Accession, fiscal year and period end of a local filing, from companyfacts."""
    m = FILE_NAME.fullmatch(path.stem)
    if not m:
        raise ValueError(f"unexpected filing name {path.name}")
    ticker, form, filed = m["ticker"], m["form"], date.fromisoformat(m["filed"])
    # Balance-sheet and income-statement facts first reported in this filing.
    candidates = annual_values(data, "Assets") + annual_values(data, "NetIncomeLoss")
    reported = [f for f in candidates if f.form == form and f.filed == filed]
    accessions = {f.accession for f in reported}
    if len(accessions) != 1:
        raise ValueError(f"{path.name}: expected one {form} filed {filed}, found {accessions}")
    period_end = max(f.end for f in reported)  # the filing's own year; the rest are comparatives
    company = COMPANIES[ticker][0]
    return Filing(
        doc_name=f"{DOC_NAME_COMPANY[ticker]}_{period_end.year}_{form.replace('-', '')}",
        ticker=ticker,
        company=company,
        form=form,
        fiscal_year=period_end.year,
        period_end=period_end,
        filed=filed,
        accession=accessions.pop(),
        path=path,
    )


def filings(root: Path | None = None) -> list[Filing]:
    root = root or default_dir()
    data = {ticker: load(ticker) for ticker in COMPANIES}
    out = []
    for path in sorted((root / "filings").glob("*.htm")):
        m = FILE_NAME.fullmatch(path.stem)
        if m:
            out.append(identify(path, data[m["ticker"]]))
    return out


def pages(filing: Filing, root: Path | None = None) -> list[Page]:
    root = root or default_dir()
    return load_or_parse_html(filing.path, root / "parsed")


def footer_offsets(doc: list[Page]) -> Counter[int]:
    """Printed page number minus page index, over pages whose last line is a number.

    A single offset per filing means the page splits match the printed pages:
    a missed or extra break would shift the offset partway through.
    """
    offsets: Counter[int] = Counter()
    for p in doc:
        lines = p.text.strip().splitlines()
        if lines and lines[-1].isdigit():
            offsets[int(lines[-1]) - p.index] += 1
    return offsets


def revenue_pages(filing: Filing, data: dict, doc: list[Page]) -> tuple[float | None, list[int]]:
    """The filing's own-year revenue as reported in it (companyfacts), and the pages printing it."""
    from filing_analyst.evals.check_companyfacts import (
        printed,  # evals depends on datasets, not back
    )

    for concept in REVENUE:
        for f in annual_values(data, concept):
            if f.accession == filing.accession and f.end == filing.period_end:
                return f.value, [p.index for p in doc if printed(f.value, p.text)]
    return None, []


def annual_report(data: dict[str, Any], fiscal_year: int) -> tuple[str, date]:
    """Accession and filing date of the 10-K for `fiscal_year`, from companyfacts."""
    ends: dict[tuple[str, date], date] = {}
    for f in annual_values(data, "Assets") + annual_values(data, "NetIncomeLoss"):
        if f.form == "10-K":
            key = (f.accession, f.filed)
            ends[key] = max(ends.get(key, f.end), f.end)
    matches = [key for key, end in ends.items() if end.year == fiscal_year]
    if len(matches) != 1:
        raise ValueError(f"expected one 10-K for fiscal year {fiscal_year}, found {matches}")
    return matches[0]


def primary_document(submissions: dict[str, Any], accession: str) -> str:
    """The main document's file name for `accession`, from SEC's submissions index."""
    recent = submissions["filings"]["recent"]
    if accession not in recent["accessionNumber"]:
        raise ValueError(f"{accession} is not among the recent filings in the index")
    i = recent["accessionNumber"].index(accession)
    if recent["form"][i] != "10-K":
        raise ValueError(f"{accession} is a {recent['form'][i]}, not a 10-K")
    document: str = recent["primaryDocument"][i]
    return document


def fetch(ticker: str, fiscal_year: int, root: Path | None = None) -> Filing:
    root = root or default_dir()
    _, cik = COMPANIES[ticker]
    data = load(ticker)
    accession, filed = annual_report(data, fiscal_year)
    submissions = json.loads(sec_get(SUBMISSIONS.format(cik=cik)))
    document = primary_document(submissions, accession)
    time.sleep(0.5)  # well under SEC's 10 requests/second limit
    url = ARCHIVE.format(cik=int(cik), folder=accession.replace("-", ""), document=document)
    html = sec_get(url)
    path = root / "filings" / f"{ticker}_10-K_{filed}_{cik}.htm"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(html)
    return identify(path, data)  # fails if the file isn't the filing companyfacts describes


def check() -> None:
    data = {ticker: load(ticker) for ticker in COMPANIES}
    report: list[dict[str, Any]] = []
    for f in filings():
        doc = pages(f)
        offsets = footer_offsets(doc)
        revenue, found = revenue_pages(f, data[f.ticker], doc)
        report.append({
            "doc_name": f.doc_name, "fiscal_year": f.fiscal_year, "period_end": str(f.period_end),
            "filed": str(f.filed), "accession": f.accession, "pages": len(doc),
            "numbered_pages": sum(offsets.values()), "footer_offsets": dict(offsets),
            "revenue_usd_m": round(revenue / 1e6, 1) if revenue else None, "revenue_pages": found,
        })  # fmt: skip
        print(
            f"{f.doc_name:22} {f.accession}  {len(doc)} pages, {sum(offsets.values())} numbered, "
            f"offsets {dict(offsets)}; revenue on pages {found}"
        )
    summary = {
        "filings": len(report),
        "pages": sum(r["pages"] for r in report),
        "numbered_pages": sum(r["numbered_pages"] for r in report),
        "filings_with_one_footer_offset": sum(len(r["footer_offsets"]) == 1 for r in report),
        "filings_with_revenue_printed": sum(bool(r["revenue_pages"]) for r in report),
    }
    CHECK_OUT.parent.mkdir(parents=True, exist_ok=True)
    CHECK_OUT.write_text(json.dumps({"summary": summary, "filings": report}, indent=2) + "\n")
    print(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="EDGAR 10-K corpus")
    sub = parser.add_subparsers(dest="command")
    f = sub.add_parser("fetch", help="download one 10-K from SEC")
    f.add_argument("ticker", choices=sorted(COMPANIES))
    f.add_argument("fiscal_year", type=int)
    pg = sub.add_parser("page", help="print one parsed page, e.g. to verify a question")
    pg.add_argument("doc_name")
    pg.add_argument("page", type=int, help="0-based page index, as in evidence_pages")
    args = parser.parse_args()
    if args.command == "page":
        filing = {f.doc_name: f for f in filings()}[args.doc_name]
        doc = pages(filing)
        print(f"{filing.doc_name}, page index {args.page} of {len(doc)} ({filing.accession})\n")
        print(doc[args.page].text)
    elif args.command == "fetch":
        filing = fetch(args.ticker, args.fiscal_year)
        print(f"{filing.doc_name}: {filing.accession}, filed {filing.filed} -> {filing.path}")
    else:
        check()


if __name__ == "__main__":
    main()
