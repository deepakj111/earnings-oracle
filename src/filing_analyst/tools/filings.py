"""Find a company's 10-K for a fiscal year and return its parsed pages (D-033).

Fiscal years are the company's own labels, computed from its XBRL facts as in the
analyst set (D-032). A filing in the analyst set is read from the documents saved
for it, so an evaluation sees exactly what its gold was built from. Any other
filing is fetched through the EDGAR client: the primary document, plus the annual
report filed as Exhibit 13 when the 10-K incorporates it by reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

from filing_analyst.config import get_settings
from filing_analyst.ingest.html import load_or_parse_html
from filing_analyst.ingest.pdf import Page
from filing_analyst.tools import edgar, facts


@dataclass(frozen=True)
class AnnualFiling:
    ticker: str
    company: str
    fiscal_year: int
    period_end: date
    accession: str
    paths: tuple[Path, ...]  # the 10-K, then any document holding its statements

    @property
    def doc_name(self) -> str:
        return f"{self.ticker}_FY{self.fiscal_year}_10K"


@lru_cache(maxsize=256)
def fiscal_years(ticker: str) -> tuple[tuple[date, int], ...]:
    ident = edgar.company(ticker)
    rows = facts.rows_for(ident.ticker, ident.name, ident.cik, facts.snapshot(ident.cik))
    return tuple(facts.fiscal_labels(rows))


def from_analyst_set(ticker: str, fiscal_year: int) -> AnnualFiling | None:
    from filing_analyst.datasets import analyst_filings as af

    company = next((c for c in af.companies() if c.ticker == ticker.upper()), None)
    report = af.report_for(company, fiscal_year) if company else None
    if company is None or report is None or not af.path_for(report).exists():
        return None
    paths = [af.path_for(report)]
    if af.exhibit_path(report).exists():
        paths.append(af.exhibit_path(report))
    return AnnualFiling(company.ticker, company.name, fiscal_year, report.period_end,
                       report.accession, tuple(paths))  # fmt: skip


def annual_filing(ticker: str, fiscal_year: int) -> AnnualFiling:
    """The 10-K for a company's fiscal year; raises LookupError if there is none."""
    saved = from_analyst_set(ticker, fiscal_year)
    if saved is not None:
        return saved
    ident = edgar.company(ticker)
    ends = [end for end, label in fiscal_years(ident.ticker) if label == fiscal_year]
    if not ends:
        raise LookupError(f"{ident.ticker} has no fiscal {fiscal_year} in its XBRL data")
    end = ends[-1]
    match = [
        f for f in edgar.filings(ident.cik, {"10-K"})
        if f.report_date and abs((f.report_date - end).days) <= 7
    ]  # fmt: skip
    if not match:
        raise LookupError(f"no 10-K found for {ident.ticker} fiscal {fiscal_year} (ended {end})")
    filing = match[-1]
    folder = get_settings().data_dir / "filings" / ident.ticker
    paths = [save(folder, ident.cik, filing.accession, filing.primary_document)]
    for name, kind in edgar.filing_documents(ident.cik, filing.accession):
        if kind == "EX-13" and name.endswith((".htm", ".html")):
            paths.append(save(folder, ident.cik, filing.accession, name))
    return AnnualFiling(ident.ticker, ident.name, fiscal_year, end, filing.accession, tuple(paths))


def save(folder: Path, cik: str, accession: str, name: str) -> Path:
    path = folder / f"{accession}_{name}"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(edgar.document(cik, accession, name))
    return path


def pages(filing: AnnualFiling) -> list[Page]:
    """Every document's pages, numbered on from one document to the next."""
    out: list[Page] = []
    for path in filing.paths:
        doc = load_or_parse_html(path, path.parent.parent / "parsed")
        out += [Page(len(out) + p.index, p.text) for p in doc]
    return out
