"""The 4-company EDGAR corpus: NVIDIA, Walmart, Netflix and UnitedHealth 10-Ks.

    python -m finrag.datasets.edgar        # list and check filings; writes the check below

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

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from finrag.config import get_settings
from finrag.facts.companyfacts import COMPANIES, REVENUE, annual_values, load
from finrag.ingest.html import load_or_parse_html
from finrag.ingest.pdf import Page

FILE_NAME = re.compile(r"(?P<ticker>[A-Z]+)_(?P<form>10-K)_(?P<filed>\d{4}-\d{2}-\d{2})_\d{10}")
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
    from finrag.evals.check_companyfacts import printed  # evals depends on datasets, not back

    for concept in REVENUE:
        for f in annual_values(data, concept):
            if f.accession == filing.accession and f.end == filing.period_end:
                return f.value, [p.index for p in doc if printed(f.value, p.text)]
    return None, []


def main() -> None:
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


if __name__ == "__main__":
    main()
