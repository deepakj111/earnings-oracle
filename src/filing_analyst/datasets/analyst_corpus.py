"""The analyst set's documents as one searchable corpus (D-034).

A document is a 10-K for a company's fiscal year (2023 to 2026), or the earnings release
that precedes a company's latest 10-Q. Every question in the set draws on these and on
nothing else. Pages are the ones the gold was built from (`tools.filings.pages`), so a
retrieval run sees what the answers were checked against.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from filing_analyst.config import get_settings
from filing_analyst.datasets import analyst_filings as af
from filing_analyst.ingest.html import load_or_parse_html
from filing_analyst.ingest.pdf import Page
from filing_analyst.tools import filings

RELEASES = Path("evals/datasets/analyst_releases.jsonl")


@dataclass(frozen=True)
class Doc:
    doc_name: str
    company: str
    year: int  # the company's own fiscal-year label, as the router reads a question's year
    accession: str
    kind: str  # "10-K" or "release"
    paths: tuple[Path, ...]

    def pages(self) -> list[Page]:
        out: list[Page] = []
        parsed = get_settings().data_dir / "analyst" / "parsed"
        for path in self.paths:
            out += [Page(len(out) + p.index, p.text) for p in load_or_parse_html(path, parsed)]
        return out


def release_years() -> dict[str, int]:
    """Fiscal year of each earnings release, as its question names it."""
    out: dict[str, int] = {}
    for line in RELEASES.read_text(encoding="utf-8").splitlines():
        for i in json.loads(line)["inputs"]:
            out[i["doc_name"]] = int(i["fiscal_year"])
    return out


@lru_cache(maxsize=1)
def documents() -> tuple[Doc, ...]:
    docs = []
    names = {c.ticker: c.name for c in af.companies()}
    for ticker, name in names.items():
        for label in af.YEARS:
            filing = filings.from_analyst_set(ticker, label)
            if filing is not None:
                docs.append(
                    Doc(filing.doc_name, name, label, filing.accession, "10-K", filing.paths)
                )
    years = release_years()
    for path in sorted(af.filings_dir().glob("*_8K_EX99_*.htm")):
        doc_name, _, accession = path.stem.partition("_8K_EX99_")
        doc_name += "_8K_EX99"
        ticker = doc_name.split("_")[0]
        year = years.get(doc_name, int(doc_name.split("_")[1][:4]))
        docs.append(Doc(doc_name, names[ticker], year, accession, "release", (path,)))
    return tuple(sorted(docs, key=lambda d: d.doc_name))


def release(ticker: str, fiscal_year: int) -> Doc:
    """The earnings release of a company's latest quarter in the set, by its fiscal year."""
    prefix = f"{ticker.upper()}_"
    found = [
        d for d in documents()
        if d.kind == "release" and d.doc_name.startswith(prefix) and d.year == fiscal_year
    ]  # fmt: skip
    if not found:
        raise LookupError(f"no earnings release for {ticker.upper()} fiscal {fiscal_year}")
    return found[-1]
