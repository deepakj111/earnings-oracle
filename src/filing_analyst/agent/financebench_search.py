"""`search_filing` over FinanceBench's own filings, for the regression check (D-035).

FinanceBench's questions are about 10-Ks, 10-Qs, 8-Ks and earnings releases of companies
and years the agent's EDGAR tools don't cover. This gives the tool the same shape over the
benchmark's documents, with the same per-filing indexes and settings, so the check
exercises the agent loop and nothing about retrieval changes.
"""

from __future__ import annotations

from typing import Any

from filing_analyst.datasets.financebench import (
    Document,
    default_dir,
    load_documents,
    pdf_path,
)
from filing_analyst.ingest.pdf import load_or_parse
from filing_analyst.llm import LLM
from filing_analyst.retrieve.route import Router, filing_from_name
from filing_analyst.tools import search

DOC_TYPES = {"10-K": "10k", "10-Q": "10q", "8-K": "8k", "earnings_release": "earnings"}


class FinanceBenchSearch:
    def __init__(self, llm: LLM, documents: list[Document] | None = None) -> None:
        self.llm = llm
        self.documents = documents or load_documents(default_dir())
        self.router = Router(
            [filing_from_name(d.doc_name, d.company, d.period) for d in self.documents]
        )

    def company(self, name: str) -> str:
        """The benchmark's name for a company given by name or ticker."""
        exact = {d.company.lower(): d.company for d in self.documents}
        if name.lower() in exact:
            return exact[name.lower()]
        found = sorted(self.router.companies(name))
        if len(found) != 1:
            raise LookupError(f"no company {name!r} in these filings")
        return found[0]

    def find(self, ticker: str, fiscal_year: int, form: str) -> list[Document]:
        if form not in DOC_TYPES:
            raise ValueError(f"form must be one of {sorted(DOC_TYPES)}, not {form!r}")
        company = self.company(ticker)
        own = [d for d in self.documents if d.company == company]
        found = [
            d for d in own if d.period == fiscal_year and d.doc_type.lower() == DOC_TYPES[form]
        ]
        if not found:
            have = sorted(f"{d.period} {d.doc_type}" for d in own)
            raise LookupError(f"no {form} for {company} {fiscal_year}; available: {have}")
        return sorted(found, key=lambda d: d.doc_name)

    def __call__(
        self, ticker: str, fiscal_year: int, query: str, form: str = "10-K"
    ) -> dict[str, Any]:
        """The best passages of the matching filing. Several filings of one form and year
        (quarterly reports) are each searched, and the best-scoring one is returned with
        the others named, so the agent can narrow the query."""
        root = default_dir()
        results = []
        for d in self.find(ticker, int(fiscal_year), form):
            pages = load_or_parse(pdf_path(d.doc_name, root), root / "parsed")
            results.append(
                search.search_document(d.doc_name, d.company, pages, query, llm=self.llm)
            )
        results.sort(key=lambda r: -max((p["score"] for p in r["passages"]), default=0.0))
        best = results[0]
        others = [r["filing"] for r in results[1:]]
        return {**best, **({"other_filings_of_this_form_and_year": others} if others else {})}
