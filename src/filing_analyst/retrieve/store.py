"""Where indexes live: the corpus behind each scope, and loading or building its index.

Scopes:
- all_docs:      every parseable FinanceBench filing (358)
- question_docs: the 84 filings FinanceBench questions use
- edgar:         the EDGAR 10-Ks in the filing registry (datasets/edgar.py)
- analyst:       the analyst set's 10-Ks and earnings releases (datasets/analyst_corpus.py)

Indexes are saved under <data_dir>/indexes/<scope><corpus key>_<config key>.
`get_index` builds a missing index, which embeds the whole corpus; the API
uses `load_index`, which never does.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from filing_analyst.config import get_settings
from filing_analyst.datasets.financebench import (
    default_dir,
    load_documents,
    load_questions,
    pdf_path,
)
from filing_analyst.ingest.pdf import Page, load_or_parse
from filing_analyst.llm import LLM
from filing_analyst.retrieve.index import DocInfo, Index, IndexConfig
from filing_analyst.retrieve.route import Router, filing_from_name


def load_corpus(scope: str) -> tuple[dict[str, list[Page]], dict[str, DocInfo], list[str]]:
    root = default_dir()
    documents = {d.doc_name: d for d in load_documents(root)}
    if scope == "question_docs":
        names = sorted({q.doc_name for q in load_questions(root)})
    elif scope == "all_docs":
        names = sorted(documents)
    elif scope == "edgar":
        from filing_analyst.datasets import edgar

        filings = edgar.filings()
        pages = {f.doc_name: edgar.pages(f) for f in filings}
        return pages, {f.doc_name: DocInfo(f.doc_name, f.company) for f in filings}, []
    elif scope == "analyst":
        from filing_analyst.datasets import analyst_corpus

        found = analyst_corpus.documents()
        return (
            {d.doc_name: d.pages() for d in found},
            {d.doc_name: DocInfo(d.doc_name, d.company) for d in found},
            [],
        )
    else:
        raise ValueError(f"unknown corpus scope {scope!r}")
    pages, skipped = {}, []
    for name in names:
        try:
            pages[name] = load_or_parse(pdf_path(name, root), root / "parsed")
        except Exception:  # unreadable PDF; recorded in the summary
            skipped.append(name)
    docs = {n: DocInfo(n, documents[n].company) for n in pages}
    return pages, docs, skipped


def corpus_key(scope: str) -> str:
    """Part of the index directory name that changes whenever the corpus does.

    FinanceBench is pinned to one dataset commit, so its scopes need none. The
    EDGAR corpus grows (a fetched 10-K, later 10-Qs), so its key hashes the
    sorted (document, accession) list: a changed filing set builds a new index
    instead of silently reusing one that lacks the new filings.
    """
    if scope == "analyst":
        from filing_analyst.datasets import analyst_corpus

        names = sorted((d.doc_name, d.accession) for d in analyst_corpus.documents())
        return "_" + hashlib.sha256(json.dumps(names).encode()).hexdigest()[:10]
    if scope != "edgar":
        return ""
    from filing_analyst.datasets import edgar

    filings = sorted((f.doc_name, f.accession) for f in edgar.filings())
    return "_" + hashlib.sha256(json.dumps(filings).encode()).hexdigest()[:10]


def get_index(config: IndexConfig, scope: str, llm: LLM) -> tuple[Index, list[str]]:
    directory = index_dir(config, scope)
    if directory.exists():
        skipped = json.loads((directory / "skipped.json").read_text())
        return Index.load(directory), skipped
    pages, docs, skipped = load_corpus(scope)
    index = Index.build(config, pages, docs, llm)
    index.save(directory)
    (directory / "skipped.json").write_text(json.dumps(skipped))
    return index, skipped


def make_router(index: Index) -> Router:
    """Router over the filings in this index, using the official metadata
    (FinanceBench's document list, or the EDGAR registry's fiscal years)."""
    in_index = set(index.doc_names)
    periods = {d.doc_name: (d.company, d.period) for d in load_documents()}
    if not in_index <= set(periods):
        from filing_analyst.datasets import edgar

        periods |= {f.doc_name: (f.company, f.fiscal_year) for f in edgar.filings()}
    if not in_index <= set(periods):
        from filing_analyst.datasets import analyst_corpus

        periods |= {d.doc_name: (d.company, d.year) for d in analyst_corpus.documents()}
    return Router(
        [filing_from_name(name, *periods[name]) for name in sorted(in_index) if name in periods]
    )


def index_dir(config: IndexConfig, scope: str) -> Path:
    return get_settings().data_dir / "indexes" / f"{scope}{corpus_key(scope)}_{config.key()}"


def load_index(config: IndexConfig, scope: str) -> Index:
    """A saved index; never builds one, since building embeds the whole corpus."""
    directory = index_dir(config, scope)
    if not directory.exists():
        raise FileNotFoundError(
            f"no index at {directory}; build it with an eval run first (it embeds the corpus)"
        )
    return Index.load(directory)


def companies(scope: str) -> dict[str, str]:
    """Company name per filing, as excerpt labels show it."""
    if scope == "edgar":
        from filing_analyst.datasets import edgar

        return {f.doc_name: f.company for f in edgar.filings()}
    if scope == "analyst":
        from filing_analyst.datasets import analyst_corpus

        return {d.doc_name: d.company for d in analyst_corpus.documents()}
    return {d.doc_name: d.company for d in load_documents(default_dir())}
