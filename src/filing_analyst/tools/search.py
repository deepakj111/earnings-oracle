"""`search_filing`: the passages of one filing that best match a query (D-034).

    search_filing("WMT", 2025, "how does Walmart describe its tariff exposure?")

The first time a filing is searched it is parsed, chunked and embedded, and its index
is saved; after that the search is a matrix product over the saved vectors. The
settings are the final v2 retrieval settings (D-011, D-018): 256-word chunks with a
filing header, dense search over the top 50, then the best chunks up to a word budget.

An index directory is named for everything that decides its contents: the index
settings (embedding model, chunk size, header), the parser and chunker versions, and a
hash of the company name and every page's number and text. A change to any of them
builds a new index instead of reusing a stale one. A directory is written under a
temporary name and renamed, so a crashed or concurrent build never leaves a
half-written index that a later call would load.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.ingest import chunk, html, pdf
from filing_analyst.ingest.pdf import Page
from filing_analyst.llm import LLM
from filing_analyst.pipeline import DEPTH, index_config, within_budget
from filing_analyst.retrieve.expand import expand
from filing_analyst.retrieve.index import DocInfo, Index, IndexConfig
from filing_analyst.retrieve.search import dense_search
from filing_analyst.tools import filings

DEFAULT_K = 8  # passages returned
DEFAULT_MAX_WORDS = 3000
MAX_LOADED = 12  # indexes kept in memory

_loaded: OrderedDict[Path, Index] = OrderedDict()
_lock = threading.Lock()
_build_locks: dict[Path, threading.Lock] = {}


def default_llm() -> LLM:
    """Embeds through the shared response cache, so a chunk is never embedded twice."""
    return LLM(cache=ResponseCache(get_settings().cache_path), namespace="embeddings")


def index_key(config: IndexConfig, company: str, pages: list[Page]) -> str:
    """Everything a chunk's text and citation come from: the settings, the versions, the
    company in each chunk's header, and every page's number and text."""
    versions = f"h{html.PARSER_VERSION}p{pdf.PARSER_VERSION}c{chunk.CHUNKER_VERSION}"
    content = json.dumps([company, [(p.index, p.text) for p in pages]])
    return f"{config.key()}_{versions}_{hashlib.sha256(content.encode()).hexdigest()[:10]}"


def index_path(doc_name: str, config: IndexConfig, company: str, pages: list[Page]) -> Path:
    key = index_key(config, company, pages)
    return get_settings().data_dir / "indexes" / "filings" / f"{doc_name}_{key}"


def filing_index(doc_name: str, company: str, pages: list[Page], llm: LLM) -> Index:
    """The saved index of one filing, built (and embedded) on first use."""
    config = index_config()
    directory = index_path(doc_name, config, company, pages)
    with _lock:
        if directory in _loaded:
            _loaded.move_to_end(directory)
            return _loaded[directory]
        build_lock = _build_locks.setdefault(directory, threading.Lock())
    with build_lock:  # one thread builds a filing; the others wait and then load it
        if not directory.exists():
            index = Index.build(
                config, {doc_name: pages}, {doc_name: DocInfo(doc_name, company)}, llm
            )
            publish(index, directory)
        loaded = Index.load(directory)
    with _lock:
        _loaded[directory] = loaded
        while len(_loaded) > MAX_LOADED:
            _loaded.popitem(last=False)
    return loaded


def publish(index: Index, directory: Path) -> None:
    """Save under a temporary name, then rename. A concurrent build of the same filing
    wins or loses the rename; either way the directory holds one complete index."""
    tmp = directory.with_name(f"{directory.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    index.save(tmp)
    try:
        os.rename(tmp, directory)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        if not directory.exists():
            raise


def rank(index: Index, query_vector: np.ndarray, depth: int = DEPTH) -> list[int]:
    """Chunk positions, best first: the search both the tool and its regression check run."""
    return dense_search(index, query_vector, depth)


def search_document(
    doc_name: str,
    company: str,
    pages: list[Page],
    query: str,
    k: int = DEFAULT_K,
    max_words: int = DEFAULT_MAX_WORDS,
    llm: LLM | None = None,
    expand_abbreviations: bool = True,
) -> dict[str, Any]:
    llm = llm or default_llm()
    s = get_settings()
    index = filing_index(doc_name, company, pages, llm)
    text = expand(query) if expand_abbreviations else query  # D-026
    [vector] = llm.embed(
        [text], model=s.embedding_model, task_type="RETRIEVAL_QUERY", dim=s.embedding_dim
    )
    q = np.asarray(vector, dtype=np.float32)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    hits = rank(index, q)[:k]
    chunks = within_budget([index.chunks[i] for i in hits], max_words)
    scored = {index.chunks[i].chunk_id: float(index.dense[i] @ q) for i in hits}
    return {
        "filing": doc_name,
        "query": query,
        "searched_chunks": len(index.chunks),
        "passages": [
            # Pages are cited 1-based, as everywhere else (retrieve/index.py).
            {"page": c.page + 1, "score": round(scored[c.chunk_id], 4), "text": c.text}
            for c in chunks
        ],
    }


def search_filing(
    ticker: str,
    fiscal_year: int,
    query: str,
    k: int = DEFAULT_K,
    max_words: int = DEFAULT_MAX_WORDS,
    llm: LLM | None = None,
    form: str = "10-K",
) -> dict[str, Any]:
    """Passages of a company's 10-K for a fiscal year that best match `query`. With
    `form="earnings_release"`, the earnings release of the company's latest quarter in the
    analyst set (D-034), named by the fiscal year it falls in."""
    if form == "earnings_release":
        from filing_analyst.datasets import analyst_corpus

        doc = analyst_corpus.release(ticker, fiscal_year)
        result = search_document(doc.doc_name, doc.company, doc.pages(), query, k, max_words, llm)
        return {**result, "accession": doc.accession}
    if form != "10-K":
        raise ValueError(f"form must be '10-K' or 'earnings_release', not {form!r}")
    filing = filings.annual_filing(ticker, fiscal_year)
    result = search_document(
        filing.doc_name, filing.company, filings.pages(filing), query, k, max_words, llm
    )
    return {**result, "accession": filing.accession}
