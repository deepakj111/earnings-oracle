"""The question-answering pipeline as evaluated: route, retrieve, generate.

    question -> route to the filings of the company and fiscal year it names
             -> spell out finance abbreviations in the search query (D-026)
             -> dense search over 256-word chunks, top 50
             -> chunks in rank order up to 4,000 words
             -> answer with numbered excerpts and citations, or decline

The eval runner (evals/answers.py, `context = "retrieval"`) and the API
(api.py) both go through `Retriever`, and both answer with
generate/answer.py, so the service runs the configuration the reported
numbers come from (D-011 to D-018, D-027).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from filing_analyst.config import get_settings
from filing_analyst.generate.answer import Answer, Excerpt, answer_question
from filing_analyst.ingest.chunk import Chunk
from filing_analyst.llm import LLM
from filing_analyst.retrieve.expand import expand
from filing_analyst.retrieve.index import Index, IndexConfig
from filing_analyst.retrieve.route import Level, Router
from filing_analyst.retrieve.search import dense_search
from filing_analyst.retrieve.store import companies, get_index, load_index, make_router

DEPTH = 50  # chunks retrieved before the word budget is applied
WORD_BUDGET = 4000  # D-018: the 2,000-word budget lost answers to missing context (D-025)
ROUTING: Level = "company_year"  # D-013


def index_config() -> IndexConfig:
    """The final index: 256-word chunks with a filing header (D-011), finance BM25 analyzer."""
    s = get_settings()
    return IndexConfig(256, 0, True, s.embedding_model, s.embedding_dim, "finance")


def within_budget(chunks: list[Chunk], word_budget: int) -> list[Chunk]:
    """Chunks in rank order until the next one would exceed the word budget.

    The first chunk is always kept, even if it alone exceeds the budget, so a
    retrieval run never sends an empty context. Stops at the first chunk that
    doesn't fit rather than skipping it, so the context is a rank prefix.
    """
    out: list[Chunk] = []
    used = 0
    for chunk in chunks:
        if out and used + chunk.n_words > word_budget:
            break
        out.append(chunk)
        used += chunk.n_words
    return out


@dataclass
class Retrieval:
    excerpts: list[Excerpt]
    filings: set[str] | None  # what routing allowed; None means every filing


class Retriever:
    """Routed dense retrieval over one corpus scope.

    The index loads on first use, once, even when questions arrive on many
    threads. With `build=False` a missing index is an error instead of a
    full-corpus embedding job; the API runs that way.
    """

    def __init__(self, llm: LLM, scope: str, build: bool = True) -> None:
        self.llm = llm
        self.scope = scope
        self.build = build
        self.companies = companies(scope)
        self._loaded: tuple[Index, Router] | None = None
        self._lock = threading.Lock()

    def load(self) -> tuple[Index, Router]:
        with self._lock:
            if self._loaded is None:
                config = index_config()
                if self.build:
                    index, _ = get_index(config, self.scope, self.llm)
                else:
                    index = load_index(config, self.scope)
                self._loaded = (index, make_router(index))
            return self._loaded

    def excerpt(self, chunk: Chunk) -> Excerpt:
        return Excerpt(
            chunk.doc_name, self.companies.get(chunk.doc_name, ""), chunk.page, chunk.text
        )

    def retrieve(
        self, question: str, word_budget: int = WORD_BUDGET, query: str | None = None
    ) -> Retrieval:
        """Chunks for `query` (default: the question). Routing always reads the question
        as asked, so a query rewrite can't change which filings are searched."""
        s = get_settings()
        index, router = self.load()
        [vector] = self.llm.embed(
            [query or question],
            model=s.embedding_model,
            task_type="RETRIEVAL_QUERY",
            dim=s.embedding_dim,
        )
        docs = router.route(question, ROUTING)
        hits = dense_search(
            index, np.asarray(vector, dtype=np.float32), DEPTH, index.doc_mask(docs)
        )
        chunks = within_budget([index.chunks[i] for i in hits], word_budget)
        return Retrieval([self.excerpt(c) for c in chunks], docs)


@dataclass
class Result:
    answer: Answer
    excerpts: list[Excerpt]
    filings: set[str] | None
    timings_ms: dict[str, float] = field(default_factory=dict)


class Pipeline:
    """Question in, cited answer out. Stateless between questions."""

    def __init__(
        self,
        retriever: Retriever,
        gen_llm: LLM,
        model: str | None = None,
        word_budget: int = WORD_BUDGET,
        expand_abbreviations: bool = True,  # kept by its keep rule (D-026)
        fiscal_year_note: bool = False,
    ) -> None:
        self.retriever = retriever
        self.gen_llm = gen_llm
        self.model = model or get_settings().generation_model
        self.word_budget = word_budget
        self.expand_abbreviations = expand_abbreviations
        self.fiscal_year_note = fiscal_year_note

    def ask(self, question: str) -> Result:
        t0 = time.perf_counter()
        query = expand(question) if self.expand_abbreviations else question
        found = self.retriever.retrieve(question, self.word_budget, query)
        t1 = time.perf_counter()
        answer = answer_question(
            self.gen_llm,
            question,
            found.excerpts,
            model=self.model,
            fiscal_year_note=self.fiscal_year_note,
        )
        t2 = time.perf_counter()
        timings = {"retrieve": round((t1 - t0) * 1000, 1), "generate": round((t2 - t1) * 1000, 1)}
        return Result(answer, found.excerpts, found.filings, timings)
