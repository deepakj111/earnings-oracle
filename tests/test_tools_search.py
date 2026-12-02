"""`search_filing`: on-demand per-filing indexes, their cache key and atomic write (D-034).
No network: a fake embedder stands in for the model."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from filing_analyst.ingest import chunk, html
from filing_analyst.ingest.pdf import Page
from filing_analyst.retrieve.index import Index
from filing_analyst.tools import search

DIM = 64
PAGES = [
    Page(0, "Annual report cover page with the registrant name and address."),
    Page(1, "Tariffs raised our cost of goods sold. Import duties on steel and aluminum."),
    Page(2, "Dividends paid to shareholders were two billion dollars this fiscal year."),
]


class FakeLLM:
    """Bag-of-words vectors: texts that share words are close. Counts what it embeds."""

    def __init__(self) -> None:
        self.embedded = 0

    def embed(self, texts: list[str], **_: Any) -> list[list[float]]:
        out = []
        for text in texts:
            v = np.zeros(DIM)
            for word in text.lower().split():
                v[int(hashlib.sha256(word.strip(".,").encode()).hexdigest(), 16) % DIM] += 1.0
            out.append(v.tolist())
        self.embedded += len(texts)
        return out


@pytest.fixture(autouse=True)
def data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(search, "get_settings", lambda: type("S", (), {
        "data_dir": tmp_path, "embedding_model": "m", "embedding_dim": DIM})())  # fmt: skip
    search._loaded.clear()
    return tmp_path


def run(
    pages: list[Page], llm: FakeLLM, query: str = "tariffs and import duties"
) -> dict[str, Any]:
    return search.search_document("ACME_FY2025_10K", "Acme", pages, query, k=2, llm=llm)  # type: ignore[arg-type]


def test_the_best_passage_comes_first_and_its_page_is_one_based() -> None:
    result = run(PAGES, FakeLLM())
    assert result["passages"][0]["page"] == 2  # page index 1
    assert "Tariffs" in result["passages"][0]["text"]
    assert result["searched_chunks"] == 3


def test_a_filing_is_embedded_once_and_then_loaded_from_disk() -> None:
    llm = FakeLLM()
    run(PAGES, llm)
    after_build = llm.embedded
    search._loaded.clear()  # a new process: nothing in memory
    run(PAGES, llm)
    assert llm.embedded == after_build + 1  # only the query


def test_a_parser_version_or_a_page_change_builds_a_new_index(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    llm = FakeLLM()
    run(PAGES, llm)
    built = llm.embedded
    monkeypatch.setattr(html, "PARSER_VERSION", html.PARSER_VERSION + 1)
    run(PAGES, llm)
    assert llm.embedded > built + 1
    monkeypatch.setattr(chunk, "CHUNKER_VERSION", chunk.CHUNKER_VERSION + 1)
    before = llm.embedded
    run(PAGES, llm)
    assert llm.embedded > before + 1
    before = llm.embedded
    run([*PAGES[:2], Page(2, "A different third page about leases.")], llm)
    assert llm.embedded > before + 1
    assert len(list((data_dir / "indexes" / "filings").iterdir())) == 4


def test_a_changed_company_or_page_numbering_builds_a_new_index() -> None:
    llm = FakeLLM()
    run(PAGES, llm)
    built = llm.embedded
    search.search_document("ACME_FY2025_10K", "Acme Corp", PAGES, "tariffs", llm=llm)  # type: ignore[arg-type]
    assert llm.embedded > built + 1  # the header names the company, so the chunks differ
    before = llm.embedded
    shifted = [Page(p.index + 5, p.text) for p in PAGES]  # same text, other page numbers
    result = run(shifted, llm)
    assert llm.embedded > before + 1
    assert result["passages"][0]["page"] == 7  # cited from the new numbering


def test_a_failed_build_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    def broken(self: Index, directory: Path) -> None:
        directory.mkdir(parents=True)
        (directory / "config.json").write_text("{")
        raise OSError("disk full")

    monkeypatch.setattr(Index, "save", broken)
    with pytest.raises(OSError, match="disk full"):
        run(PAGES, FakeLLM())
    # The half-written directory has a temporary name; no index directory exists to load.
    names = [p.name for p in (data_dir / "indexes" / "filings").iterdir()]
    assert all(n.endswith(".tmp") for n in names)
    monkeypatch.undo()
    monkeypatch.setattr(search, "get_settings", lambda: type("S", (), {
        "data_dir": data_dir, "embedding_model": "m", "embedding_dim": DIM})())  # fmt: skip
    assert run(PAGES, FakeLLM())["passages"]  # the next call builds a good one


def test_a_concurrent_build_that_loses_the_rename_keeps_the_winner(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    llm = FakeLLM()
    run(PAGES, llm)
    [existing] = (data_dir / "indexes" / "filings").iterdir()
    index = Index.load(existing)
    search.publish(index, existing)  # the directory is already there: no error, no leftovers
    assert [p.name for p in (data_dir / "indexes" / "filings").iterdir()] == [existing.name]


def test_the_word_budget_cuts_the_passages() -> None:
    result = search.search_document("ACME_FY2025_10K", "Acme", PAGES, "tariffs", k=3,
                                    max_words=12, llm=FakeLLM())  # type: ignore[arg-type]  # fmt: skip
    assert len(result["passages"]) == 1  # the first passage is always kept
