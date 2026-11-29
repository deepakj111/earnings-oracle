from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from finrag.ingest.pdf import Page
from finrag.llm import LLM
from finrag.retrieve.index import DocInfo, Index, IndexConfig
from finrag.retrieve.search import rrf, search

DIM = 32


def bag_of_words(text: str) -> list[float]:
    v = [0.0] * DIM
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0  # noqa: S324 (test hash)
    return v


class FakeEmbedModels:
    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=bag_of_words(t)) for t in contents]
        )


@pytest.fixture
def llm() -> LLM:
    return LLM(client=SimpleNamespace(models=FakeEmbedModels()))


@pytest.fixture
def index(llm: LLM) -> Index:
    pages = {
        "ACME_2022_10K": [
            Page(0, "capital expenditures purchases of property plant equipment"),
            Page(1, "risk factors competition supply chain"),
        ],
        "BETA_2022_10K": [
            Page(0, "capital expenditures for beta were large"),
            Page(1, "dividends paid to shareholders"),
        ],
    }
    docs = {
        "ACME_2022_10K": DocInfo("ACME_2022_10K", "Acme"),
        "BETA_2022_10K": DocInfo("BETA_2022_10K", "Beta"),
    }
    config = IndexConfig(
        chunk_size=None, overlap=0, header=False, embedding_model="e", embedding_dim=DIM
    )
    return Index.build(config, pages, docs, llm)


def qvec(text: str) -> np.ndarray:
    return np.asarray(bag_of_words(text), dtype=np.float32)


def test_rrf_scores_by_reciprocal_rank() -> None:
    assert rrf([[1, 2, 3], [3, 1]], k=3) == [1, 3, 2]


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_finds_the_matching_page(index: Index, mode: Any) -> None:
    q = "dividends paid to shareholders"
    [top, *_] = search(index, q, qvec(q), mode, k=2)
    assert (index.chunks[top].doc_name, index.chunks[top].page) == ("BETA_2022_10K", 1)


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_doc_filter_restricts_results(index: Index, mode: Any) -> None:
    q = "capital expenditures"
    hits = search(index, q, qvec(q), mode, k=4, docs={"ACME_2022_10K"})
    assert hits and {index.chunks[i].doc_name for i in hits} == {"ACME_2022_10K"}


def test_save_and_load_give_identical_results(index: Index, tmp_path: Path) -> None:
    index.save(tmp_path / "idx")
    loaded = Index.load(tmp_path / "idx")
    q = "capital expenditures"
    for mode in ("dense", "bm25", "hybrid"):
        assert search(loaded, q, qvec(q), mode, k=4) == search(index, q, qvec(q), mode, k=4)


def test_header_is_prefixed_when_enabled(llm: LLM) -> None:
    config = IndexConfig(
        chunk_size=None, overlap=0, header=True, embedding_model="e", embedding_dim=DIM
    )
    idx = Index.build(
        config,
        {"ACME_2022_10K": [Page(4, "text")]},
        {"ACME_2022_10K": DocInfo("ACME_2022_10K", "Acme")},
        llm,
    )
    assert idx.texts == ["Acme | ACME 2022 10K | page 5\ntext"]


def test_weighted_rrf_can_let_one_ranking_dominate() -> None:
    assert rrf([[1, 2], [2, 1]], k=2) == [1, 2]  # tie broken by id
    assert rrf([[1, 2], [2, 1]], k=2, weights=[1.0, 0.1]) == [1, 2]
    assert rrf([[1, 2], [2, 1]], k=2, weights=[0.1, 1.0]) == [2, 1]


def test_rerank_reorders_only_the_head() -> None:
    from finrag.retrieve.rerank import rerank

    class ReverseRanker:
        def order(self, query: str, texts: list[str]) -> list[int]:
            return list(reversed(range(len(texts))))

    hits = [10, 11, 12, 13]
    texts = {i: f"t{i}" for i in hits}
    out = rerank(ReverseRanker(), "q", hits, [texts.get(i, "") for i in range(14)], depth=3)  # type: ignore[arg-type]
    assert out == [12, 11, 10, 13]
