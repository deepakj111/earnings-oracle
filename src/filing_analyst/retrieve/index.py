"""Retrieval index: chunks, dense embeddings and a BM25 keyword index.

Dense search is exact (a matrix product over normalized vectors). For about
10^5 chunks that takes milliseconds on a CPU, so an approximate vector
database would add error and infrastructure without a benefit at this scale.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import bm25s
import numpy as np

from filing_analyst.ingest.chunk import Chunk, chunk_document
from filing_analyst.ingest.pdf import Page
from filing_analyst.llm import LLM
from filing_analyst.retrieve.analyzer import Analyzer, analyze


@dataclass(frozen=True)
class IndexConfig:
    chunk_size: int | None  # words per chunk; None keeps whole pages
    overlap: int
    header: bool  # prefix each chunk with company, filing and page
    embedding_model: str
    embedding_dim: int
    bm25_analyzer: Analyzer = "basic"

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class DocInfo:
    doc_name: str
    company: str


def chunk_header(doc: DocInfo, page: int) -> str:
    return f"{doc.company} | {doc.doc_name.replace('_', ' ')} | page {page + 1}"


class Index:
    def __init__(
        self,
        config: IndexConfig,
        chunks: list[Chunk],
        texts: list[str],
        dense: np.ndarray,
        bm25: bm25s.BM25,
    ) -> None:
        self.config = config
        self.chunks = chunks
        self.texts = texts  # the text actually embedded / keyword-indexed
        self.dense = dense
        self.bm25 = bm25
        self.doc_names = sorted({c.doc_name for c in chunks})
        doc_pos = {d: i for i, d in enumerate(self.doc_names)}
        self.chunk_doc = np.array([doc_pos[c.doc_name] for c in chunks], dtype=np.int32)

    def doc_mask(self, docs: set[str] | None) -> np.ndarray | None:
        if docs is None:
            return None
        allowed = np.array([d in docs for d in self.doc_names])
        return allowed[self.chunk_doc]

    @classmethod
    def build(
        cls,
        config: IndexConfig,
        pages_by_doc: dict[str, list[Page]],
        docs: dict[str, DocInfo],
        llm: LLM,
    ) -> Index:
        chunks = [
            c
            for name in sorted(pages_by_doc)
            for c in chunk_document(name, pages_by_doc[name], config.chunk_size, config.overlap)
        ]
        texts = [
            f"{chunk_header(docs[c.doc_name], c.page)}\n{c.text}" if config.header else c.text
            for c in chunks
        ]
        vectors = llm.embed(
            texts,
            model=config.embedding_model,
            task_type="RETRIEVAL_DOCUMENT",
            dim=config.embedding_dim,
        )
        dense = _normalize(np.asarray(vectors, dtype=np.float32))
        bm25 = bm25s.BM25()
        bm25.index(analyze(texts, config.bm25_analyzer), show_progress=False)
        return cls(config, chunks, texts, dense, bm25)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(asdict(self.config)))
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk, text in zip(self.chunks, self.texts, strict=True):
                f.write(json.dumps({**asdict(chunk), "indexed_text": text}) + "\n")
        np.save(directory / "dense.npy", self.dense)
        self.bm25.save(str(directory / "bm25"))

    @classmethod
    def load(cls, directory: Path) -> Index:
        config = IndexConfig(**json.loads((directory / "config.json").read_text()))
        chunks, texts = [], []
        for line in (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            texts.append(row.pop("indexed_text"))
            chunks.append(Chunk(**row))
        dense = np.load(directory / "dense.npy")
        bm25 = bm25s.BM25.load(str(directory / "bm25"))
        return cls(config, chunks, texts, dense, bm25)


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    normalized: np.ndarray = m / np.maximum(norms, 1e-12)
    return normalized
