"""Dense, BM25 and hybrid search over an Index."""

from __future__ import annotations

from typing import Literal

import numpy as np

from filing_analyst.retrieve.analyzer import analyze
from filing_analyst.retrieve.index import Index

Mode = Literal["dense", "bm25", "hybrid"]
RRF_K = 60  # standard constant from Cormack et al. (2009)


def dense_search(
    index: Index, query_vector: np.ndarray, k: int, mask: np.ndarray | None = None
) -> list[int]:
    q = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
    scores = index.dense @ q
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    k = min(k, int(np.isfinite(scores).sum()))
    if k <= 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in top[np.argsort(-scores[top])]]


def bm25_search(index: Index, query: str, k: int, mask: np.ndarray | None = None) -> list[int]:
    tokens = analyze([query], index.config.bm25_analyzer)
    n_allowed = len(index.chunks) if mask is None else int(mask.sum())
    k = min(k, n_allowed)
    if k <= 0 or not tokens[0]:
        return []
    ids, scores = index.bm25.retrieve(
        tokens,
        k=k,
        weight_mask=None if mask is None else mask.astype(np.float32),
        show_progress=False,
    )
    return [int(i) for i, s in zip(ids[0], scores[0], strict=True) if s > 0]


def rrf(
    rankings: list[list[int]],
    k: int,
    weights: list[float] | None = None,
    rrf_k: int = RRF_K,
) -> list[int]:
    """Reciprocal rank fusion: score = sum over rankings of weight / (rrf_k + rank)."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (rrf_k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def search(
    index: Index,
    query: str,
    query_vector: np.ndarray | None,
    mode: Mode,
    k: int,
    docs: set[str] | None = None,
    candidates: int = 100,
    bm25_weight: float = 1.0,
) -> list[int]:
    """Return chunk positions, best first. `docs` restricts results to those filings."""
    mask = index.doc_mask(docs)
    if mode == "bm25":
        return bm25_search(index, query, k, mask)
    if query_vector is None:
        raise ValueError(f"mode {mode!r} needs a query embedding")
    if mode == "dense":
        return dense_search(index, query_vector, k, mask)
    pool = max(k, candidates)
    return rrf(
        [dense_search(index, query_vector, pool, mask), bm25_search(index, query, pool, mask)],
        k,
        weights=[1.0, bm25_weight],
    )
