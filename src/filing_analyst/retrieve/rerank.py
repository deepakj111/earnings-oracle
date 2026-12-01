"""Cross-encoder reranking of the top dense results.

A cross-encoder reads the question and a chunk together, so it can judge
relevance more precisely than comparing two separately computed embeddings.
It is too slow to score every chunk, so it reorders only the top `depth`
candidates. Models run locally on CPU through FlashRank (ONNX), so there is
no per-query API cost; the cost is latency, which the evaluation records.
"""

from __future__ import annotations

from pathlib import Path

from flashrank import Ranker, RerankRequest


class Reranker:
    def __init__(self, model: str, cache_dir: Path, max_length: int = 512) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self._ranker = Ranker(model_name=model, cache_dir=str(cache_dir), max_length=max_length)

    def order(self, query: str, texts: list[str]) -> list[int]:
        """Positions of `texts`, most relevant first."""
        if not texts:
            return []
        passages = [{"id": i, "text": t} for i, t in enumerate(texts)]
        results = self._ranker.rerank(RerankRequest(query=query, passages=passages))
        return [int(r["id"]) for r in results]


def rerank(
    reranker: Reranker, query: str, hits: list[int], texts: list[str], depth: int
) -> list[int]:
    """Reorder the first `depth` hits by cross-encoder score; keep the rest in place."""
    head, tail = hits[:depth], hits[depth:]
    order = reranker.order(query, [texts[i] for i in head])
    return [head[j] for j in order] + tail
