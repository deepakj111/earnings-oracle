"""Retrieval metrics at page level.

A retrieved chunk counts as relevant when it lies on a gold evidence page.
Hit@k compares rankings with the same number of chunks. Hit within a word
budget compares chunkings fairly: bigger chunks cover more text per slot, so
at equal k they look better for a reason that doesn't help generation, which
pays for every word in its context window.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

PageRef = tuple[str, int]  # (doc_name, 0-based page)

_TOKEN = re.compile(r"[a-z0-9]+")
EVIDENCE_COVERAGE = 0.8  # share of evidence tokens a page must contain
MIN_EVIDENCE_TOKENS = 15  # shorter snippets could match unrelated pages; use the gold page


def tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def coverage(evidence: set[str], page: set[str]) -> float:
    return len(evidence & page) / len(evidence) if evidence else 0.0


def first_relevant_rank(retrieved: Sequence[PageRef], gold: set[PageRef]) -> int | None:
    for rank, ref in enumerate(retrieved, start=1):
        if ref in gold:
            return rank
    return None


def hit_at_k(retrieved: Sequence[PageRef], gold: set[PageRef], k: int) -> float:
    rank = first_relevant_rank(retrieved, gold)
    return 1.0 if rank is not None and rank <= k else 0.0


def reciprocal_rank(retrieved: Sequence[PageRef], gold: set[PageRef], cutoff: int) -> float:
    rank = first_relevant_rank(retrieved[:cutoff], gold)
    return 0.0 if rank is None else 1.0 / rank


def hit_within_words(
    retrieved: Sequence[PageRef], word_counts: Sequence[int], gold: set[PageRef], budget: int
) -> float:
    """1.0 if a gold page appears before the retrieved chunks exceed `budget` words."""
    used = 0
    for ref, words in zip(retrieved, word_counts, strict=True):
        if used + words > budget and used > 0:
            break
        if ref in gold:
            return 1.0
        used += words
    return 0.0


def doc_hit_at_k(retrieved_docs: Sequence[str], gold_docs: set[str], k: int) -> float:
    return 1.0 if any(d in gold_docs for d in retrieved_docs[:k]) else 0.0
