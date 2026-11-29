"""Text analyzers for BM25: how text becomes keyword tokens.

- basic:   bm25s defaults (words of 2+ characters, a 33-word English stopword list).
- finance: splits letters from digits ("FY2017" -> "fy", "2017"; "10-K" -> "10", "k"),
           keeps numbers with separators ("1,577" stays one token), stems words
           ("expenditures" -> "expenditur"), and drops a fuller English stopword
           list plus question/instruction words that carry no topic
           ("what", "please", "round", "decimal", ...).

The analyzer is part of the index config because documents and queries must
be tokenized the same way.
"""

from __future__ import annotations

import re
from typing import Literal

import bm25s
import Stemmer

Analyzer = Literal["basic", "finance"]

_FINANCE_TOKEN = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")

# A standard English stopword list, plus words that appear in questions and
# answer-format instructions but say nothing about which page holds the answer.
_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only
    or other our ours ourselves out over own same she should so some such than that the
    their theirs them themselves then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would
    you your yours yourself yourselves
    also based answer answers calculate compute decimal decimals details expressed give
    given kindly mentioned note places please provide question relying respond
    response round rounded shown statement statements tell using
    """.split()  # noqa: SIM905 (a word block is easier to review than 150 literals)
)

_stemmer = Stemmer.Stemmer("english")


def analyze(texts: list[str], analyzer: Analyzer) -> list[list[str]]:
    if analyzer == "basic":
        tokens: list[list[str]] = bm25s.tokenize(
            texts, stopwords="en", return_ids=False, show_progress=False
        )
        return tokens
    out = []
    for text in texts:
        words = [t for t in _FINANCE_TOKEN.findall(text.lower()) if t not in _STOPWORDS]
        out.append(_stemmer.stemWords(words))
    return out
