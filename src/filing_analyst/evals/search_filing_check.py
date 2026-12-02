"""Regression check for `search_filing` against v2's FinanceBench dev retrieval (D-034).

    python -m filing_analyst.evals.search_filing_check

v2 measured retrieval with one index per question set and each question searched
within its own filing (`fb_dev_chunking`, 256-word chunks, dense). `search_filing`
searches one filing's own index instead. Dense scores are per chunk, so the two must
rank the same chunks: every metric has to match the committed v2 summary to the last
reported digit. Embeddings come from the response cache only (`offline`), so the check
costs nothing and fails if a chunk was never embedded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.datasets.financebench import (
    default_dir,
    load_documents,
    load_questions,
    pdf_path,
    split,
)
from filing_analyst.evals.evidence import EvidenceMatcher
from filing_analyst.evals.retrieval import evaluate, git_state, summarize
from filing_analyst.ingest.pdf import load_or_parse
from filing_analyst.llm import LLM
from filing_analyst.tools import search

V2_SUMMARY = Path("evals/results/retrieval/fb_dev_chunking/w256/summary.json")
OUT = Path("evals/results/analyst/search_filing_check.json")
# These describe how much was searched, which differs by design: one filing's index.
NOT_COMPARED = {"filings_searched", "right_filing_searched", "rerank_ms"}


def compare(ours: dict[str, Any], v2: dict[str, Any]) -> list[dict[str, Any]]:
    """Metrics whose mean differs between the two summaries (empty means identical)."""
    return [
        {"metric": m, "search_filing": ours[m]["mean"], "v2": v2[m]["mean"]}
        for m in sorted(v2)
        if m not in NOT_COMPARED and m != "n" and ours[m]["mean"] != v2[m]["mean"]
    ]


def check() -> dict[str, Any]:
    s = get_settings()
    llm = LLM(cache=ResponseCache(s.cache_path), namespace="embeddings", offline=True)
    root = default_dir()
    companies = {d.doc_name: d.company for d in load_documents(root)}
    questions = load_questions()
    assignment = split(questions)
    questions = [q for q in questions if assignment[q.id] == "dev"]
    matcher = EvidenceMatcher(root)
    git = git_state()

    rows: list[dict[str, Any]] = []
    prefix_ok = True
    for q in questions:
        pages = load_or_parse(pdf_path(q.doc_name, root), root / "parsed")
        index = search.filing_index(q.doc_name, companies[q.doc_name], pages, llm)
        [vector] = llm.embed(
            [q.question], model=s.embedding_model, task_type="RETRIEVAL_QUERY", dim=s.embedding_dim
        )
        # The same ranking and metrics code the v2 run used, over this filing's index.
        rows += evaluate(
            index, [q], np.asarray([vector], dtype=np.float32), "dense", False, matcher=matcher
        )
        # And the tool itself returns the top of that ranking, in order.
        out = search.search_document(
            q.doc_name, companies[q.doc_name], pages, q.question, k=5, llm=llm,
            expand_abbreviations=False,
        )  # fmt: skip
        top = [
            c.page + 1
            for c in (
                index.chunks[i]
                for i in search.rank(index, np.asarray(vector, dtype=np.float32))[:5]
            )
        ]
        prefix_ok &= [p["page"] for p in out["passages"]] == top[: len(out["passages"])]

    ours = summarize(rows)
    v2 = json.loads(V2_SUMMARY.read_text())["results"]["dense"]
    differences = compare(ours, v2)
    report = {
        "v2_summary": str(V2_SUMMARY),
        "questions": len(questions),
        "filings": len({q.doc_name for q in questions}),
        "identical_to_v2": not differences and prefix_ok,
        "differences": differences,
        "tool_returns_top_of_ranking": prefix_ok,
        "headline": {
            m: ours[m]["mean"] for m in ("hit@1", "hit@5", "hit@10", "mrr@20", "hit@2000w")
        },
        "git": git,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    report = check()
    print(json.dumps({k: v for k, v in report.items() if k != "git"}, indent=2))
    if not report["identical_to_v2"]:
        raise SystemExit("search_filing does not reproduce v2's retrieval numbers")


if __name__ == "__main__":
    main()
