"""Counts behind docs/DATA_AND_EVAL.md: corpora, questions, splits and what entered the eval.

    python -m filing_analyst.evals.corpus_stats

Reads the FinanceBench metadata, the EDGAR registry and question files, the
saved indexes and the committed check results, and writes
evals/results/corpus_stats.json. Needs no API calls. Every count in the data
and evaluation overview comes from this file.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from filing_analyst.datasets import edgar, edgar_narrative, edgar_questions
from filing_analyst.datasets.financebench import (
    default_dir,
    load_documents,
    load_questions,
    pdf_path,
    split,
)
from filing_analyst.ingest.pdf import load_or_parse
from filing_analyst.pipeline import index_config
from filing_analyst.retrieve.expand import expand
from filing_analyst.retrieve.store import index_dir

OUT = Path("evals/results/corpus_stats.json")


def count_chunks(scope: str) -> int | None:
    path = index_dir(index_config(), scope) / "chunks.jsonl"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return sum(1 for _ in f)


def financebench() -> dict[str, Any]:
    questions = load_questions()
    documents = load_documents()
    assignment = split(questions)
    indexed = count_chunks("all_docs")
    index_names: set[str] = set()
    path = index_dir(index_config(), "all_docs") / "chunks.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as f:
            index_names = {json.loads(line)["doc_name"] for line in f}
    return {
        "questions": len(questions),
        "questions_by_type": dict(Counter(q.question_type for q in questions)),
        "split": dict(Counter(assignment.values())),
        "split_by_type": {
            s: dict(Counter(q.question_type for q in questions if assignment[q.id] == s))
            for s in ("dev", "test")
        },
        "question_filings": len({q.doc_name for q in questions}),
        "question_companies": len({q.company for q in questions}),
        "listed_rows": len(documents),
        "listed_filings": len({d.doc_name for d in documents}),  # one row is duplicated
        "listed_companies": len({d.company for d in documents}),
        "listed_by_doc_type": dict(Counter(d.doc_type for d in documents).most_common()),
        "indexed_filings": len(index_names),
        "listed_but_not_indexed": sorted({d.doc_name for d in documents} - index_names),
        "indexed_chunks": indexed,
        **parsed_size(sorted(index_names)),
    }


def parsed_size(doc_names: list[str]) -> dict[str, int]:
    """Pages and words of the indexed filings, from the parsed-PDF cache."""
    root = default_dir()
    pages = words = 0
    for name in doc_names:
        parsed = load_or_parse(pdf_path(name, root), root / "parsed")
        pages += len(parsed)
        words += sum(len(p.text.split()) for p in parsed)
    return {"indexed_pages": pages, "indexed_words": words}


def edgar_set() -> dict[str, Any]:
    filings = edgar.filings()
    numeric = edgar_questions.load_questions()
    candidates = edgar_narrative.load_candidates()
    verified = {q.id for q in edgar_narrative.verified_questions()}
    corpus = json.loads(Path("evals/results/edgar/corpus_check.json").read_text())["summary"]
    return {
        "filings": len(filings),
        "companies": sorted({f.company for f in filings}),
        "pages": corpus["pages"],
        "indexed_chunks": count_chunks("edgar"),
        "numeric_questions": len(numeric),
        "numeric_by_metric": dict(Counter(q.metric for q in numeric)),
        "narrative_candidates": len(candidates),
        "candidates_by_kind": dict(Counter(c.kind for c in candidates)),
        "verified": len(verified),
        "verified_by_kind": dict(Counter(c.kind for c in candidates if c.id in verified)),
        "dropped": sorted(c.id for c in candidates if c.id not in verified),
    }


def abbreviation_touches() -> dict[str, int]:
    """Questions the abbreviation-expansion arm changes, per set (D-026)."""
    fb = load_questions()
    assignment = split(fb)
    sets = {
        "financebench_dev": [q.question for q in fb if assignment[q.id] == "dev"],
        "financebench_test": [q.question for q in fb if assignment[q.id] == "test"],
        "edgar_numeric": [
            edgar_questions.as_question(q).question for q in edgar_questions.load_questions()
        ],
        "edgar_narrative": [q.question for q in edgar_narrative.verified_questions()],
    }
    return {name: sum(expand(q) != q for q in qs) for name, qs in sets.items()}


def main() -> None:
    report = {
        "financebench": financebench(),
        "edgar": edgar_set(),
        "abbreviation_expansion_touches": abbreviation_touches(),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
