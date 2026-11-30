"""Retrieval evaluation on FinanceBench at page level.

    python -m finrag.evals.retrieval evals/configs/<name>.toml

Settings:
- single_doc: the index holds the 84 filings the questions use, and each
  question searches only its own filing (the analyst picked the document).
- shared: the index holds all 358 parseable filings and nothing is filtered.

Each run writes evals/results/retrieval/<config>/<run>/ with the run config,
per-question results and a summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import time
import tomllib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from finrag.cache import ResponseCache
from finrag.config import get_settings
from finrag.datasets.financebench import (
    Question,
    default_dir,
    load_documents,
    load_questions,
    pdf_path,
    split,
)
from finrag.evals.evidence import EvidenceMatcher
from finrag.evals.metrics import (
    doc_hit_at_k,
    hit_at_k,
    hit_within_words,
    reciprocal_rank,
)
from finrag.evals.stats import bootstrap_ci
from finrag.ingest.pdf import Page, load_or_parse
from finrag.llm import LLM
from finrag.retrieve.expand import expand
from finrag.retrieve.index import DocInfo, Index, IndexConfig
from finrag.retrieve.rerank import Reranker, rerank
from finrag.retrieve.route import Level, Router, filing_from_name
from finrag.retrieve.search import Mode, search

DEPTH = 50  # chunks retrieved per question
K_VALUES = (1, 5, 10, 20)
WORD_BUDGETS = (1000, 2000, 4000)
EMBEDDING_PRICE_PER_M_TOKENS = 0.15  # USD, gemini-embedding-001 list price
RESULTS_DIR = Path("evals/results/retrieval")


def git_state() -> dict[str, Any]:
    git = shutil.which("git") or "git"

    def run(*args: str) -> str:
        return subprocess.run(  # noqa: S603 (fixed arguments)
            [git, *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    # Paths with uncommitted changes; the runner's own result files don't count.
    status = run("status", "--porcelain", "--", ".", ":(exclude)evals/results")
    return {"commit": run("rev-parse", "HEAD"), "uncommitted": porcelain_paths(status)}


def porcelain_paths(status: str) -> list[str]:
    """Paths from `git status --porcelain` output ("XY path" per line).

    Split rather than slice: the status column can start with a space that
    surrounding code may already have stripped.
    """
    return sorted(line.split(maxsplit=1)[1] for line in status.splitlines() if line.strip())


def load_corpus(scope: str) -> tuple[dict[str, list[Page]], dict[str, DocInfo], list[str]]:
    root = default_dir()
    documents = {d.doc_name: d for d in load_documents(root)}
    if scope == "question_docs":
        names = sorted({q.doc_name for q in load_questions(root)})
    elif scope == "all_docs":
        names = sorted(documents)
    elif scope == "edgar":
        from finrag.datasets import edgar

        filings = edgar.filings()
        pages = {f.doc_name: edgar.pages(f) for f in filings}
        return pages, {f.doc_name: DocInfo(f.doc_name, f.company) for f in filings}, []
    else:
        raise ValueError(f"unknown corpus scope {scope!r}")
    pages, skipped = {}, []
    for name in names:
        try:
            pages[name] = load_or_parse(pdf_path(name, root), root / "parsed")
        except Exception:  # unreadable PDF; recorded in the summary
            skipped.append(name)
    docs = {n: DocInfo(n, documents[n].company) for n in pages}
    return pages, docs, skipped


def corpus_key(scope: str) -> str:
    """Part of the index directory name that changes whenever the corpus does.

    FinanceBench is pinned to one dataset commit, so its scopes need none. The
    EDGAR corpus grows (a fetched 10-K, later 10-Qs), so its key hashes the
    sorted (document, accession) list: a changed filing set builds a new index
    instead of silently reusing one that lacks the new filings.
    """
    if scope != "edgar":
        return ""
    from finrag.datasets import edgar

    filings = sorted((f.doc_name, f.accession) for f in edgar.filings())
    return "_" + hashlib.sha256(json.dumps(filings).encode()).hexdigest()[:10]


def get_index(config: IndexConfig, scope: str, llm: LLM) -> tuple[Index, list[str]]:
    directory = get_settings().data_dir / "indexes" / f"{scope}{corpus_key(scope)}_{config.key()}"
    if directory.exists():
        skipped = json.loads((directory / "skipped.json").read_text())
        return Index.load(directory), skipped
    pages, docs, skipped = load_corpus(scope)
    index = Index.build(config, pages, docs, llm)
    index.save(directory)
    (directory / "skipped.json").write_text(json.dumps(skipped))
    return index, skipped


_RERANKERS: dict[str, Reranker] = {}


def get_reranker(model: str | None) -> Reranker | None:
    if model is None:
        return None
    if model not in _RERANKERS:
        _RERANKERS[model] = Reranker(model, get_settings().data_dir / "models")
    return _RERANKERS[model]


def make_router(index: Index) -> Router:
    """Router over the filings in this index, using the official metadata
    (FinanceBench's document list, or the EDGAR registry's fiscal years)."""
    in_index = set(index.doc_names)
    periods = {d.doc_name: (d.company, d.period) for d in load_documents()}
    if not in_index <= set(periods):
        from finrag.datasets import edgar

        periods |= {f.doc_name: (f.company, f.fiscal_year) for f in edgar.filings()}
    return Router(
        [filing_from_name(name, *periods[name]) for name in sorted(in_index) if name in periods]
    )


def evaluate(
    index: Index,
    questions: list[Question],
    query_vectors: np.ndarray,
    mode: Mode,
    single_doc: bool,
    bm25_weight: float = 1.0,
    router: Router | None = None,
    level: Level | None = None,
    matcher: EvidenceMatcher | None = None,
    reranker: Reranker | None = None,
    rerank_depth: int = DEPTH,
    queries: list[str] | None = None,
) -> list[dict[str, Any]]:
    """`queries` are the search texts for BM25 (default: the questions); routing and
    reranking always read the question as asked."""
    rows = []
    texts = queries or [q.question for q in questions]
    for q, qv, text in zip(questions, query_vectors, texts, strict=True):
        gold = {(e.doc_name, e.page_num) for e in q.evidence}
        gold_docs = {e.doc_name for e in q.evidence}
        if single_doc:
            docs: set[str] | None = {q.doc_name}
        elif router is not None and level is not None:
            docs = router.route(q.question, level)
        else:
            docs = None
        hits = search(index, text, qv, mode, k=DEPTH, docs=docs, bm25_weight=bm25_weight)
        if not hits:
            raise RuntimeError(f"{mode} returned nothing for {q.id}; refusing to report")
        rerank_ms = 0.0
        if reranker is not None:
            t0 = time.perf_counter()
            hits = rerank(reranker, q.question, hits, index.texts, rerank_depth)
            rerank_ms = (time.perf_counter() - t0) * 1000
        refs = [(index.chunks[i].doc_name, index.chunks[i].page) for i in hits]
        words = [index.chunks[i].n_words for i in hits]
        row: dict[str, Any] = {"id": q.id, "question_type": q.question_type, "mode": mode}
        row.update({f"hit@{k}": hit_at_k(refs, gold, k) for k in K_VALUES})
        row["mrr@20"] = reciprocal_rank(refs, gold, cutoff=20)
        row.update({f"hit@{b}w": hit_within_words(refs, words, gold, b) for b in WORD_BUDGETS})
        row["doc_hit@5"] = doc_hit_at_k([d for d, _ in refs], gold_docs, 5)
        if matcher is not None:
            # Same metrics, counting any retrieved page that contains the evidence text.
            ev_gold = {ref for ref in set(refs) if matcher.relevant(ref, q.evidence)}
            for k in (1, 5, 10):
                row[f"ev_hit@{k}"] = hit_at_k(refs, ev_gold, k)
            row["ev_mrr@20"] = reciprocal_rank(refs, ev_gold, cutoff=20)
            for b in WORD_BUDGETS:
                row[f"ev_hit@{b}w"] = hit_within_words(refs, words, ev_gold, b)
        # How far the search space was narrowed, and whether the right filing survived.
        row["filings_searched"] = len(index.doc_names) if docs is None else len(docs)
        row["right_filing_searched"] = 1.0 if docs is None or gold_docs & docs else 0.0
        row["rerank_ms"] = round(rerank_ms, 1)
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [k for k in rows[0] if k not in ("id", "question_type", "mode")]
    out: dict[str, Any] = {"n": len(rows)}
    for m in metrics:
        values = [r[m] for r in rows]
        lo, hi = bootstrap_ci(values)
        out[m] = {"mean": round(float(np.mean(values)), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="FinanceBench page-level retrieval eval")
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    spec = tomllib.loads(args.config.read_text())

    settings = get_settings()
    cache = ResponseCache(settings.cache_path)
    llm = LLM(cache=cache, namespace="embeddings")  # exact-key; vectors are deterministic
    single_doc = spec["setting"] == "single_doc"
    scope = "question_docs" if single_doc else "all_docs"

    git = git_state()  # captured before any run, so later edits can't change it
    matcher = EvidenceMatcher(default_dir())
    questions = load_questions()
    assignment = split(questions)
    questions = [q for q in questions if assignment[q.id] == spec["split"]]

    for run in spec["run"]:
        started = time.time()
        chars_before = llm.embedded_chars
        chunk_size = None if run["chunk_size"] == "page" else int(run["chunk_size"])
        config = IndexConfig(
            chunk_size=chunk_size,
            overlap=int(run.get("overlap", 0)),
            header=bool(run.get("header", True)),
            embedding_model=settings.embedding_model,
            embedding_dim=settings.embedding_dim,
            bm25_analyzer=run.get("bm25_analyzer", "basic"),
        )
        index, skipped = get_index(config, scope, llm)
        router = make_router(index) if run.get("routing") else None
        missing = {q.doc_name for q in questions} - set(index.doc_names)
        if missing:
            raise RuntimeError(f"index lacks filings that questions need: {sorted(missing)}")
        # The abbreviation arm (D-026) spells out finance abbreviations in the query.
        query_texts = [
            expand(q.question) if run.get("expand_abbreviations") else q.question for q in questions
        ]
        vectors = np.asarray(
            llm.embed(
                query_texts,
                model=config.embedding_model,
                task_type="RETRIEVAL_QUERY",
                dim=config.embedding_dim,
            ),
            dtype=np.float32,
        )
        fresh_chars = llm.embedded_chars - chars_before  # sent to the API, not cached

        out_dir = RESULTS_DIR / args.config.stem / run["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        all_rows, summary_by_mode = [], {}
        for mode in spec["modes"]:
            rows = evaluate(
                index,
                questions,
                vectors,
                mode,
                single_doc,
                float(run.get("bm25_weight", 1.0)),
                router=router,
                level=run.get("routing"),
                matcher=matcher,
                reranker=get_reranker(run.get("reranker")),
                rerank_depth=int(run.get("rerank_depth", DEPTH)),
                queries=query_texts,
            )
            all_rows.extend(rows)
            summary_by_mode[mode] = summarize(rows)

        with (out_dir / "per_question.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(all_rows)
        summary = {
            "config": {**spec, "run": run},
            "index": {**asdict(config), "key": config.key(), "scope": scope},
            "corpus": {
                "filings": len(index.doc_names),
                "chunks": len(index.chunks),
                "median_chunk_words": int(np.median([c.n_words for c in index.chunks])),
                "skipped_unreadable": skipped,
            },
            "questions": len(questions),
            "results": summary_by_mode,
            "embedding": {
                "chars_sent": fresh_chars,
                "estimated_cost_usd": round(
                    fresh_chars / 3 / 1e6 * EMBEDDING_PRICE_PER_M_TOKENS, 2
                ),  # 3 chars/token is a deliberately high token estimate
            },
            "git": git,
            "seconds": round(time.time() - started, 1),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        line = " | ".join(
            f"{m}: hit@5 {s['hit@5']['mean']:.2f} hit@2000w {s['hit@2000w']['mean']:.2f}"
            for m, s in summary_by_mode.items()
        )
        print(f"[{run['name']}] chunks={len(index.chunks)} {line}")


if __name__ == "__main__":
    main()
