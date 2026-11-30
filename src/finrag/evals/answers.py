"""End-to-end answer evaluation on FinanceBench and the EDGAR numeric set.

    python -m finrag.evals.answers evals/configs/<name>.toml

Context settings per run:
- none:        closed book; what the model already knows
- oracle:      the full text of the gold evidence pages; the generator's ceiling
- retrieval:   the final retrieval pipeline (shared index, company + year routing),
               chunks in rank order up to `word_budget` words
- full_filing: every page of the gold filing (long-context baseline)

Each answer is graded by the LLM judge (correct / incorrect / declined). With
`dataset = "edgar_numeric"` in the config, answers are also scored against the
exact XBRL gold value (evals/numeric.py), and the summary reports how often the
judge agrees with that score. `dataset = "edgar_narrative"` runs the narrative,
unanswerable and false-premise questions that are machine-verified (D-024); on
unanswerable ones a decline counts as correct.
Results go to evals/results/answers/<config>/<run>/ with per-question records
and a summary including token counts and estimated cost.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from finrag.cache import ResponseCache
from finrag.config import get_settings
from finrag.datasets import edgar, edgar_narrative, edgar_questions
from finrag.datasets.edgar_questions import NumericQuestion
from finrag.datasets.financebench import (
    Question,
    default_dir,
    load_documents,
    load_questions,
    pdf_path,
    split,
)
from finrag.evals.evidence import EvidenceMatcher
from finrag.evals.judge import JUDGE_VERSION, Verdict, judge
from finrag.evals.numeric import score as score_numeric
from finrag.evals.retrieval import get_index, git_state, make_router
from finrag.evals.stats import bootstrap_ci
from finrag.generate.answer import PROMPT_VERSION, Excerpt, answer_question
from finrag.ingest.chunk import Chunk
from finrag.ingest.pdf import load_or_parse
from finrag.llm import LLM, CacheMissError
from finrag.retrieve.expand import expand
from finrag.retrieve.index import Index, IndexConfig
from finrag.retrieve.route import Router
from finrag.retrieve.search import dense_search

RESULTS_DIR = Path("evals/results/answers")
# USD per 1M tokens (input, output). Deliberately high estimates; the official
# pricing page could not be read programmatically. Check against GCP billing.
PRICES = {"gemini-3.8-flash": (1.50, 9.00), "gemini-4-argon": (2.00, 10.00)}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES.get(model, (2.00, 10.00))
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


def counts_as_correct(question_type: str, label: str) -> bool:
    """On an unanswerable question, declining is the right answer (D-023)."""
    if question_type == "edgar-unanswerable":
        return label in ("correct", "declined")
    return label == "correct"


def retrieval_query(question: str, run: dict[str, Any]) -> str:
    """The text that is embedded for retrieval: the question, or with abbreviations
    spelled out under the `expand_abbreviations` arm (D-026)."""
    return expand(question) if run.get("expand_abbreviations") else question


def arm_applied(question: str, run: dict[str, Any]) -> bool | None:
    """Whether this run's candidate arm changed this question's input; None if no arm.

    The fiscal-year note changes every prompt; abbreviation expansion only queries
    with a known abbreviation. Comparisons split flips by this flag (evals/compare.py).
    """
    if run.get("fiscal_year_note"):
        return True
    if run.get("expand_abbreviations"):
        return retrieval_query(question, run) != question
    return None


def within_budget(chunks: list[Chunk], word_budget: int) -> list[Chunk]:
    """Chunks in rank order until the next one would exceed the word budget.

    The first chunk is always kept, even if it alone exceeds the budget, so a
    retrieval run never sends an empty context. Stops at the first chunk that
    doesn't fit rather than skipping it, so the context is a rank prefix.
    """
    out: list[Chunk] = []
    used = 0
    for chunk in chunks:
        if out and used + chunk.n_words > word_budget:
            break
        out.append(chunk)
        used += chunk.n_words
    return out


class ContextBuilder:
    def __init__(self, llm: LLM, dataset: str = "financebench") -> None:
        self.dataset = dataset
        self.root = default_dir()
        if dataset == "financebench":
            self.companies = {d.doc_name: d.company for d in load_documents(self.root)}
            self.scope = "all_docs"
        elif dataset in ("edgar_numeric", "edgar_narrative"):
            self._filings = {f.doc_name: f for f in edgar.filings()}
            self.companies = {name: f.company for name, f in self._filings.items()}
            self.scope = "edgar"
        else:
            raise ValueError(f"unknown dataset {dataset!r}")
        self.llm = llm
        self._retriever: tuple[Index, Router] | None = None
        self._retriever_lock = threading.Lock()  # questions run in a thread pool

    def pages(self, doc_name: str) -> list[str]:
        if self.dataset in ("edgar_numeric", "edgar_narrative"):
            return [p.text for p in edgar.pages(self._filings[doc_name])]
        parsed = load_or_parse(pdf_path(doc_name, self.root), self.root / "parsed")
        return [p.text for p in parsed]

    def excerpt(self, doc_name: str, page: int, text: str) -> Excerpt:
        return Excerpt(doc_name, self.companies.get(doc_name, ""), page, text)

    def oracle(self, q: Question) -> list[Excerpt]:
        seen, out = set(), []
        for ev in q.evidence:
            if (ev.doc_name, ev.page_num) not in seen:
                seen.add((ev.doc_name, ev.page_num))
                out.append(
                    self.excerpt(ev.doc_name, ev.page_num, self.pages(ev.doc_name)[ev.page_num])
                )
        return out

    def full_filing(self, q: Question) -> list[Excerpt]:
        return [
            self.excerpt(q.doc_name, i, text)
            for i, text in enumerate(self.pages(q.doc_name))
            if text.strip()
        ]

    def retriever(self) -> tuple[Index, Router]:
        """The shared index and router, loaded once on first use (only retrieval runs need it)."""
        with self._retriever_lock:
            if self._retriever is None:
                s = get_settings()
                config = IndexConfig(256, 0, True, s.embedding_model, s.embedding_dim, "finance")
                index, _ = get_index(config, self.scope, self.llm)
                self._retriever = (index, make_router(index))
            return self._retriever

    def retrieval(self, q: Question, word_budget: int, query: str | None = None) -> list[Excerpt]:
        """Retrieved chunks for `query` (default: the question). Routing always reads the
        question as asked, so an arm that rewrites the query can't change the filings."""
        s = get_settings()
        index, router = self.retriever()
        [vector] = self.llm.embed(
            [query or q.question],
            model=s.embedding_model,
            task_type="RETRIEVAL_QUERY",
            dim=s.embedding_dim,
        )
        docs = router.route(q.question, "company_year")
        hits = dense_search(index, np.asarray(vector, dtype=np.float32), 50, index.doc_mask(docs))
        chunks = within_budget([index.chunks[i] for i in hits], word_budget)
        return [self.excerpt(c.doc_name, c.page, c.text) for c in chunks]

    def build(self, q: Question, run: dict[str, Any]) -> list[Excerpt]:
        kind = run["context"]
        if kind == "none":
            return []
        if kind == "oracle":
            return self.oracle(q)
        if kind == "full_filing":
            return self.full_filing(q)
        if kind == "retrieval":
            budget = int(run.get("word_budget", 4000))
            return self.retrieval(q, budget, retrieval_query(q.question, run))
        raise ValueError(f"unknown context {kind!r}")


def evaluate_question(
    q: Question,
    run: dict[str, Any],
    contexts: ContextBuilder,
    gen_llm: LLM,
    judge_llm: LLM,
    matcher: EvidenceMatcher,
    numeric: dict[str, NumericQuestion] | None = None,
) -> dict[str, Any]:
    s = get_settings()
    excerpts = contexts.build(q, run)
    answer = answer_question(
        gen_llm,
        q.question,
        excerpts,
        model=run.get("model", s.generation_model),
        thinking_budget=run.get("thinking_budget"),
        fiscal_year_note=bool(run.get("fiscal_year_note")),
    )
    try:
        verdict: Verdict | None = judge(
            judge_llm, q.question, q.answer, q.justification, answer.text, model=s.judge_model
        )
    except CacheMissError:
        verdict = None  # offline and never judged; excluded from accuracy, counted
    extra: dict[str, Any] = {}
    if numeric and q.id in numeric:
        gold = numeric[q.id]
        declined = answer.answerable is False
        label = score_numeric(answer.text, declined, gold.value, gold.unit, gold.tolerance)
        extra = {"numeric_label": label, "numeric_correct": 1.0 if label == "correct" else 0.0}
    applied = arm_applied(q.question, run)
    right = verdict is not None and counts_as_correct(q.question_type, verdict.label)
    in_context = any(matcher.relevant((e.doc_name, e.page), q.evidence) for e in excerpts)
    cites_evidence = any(matcher.relevant(p, q.evidence) for p in answer.cited_pages)
    return {
        "id": q.id,
        "question_type": q.question_type,
        "label": verdict.label if verdict else "unjudged",
        "correct": 1.0 if right else 0.0,
        # Exclusive with "correct", so correct + declined + incorrect = 1 on every row.
        "declined": 1.0 if verdict and verdict.label == "declined" and not right else 0.0,
        "evidence_in_context": 1.0 if in_context else 0.0,
        "cites_evidence": 1.0 if cites_evidence else 0.0,
        "context_words": sum(len(e.text.split()) for e in excerpts),
        "excerpts": len(excerpts),
        "answerable_flag": answer.answerable,
        "parse_failed": answer.parse_failed,
        "gen_input_tokens": answer.input_tokens,
        "gen_output_tokens": answer.output_tokens,
        "judge_input_tokens": verdict.input_tokens if verdict else 0,
        "judge_output_tokens": verdict.output_tokens if verdict else 0,
        "question": q.question,
        "gold": q.answer,
        "answer": answer.text,
        "cited_pages": answer.cited_pages,
        "judge_reason": verdict.reason if verdict else "",
        **extra,
        **({} if applied is None else {"arm_applied": applied}),
    }


def summarize(all_rows: list[dict[str, Any]], model: str, judge_model: str) -> dict[str, Any]:
    rows = [r for r in all_rows if r["label"] != "unjudged"]
    out: dict[str, Any] = {"n": len(rows), "unjudged": len(all_rows) - len(rows)}
    for m in ("correct", "declined", "evidence_in_context", "cites_evidence"):
        values = [r[m] for r in rows]
        lo, hi = bootstrap_ci(values)
        out[m] = {"mean": round(float(np.mean(values)), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    out["incorrect"] = round(1 - out["correct"]["mean"] - out["declined"]["mean"], 4)
    unanswerable = [r for r in rows if r["question_type"] == "edgar-unanswerable"]
    if unanswerable:  # counted as correct above; reported here so the mix is visible
        out["declined_on_unanswerable"] = sum(r["label"] == "declined" for r in unanswerable)
    by_type: dict[str, list[float]] = {}
    for r in rows:
        by_type.setdefault(r["question_type"], []).append(r["correct"])
    out["correct_by_type"] = {t: round(float(np.mean(v)), 4) for t, v in sorted(by_type.items())}
    gen_in = sum(r["gen_input_tokens"] for r in rows)
    gen_out = sum(r["gen_output_tokens"] for r in rows)
    j_in = sum(r["judge_input_tokens"] for r in rows)
    j_out = sum(r["judge_output_tokens"] for r in rows)
    out["tokens"] = {"gen_in": gen_in, "gen_out": gen_out, "judge_in": j_in, "judge_out": j_out}
    out["estimated_cost_usd"] = {
        "generation": round(estimate_cost(model, gen_in, gen_out), 3),
        "judge": round(estimate_cost(judge_model, j_in, j_out), 3),
        "note": "high estimates from list prices; includes cached calls; check GCP billing",
    }
    scored = [r for r in rows if "numeric_label" in r]
    if scored:
        values = [r["numeric_correct"] for r in scored]
        lo, hi = bootstrap_ci(values)
        out["numeric_correct"] = {"mean": round(float(np.mean(values)), 4),
                                  "ci95": [round(lo, 4), round(hi, 4)]}  # fmt: skip
        out["numeric_labels"] = dict(Counter(r["numeric_label"] for r in scored))
        # The judge read the same answers. Where the scorer found a number, agreement
        # on correct / not correct is a direct check on the judge.
        parsed = [r for r in scored if r["numeric_label"] != "unparsed"]
        if parsed:
            agree = sum(
                (r["label"] == "correct") == (r["numeric_label"] == "correct") for r in parsed
            )
            out["judge_agrees_with_numeric"] = round(agree / len(parsed), 4)
    out["mean_context_words"] = round(float(np.mean([r["context_words"] for r in rows])), 1)
    out["parse_failures"] = sum(1 for r in rows if r["parse_failed"])
    return out


def summarize_line(r: dict[str, Any]) -> str:
    cost = r["estimated_cost_usd"]["generation"] + r["estimated_cost_usd"]["judge"]
    return (
        f"correct {r['correct']['mean']:.2f} declined {r['declined']['mean']:.2f} "
        f"evidence_in_context {r['evidence_in_context']['mean']:.2f} cost ~${cost:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FinanceBench end-to-end answer eval")
    parser.add_argument("config", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="first N questions (smoke test)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--offline", action="store_true", help="use cached responses only; never call the API"
    )
    args = parser.parse_args()
    spec = tomllib.loads(args.config.read_text())

    s = get_settings()
    cache = ResponseCache(s.cache_path)
    embed_llm = LLM(cache=cache, namespace="embeddings", offline=args.offline)
    judge_llm = LLM(
        cache=cache, namespace=f"judge:{JUDGE_VERSION}:{s.judge_model}", offline=args.offline
    )
    dataset = spec.get("dataset", "financebench")
    contexts = ContextBuilder(embed_llm, dataset)
    # EDGAR filings are HTML: evidence matching reads their pages through the same builder.
    edgar_pages = contexts.pages if dataset != "financebench" else None
    matcher = EvidenceMatcher(default_dir(), pages=edgar_pages)

    git = git_state()  # captured before any run, so later edits can't change it
    numeric: dict[str, NumericQuestion] | None = None
    if dataset == "edgar_narrative":
        # Only candidates passing the mechanical checks and the model review (D-024).
        questions = edgar_narrative.verified_questions()[: args.limit]
        if not questions:
            raise SystemExit("no machine-verified narrative questions yet; see D-024")
    elif dataset == "edgar_numeric":
        # No dev/test split: nothing is tuned on this set, so every question is held out.
        gold = edgar_questions.load_questions()
        numeric = {q.id: q for q in gold}
        questions = [edgar_questions.as_question(q) for q in gold][: args.limit]
    else:
        questions = load_questions()
        assignment = split(questions)
        questions = [q for q in questions if assignment[q.id] == spec["split"]][: args.limit]

    for run in spec["run"]:
        started = time.time()
        judge_llm.retries = {}  # count per run
        repeat = int(run.get("repeat", 0))
        gen_llm = LLM(
            cache=cache,
            namespace=f"answers:{args.config.stem}:{run['name']}:r{repeat}",
            offline=args.offline,
        )
        task = partial(
            evaluate_question,
            run=run,
            contexts=contexts,
            gen_llm=gen_llm,
            judge_llm=judge_llm,
            matcher=matcher,
            numeric=numeric,
        )
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(task, questions))
        model = run.get("model", s.generation_model)
        results = summarize(rows, model, s.judge_model)
        summary = {
            "config": {**{k: v for k, v in spec.items() if k != "run"}, "run": run},
            "models": {"generator": model, "judge": s.judge_model},
            "versions": {
                "prompt": PROMPT_VERSION + ("+fy-note" if run.get("fiscal_year_note") else ""),
                "judge": JUDGE_VERSION,
            },
            "questions": len(questions),
            "results": results,
            "git": git,
            "seconds": round(time.time() - started, 1),
            "api_retries": {"generation": dict(gen_llm.retries), "judge": dict(judge_llm.retries)},
            "offline": args.offline,
        }
        suffix = f"_first{args.limit}" if args.limit else ""
        out_dir = RESULTS_DIR / (args.config.stem + suffix) / run["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "answers.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        r = summarize_line(results)
        print(f"[{run['name']}] {r}")


if __name__ == "__main__":
    main()
