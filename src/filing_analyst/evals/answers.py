"""End-to-end answer evaluation on FinanceBench and the EDGAR numeric set.

    python -m filing_analyst.evals.answers evals/configs/<name>.toml

Context settings per run:
- none:        closed book; what the model already knows
- oracle:      the full text of the gold evidence pages; the generator's ceiling
- retrieval:   the final retrieval pipeline (shared index, company + year routing),
               chunks in rank order up to `word_budget` words
- full_filing: every page of the gold filing (long-context baseline)

Each answer is graded by the LLM judge (correct / incorrect / declined). With
`dataset = "edgar_numeric"` in the config, answers are also scored against the
exact XBRL gold value (evals/numeric.py), and the summary reports how often the
judge agrees with that score. `dataset = "analyst"` runs the analyst set's dev or test
split (`split` in the config; D-034) over its own corpus of 10-Ks and earnings releases,
with every question that has a numeric gold scored the same way. `analyst_stress` is
the harder many-company set (D-036), run over the same corpus.
`dataset = "edgar_narrative"` runs the narrative, unanswerable and false-premise
questions that are machine-verified (D-024); on unanswerable ones a decline counts as
correct.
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
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from filing_analyst.agent.critic import criticise
from filing_analyst.agent.loop import AgentResult, run_agent
from filing_analyst.agent.orchestrator import run_orchestrator
from filing_analyst.agent.toolset import toolset
from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.datasets import (
    analyst_corpus,
    analyst_set,
    analyst_stress,
    edgar,
    edgar_narrative,
    edgar_questions,
)
from filing_analyst.datasets.financebench import (
    Question,
    default_dir,
    load_documents,
    load_questions,
    pdf_path,
    split,
)
from filing_analyst.evals.evidence import EvidenceMatcher
from filing_analyst.evals.faithfulness import check_row, fact_values
from filing_analyst.evals.judge import JUDGE_VERSION, Verdict, judge
from filing_analyst.evals.numeric import score as score_numeric
from filing_analyst.evals.retrieval import git_state
from filing_analyst.evals.stats import bootstrap_ci
from filing_analyst.generate.answer import PROMPT_VERSION, Answer, Excerpt, answer_question
from filing_analyst.ingest.pdf import load_or_parse
from filing_analyst.llm import LLM, CacheMissError
from filing_analyst.pipeline import Retriever
from filing_analyst.retrieve.expand import expand

RESULTS_DIR = Path("evals/results/answers")
# USD per 1M tokens (input, output). Deliberately high estimates; the official
# pricing page could not be read programmatically. Check against GCP billing.
PRICES = {"gemini-3.8-flash": (1.50, 9.00), "gemini-4-argon": (2.00, 10.00)}


class NumericGold(Protocol):
    """What the exact scorer needs of a question's gold: a value, its unit and tolerance."""

    @property
    def value(self) -> float: ...
    @property
    def unit(self) -> str: ...
    @property
    def tolerance(self) -> dict[str, float]: ...


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES.get(model, (2.00, 10.00))
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


def counts_as_correct(question_type: str, label: str) -> bool:
    """On an unanswerable question, declining is the right answer (D-023)."""
    if question_type in ("edgar-unanswerable", "analyst-unanswerable"):
        return label in ("correct", "declined")
    return label == "correct"


def retrieval_query(question: str, run: dict[str, Any]) -> str:
    """The text that is embedded for retrieval: the question, or with abbreviations
    spelled out under the `expand_abbreviations` arm (D-026)."""
    return expand(question) if run.get("expand_abbreviations") else question


def arm_applied(question: str, run: dict[str, Any]) -> bool | None:
    """Whether this run's candidate arm changed this question's input; None if no arm.

    The fiscal-year note and a thinking budget change every question; abbreviation
    expansion only queries with a known abbreviation. Comparisons split flips by this
    flag (evals/compare.py).
    """
    if run.get("fiscal_year_note") or run.get("thinking_budget") is not None:
        return True
    if run.get("expand_abbreviations"):
        return retrieval_query(question, run) != question
    return None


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
        elif dataset in ("analyst", "analyst_stress"):
            self._docs = {d.doc_name: d for d in analyst_corpus.documents()}
            self.companies = {name: d.company for name, d in self._docs.items()}
            self.scope = "analyst"
        else:
            raise ValueError(f"unknown dataset {dataset!r}")
        self.llm = llm
        # Loads the shared index on first use, once across the thread pool.
        self.retriever = Retriever(llm, self.scope)

    def pages(self, doc_name: str) -> list[str]:
        if self.dataset in ("edgar_numeric", "edgar_narrative"):
            return [p.text for p in edgar.pages(self._filings[doc_name])]
        if self.dataset in ("analyst", "analyst_stress"):
            return [p.text for p in self._docs[doc_name].pages()]
        parsed = load_or_parse(pdf_path(doc_name, self.root), self.root / "parsed")
        return [p.text for p in parsed]

    def excerpt(self, doc_name: str, page: int, text: str) -> Excerpt:
        return Excerpt(doc_name, self.companies.get(doc_name, ""), page, text)

    def oracle(self, q: Question) -> list[Excerpt]:
        """The gold evidence pages. Empty for a question with no evidence page (an
        unanswerable EDGAR question), which then runs with the closed-book prompt."""
        seen, out = set(), []
        for ev in q.evidence:
            if (ev.doc_name, ev.page_num) in seen:
                continue
            seen.add((ev.doc_name, ev.page_num))
            pages = self.pages(ev.doc_name)
            if 0 <= ev.page_num < len(pages):  # a gold page past the parsed end is skipped
                out.append(self.excerpt(ev.doc_name, ev.page_num, pages[ev.page_num]))
        return out

    def full_filing(self, q: Question) -> list[Excerpt]:
        return [
            self.excerpt(q.doc_name, i, text)
            for i, text in enumerate(self.pages(q.doc_name))
            if text.strip()
        ]

    def retrieval(self, q: Question, word_budget: int, query: str | None = None) -> list[Excerpt]:
        """The evaluated pipeline's retrieval (pipeline.py), the same code the API runs."""
        return self.retriever.retrieve(q.question, word_budget, query).excerpts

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


def verifier(contexts: ContextBuilder) -> Callable[[Answer], list[str]]:
    """The figures of an answer that nothing it cites confirms, as written (D-036). The
    check is the faithfulness metric's own, over the filings of the run's dataset."""

    def page(doc_name: str, number: int) -> str:
        try:
            pages = contexts.pages(doc_name)
        except (KeyError, FileNotFoundError):  # a cited filing that isn't there
            return ""
        return pages[number] if 0 <= number < len(pages) else ""

    def check(answer: Answer) -> list[str]:
        row = {
            "answer": answer.text,
            "cited_pages": answer.cited_pages,
            "cited_facts": answer.cited_facts,
        }
        _, missing = check_row(row, page, fact_values)
        return [f.text for f in missing]

    return check


def evaluate_question(
    q: Question,
    run: dict[str, Any],
    contexts: ContextBuilder,
    gen_llm: LLM,
    judge_llm: LLM,
    matcher: EvidenceMatcher,
    numeric: Mapping[str, NumericGold] | None = None,
) -> dict[str, Any]:
    s = get_settings()
    agent: AgentResult | None = None
    if run["context"] == "agent":
        loop = run_orchestrator if run.get("orchestrate") else run_agent
        agent = loop(
            gen_llm,
            q.question,
            toolset(
                run["tools"],
                contexts.llm,
                "financebench" if contexts.dataset == "financebench" else "analyst",
            ),
            model=run.get("model", s.generation_model),
            step_limit=int(run.get("step_limit", 12)),
            thinking_budget=run.get("thinking_budget"),
            check=verifier(contexts) if run.get("verify") else None,
        )
        if run.get("critic"):
            agent = criticise(
                gen_llm,
                q.question,
                agent,
                model=run.get("model", s.generation_model),
                thinking_budget=run.get("thinking_budget"),
            )
        excerpts, answer = agent.excerpts, agent.answer
    else:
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
        "finish_reason": answer.finish_reason,
        # Wall time of the generation call when it was made; a cached reply keeps the
        # original call's time, and replies cached before timing was added have None.
        "latency_s": answer.latency_s,
        "gen_input_tokens": answer.input_tokens,
        "gen_output_tokens": answer.output_tokens,
        "judge_input_tokens": verdict.input_tokens if verdict else 0,
        "judge_output_tokens": verdict.output_tokens if verdict else 0,
        "question": q.question,
        "gold": q.answer,
        "answer": answer.text,
        "cited_pages": answer.cited_pages,
        **({"cited_facts": answer.cited_facts} if answer.cited_facts else {}),
        "judge_reason": verdict.reason if verdict else "",
        **extra,
        **(
            {}
            if agent is None
            else {
                "steps": agent.steps,
                "tool_calls": agent.tool_calls,
                "stopped": agent.stopped,
                **({} if agent.flagged is None else {"flagged": agent.flagged}),
                "trace": agent.trace,
            }
        ),
        **({} if applied is None else {"arm_applied": applied}),
    }


def error_row(q: Question, exc: BaseException) -> dict[str, Any]:
    """A question that failed (an API error, an offline cache miss). It is written with
    the others and counted, so one failure doesn't discard a whole paid run."""
    return {
        "id": q.id,
        "question_type": q.question_type,
        "label": "error",
        "error": f"{type(exc).__name__}: {exc}"[:500],
        "question": q.question,
        "gold": q.answer,
    }


def evaluate_safely(q: Question, **kwargs: Any) -> dict[str, Any]:
    try:
        return evaluate_question(q, **kwargs)
    except Exception as exc:
        return error_row(q, exc)


class StartGate:
    """Lets questions start at least `seconds` apart, so ten workers don't open ten
    connections in the same instant."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if self.seconds <= 0:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.seconds
        time.sleep(max(0.0, start - now))


def evaluate_gated(q: Question, gate: StartGate, **kwargs: Any) -> dict[str, Any]:
    gate.wait()
    return evaluate_safely(q, **kwargs)


def _percentile(values: list[float], q: float) -> float:
    return round(float(np.percentile(values, q)), 2)


def summarize(all_rows: list[dict[str, Any]], model: str, judge_model: str) -> dict[str, Any]:
    answered = [r for r in all_rows if r["label"] != "error"]
    rows = [r for r in answered if r["label"] != "unjudged"]
    out: dict[str, Any] = {"n": len(rows), "unjudged": len(answered) - len(rows)}
    if len(answered) < len(all_rows):
        out["errors"] = len(all_rows) - len(answered)
    if not rows:
        return out  # nothing judged: no rates to report (and no NaN in the JSON)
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
    # Generation was paid for on unjudged rows too, so they count toward cost.
    gen_in = sum(r["gen_input_tokens"] for r in answered)
    gen_out = sum(r["gen_output_tokens"] for r in answered)
    j_in = sum(r["judge_input_tokens"] for r in answered)
    j_out = sum(r["judge_output_tokens"] for r in answered)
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
    # Rows given no excerpts at all; outside closed-book, these ran with the closed-book
    # prompt (an oracle question with no evidence page, or retrieval finding nothing).
    out["no_context"] = sum(1 for r in rows if r["excerpts"] == 0)
    out["parse_failures"] = sum(1 for r in rows if r["parse_failed"])
    # Replies stopped at the output-token limit. They are judged as returned (a user
    # would see the same cut-off text) and never cached, so they can't be replayed
    # offline. Counting the ones judged correct gives the strict reading, where a
    # cut-off reply counts as wrong.
    cut = [r for r in rows if r.get("finish_reason") == "MAX_TOKENS"]
    if cut:
        out["cut_off"] = {
            "n": len(cut),
            "judged_correct": sum(r["label"] == "correct" for r in cut),
        }
    agentic = [r for r in rows if "steps" in r]
    if agentic:
        out["agent"] = {
            "mean_steps": round(float(np.mean([r["steps"] for r in agentic])), 2),
            "mean_tool_calls": round(float(np.mean([r["tool_calls"] for r in agentic])), 2),
            "stopped": dict(Counter(r["stopped"] for r in agentic)),
        }
    timed = [r["latency_s"] for r in answered if r.get("latency_s") is not None]
    if timed:
        out["generation_latency_s"] = {
            "n": len(timed), "p50": _percentile(timed, 50), "p95": _percentile(timed, 95)
        }  # fmt: skip
    return out


def summarize_line(r: dict[str, Any]) -> str:
    if "correct" not in r:  # every question failed or went unjudged
        return f"no judged answers (errors {r.get('errors', 0)}, unjudged {r['unjudged']})"
    cost = r["estimated_cost_usd"]["generation"] + r["estimated_cost_usd"]["judge"]
    return (
        f"correct {r['correct']['mean']:.2f} declined {r['declined']['mean']:.2f} "
        f"evidence_in_context {r['evidence_in_context']['mean']:.2f} cost ~${cost:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FinanceBench end-to-end answer eval")
    parser.add_argument("config", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="first N questions (smoke test)")
    parser.add_argument(
        "--workers", type=int, default=None, help="questions at once (default: max_concurrency)"
    )
    parser.add_argument(
        "--offline", action="store_true", help="use cached responses only; never call the API"
    )
    parser.add_argument(
        "--stagger",
        type=float,
        default=0.0,
        help="seconds between the starts of consecutive questions, to spread a burst of calls",
    )
    parser.add_argument("--only", default=None, help="run only the run with this name")
    args = parser.parse_args()
    spec = tomllib.loads(args.config.read_text())
    if args.only:
        spec["run"] = [r for r in spec["run"] if r["name"] == args.only]
        if not spec["run"]:
            raise SystemExit(f"no run named {args.only!r} in {args.config}")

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
    numeric: Mapping[str, NumericGold] | None = None
    if dataset == "edgar_narrative":
        # Only candidates passing the mechanical checks and the model review (D-024).
        questions = edgar_narrative.verified_questions()[: args.limit]
        if not questions:
            raise SystemExit("no machine-verified narrative questions yet; see D-024")
    elif dataset == "analyst":
        items = analyst_set.for_split(spec["split"])[: args.limit]
        questions = [analyst_set.as_question(q) for q in items]
        numeric = {q["id"]: g for q in items if (g := analyst_set.numeric_gold(q)) is not None}
    elif dataset == "analyst_stress":
        if problems := analyst_stress.check():
            raise SystemExit("the stress set differs from its frozen form: " + problems[0])
        items = analyst_stress.load()[: args.limit]
        questions = [analyst_set.as_question(q) for q in items]
        numeric = {q["id"]: g for q in items if (g := analyst_set.numeric_gold(q)) is not None}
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
            # `replay_of` shares another run's cache, so the two differ only in what
            # this run adds (the verifier's extra turn).
            namespace=f"answers:{args.config.stem}:{run.get('replay_of', run['name'])}:r{repeat}",
            offline=args.offline,
        )
        gate = StartGate(args.stagger)
        task = partial(
            evaluate_gated,
            gate=gate,
            run=run,
            contexts=contexts,
            gen_llm=gen_llm,
            judge_llm=judge_llm,
            matcher=matcher,
            numeric=numeric,
        )
        with ThreadPoolExecutor(max_workers=args.workers or s.max_concurrency) as pool:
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
        out_dir = output_dir(args.config.stem, run, args.limit)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "answers.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        r = summarize_line(results)
        print(f"[{run['name']}] {r}")
        if results.get("errors"):
            print(f"[{run['name']}] {results['errors']} questions failed; see 'error' in "
                  f"{out_dir / 'answers.jsonl'}. A re-run reuses every cached reply.")  # fmt: skip


def output_dir(config_stem: str, run: dict[str, Any], limit: int | None = None) -> Path:
    """Repeats of one run get their own directory, as they get their own cache namespace."""
    suffix = f"_first{limit}" if limit else ""
    repeat = int(run.get("repeat", 0))
    name = str(run["name"]) + (f"_r{repeat}" if repeat else "")
    return RESULTS_DIR / (config_stem + suffix) / name


if __name__ == "__main__":
    main()
