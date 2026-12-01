"""Flag FinanceBench gold answers that a third model can't reconcile with the filing.

    python -m filing_analyst.evals.gold_check            # calls the review model
    python -m filing_analyst.evals.gold_check --offline  # cached verdicts only

Flags only. No score changes, the gold is never edited, and a dispute still
needs a filing quote in evals/gold_disputes.csv (D-019).

Why: until now gold errors were looked for only among our misses, so adjusted
accuracy could only rise. This check treats every question the same way,
missed or not, so the estimate of benchmark noise isn't shaped by our results.

The reviewer (settings.review_model) is neither the generator nor the judge,
and never sees a system answer. It gets the question, the gold answer and its
justification, the benchmark's evidence excerpts and the full text of each
gold evidence page. It works out its own answer first, then returns one verdict:
- supported: the gold follows from the evidence under the natural reading
- wrong: the evidence gives a materially different answer
- ambiguous: several readings are reasonable (an unstated definition, period
  or unit), and the gold is one of them
- unverifiable: the evidence given isn't enough to check the gold

Writes evals/results/financebench/gold_check.json: every verdict, flag rates by
split and type, whether the known disputes were flagged, and how flags line up
with the dev answers' labels.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.datasets.financebench import (
    Question,
    default_dir,
    load_questions,
    pdf_path,
    split,
)
from filing_analyst.evals.adjusted import load_disputes
from filing_analyst.ingest.pdf import load_or_parse
from filing_analyst.llm import LLM

CHECK_VERSION = "gold-check-v1"
OUT = Path("evals/results/financebench/gold_check.json")
DEV_ANSWERS = Path("evals/results/answers/fb_dev_answers/rag_w4000/answers.jsonl")
VERDICTS = ("supported", "wrong", "ambiguous", "unverifiable")

SYSTEM = (
    "You audit a finance benchmark. Each item has a question about an SEC filing, the "
    "benchmark's gold answer, and the filing evidence. Judge only from the evidence given, "
    "never from outside knowledge. Work out the answer yourself from the evidence before "
    "you look at the gold. Rounding, units and format are not errors: 1.9% and 0.019, or "
    "$1,577 million and 1577.00, are the same answer. Extra commentary in the gold is fine "
    "when its core answer is right."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "own_answer": {"type": "string", "description": "your answer, from the evidence"},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "issue": {"type": "string", "description": "for any verdict but supported: why"},
    },
    "required": ["own_answer", "verdict", "issue"],
}


def evidence_text(q: Question, pages: dict[str, list[str]]) -> str:
    """The benchmark's excerpts, then the full text of each distinct evidence page."""
    excerpts = "\n\n".join(f"- {e.text.strip()}" for e in q.evidence if e.text.strip())
    seen: list[tuple[str, int]] = []
    for e in q.evidence:
        if (e.doc_name, e.page_num) not in seen:
            seen.append((e.doc_name, e.page_num))
    full = "\n\n".join(
        f"[{doc}, page {page}]\n{pages[doc][page]}"
        for doc, page in seen
        if doc in pages and page < len(pages[doc])
    )
    return f"Benchmark evidence excerpts:\n{excerpts}\n\nFull evidence pages:\n{full}"


def build_prompt(q: Question, evidence: str) -> str:
    justification = f"\nGold justification: {q.justification}" if q.justification else ""
    return (
        f"{evidence}\n\n---\nQuestion: {q.question}\n\nGold answer: {q.answer}{justification}"
        "\n\nReturn the JSON verdict."
    )


def parse(text: str) -> dict[str, str]:
    try:
        verdict = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"gold check returned unparseable output: {text[:200]!r}") from exc
    if not isinstance(verdict, dict) or verdict.get("verdict") not in VERDICTS:
        raise RuntimeError(f"gold check returned an unknown verdict: {text[:200]!r}")
    return {k: str(verdict.get(k, "")) for k in SCHEMA["properties"]}


def check(q: Question, pages: dict[str, list[str]], llm: LLM, model: str) -> dict[str, Any]:
    completion = llm.generate(
        build_prompt(q, evidence_text(q, pages)),
        model=model,
        system=SYSTEM,
        temperature=0.0,
        max_output_tokens=8192,  # thinking counts against it (see review_candidates)
        json_schema=SCHEMA,
    )
    return {
        "id": q.id,
        "question_type": q.question_type,
        "gold": q.answer,
        **parse(completion.text),
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
    }


def summarize(
    rows: list[dict[str, Any]],
    assignment: dict[str, str],
    disputes: set[str],
    dev_labels: dict[str, str],
) -> dict[str, Any]:
    def flags(subset: list[dict[str, Any]]) -> dict[str, Any]:
        counts = Counter(r["verdict"] for r in subset)
        flagged = len(subset) - counts["supported"]
        rate = round(flagged / len(subset), 4) if subset else None
        return {"n": len(subset), "flagged": flagged, "rate": rate, **dict(counts)}

    flagged_ids = {r["id"] for r in rows if r["verdict"] != "supported"}
    types = sorted({r["question_type"] for r in rows})
    # Flags against the dev answers' labels: a flag on an answer judged correct is
    # a gold problem the miss-only review could never have found.
    vs_dev = Counter(
        (dev_labels[r["id"]], "flagged" if r["id"] in flagged_ids else "not_flagged")
        for r in rows
        if r["id"] in dev_labels
    )
    return {
        "all": flags(rows),
        "by_split": {
            s: flags([r for r in rows if assignment[r["id"]] == s]) for s in ("dev", "test")
        },
        "by_type": {t: flags([r for r in rows if r["question_type"] == t]) for t in types},
        "known_disputes_flagged": {d: d in flagged_ids for d in sorted(disputes)},
        "dev_label_vs_flag": {f"{label}/{flag}": n for (label, flag), n in sorted(vs_dev.items())},
    }


def load_dev_labels(path: Path = DEV_ANSWERS) -> dict[str, str]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {r["id"]: r["label"] for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="cached verdicts only")
    args = parser.parse_args()
    s = get_settings()
    llm = LLM(
        cache=ResponseCache(s.cache_path),
        namespace=f"gold_check:{CHECK_VERSION}:{s.review_model}",
        offline=args.offline,
    )
    questions = load_questions()
    root = default_dir()
    docs = sorted({e.doc_name for q in questions for e in q.evidence})
    pages = {d: [p.text for p in load_or_parse(pdf_path(d, root), root / "parsed")] for d in docs}

    with ThreadPoolExecutor(max_workers=s.max_concurrency) as pool:
        rows = list(pool.map(lambda q: check(q, pages, llm, s.review_model), questions))
    for r in rows:
        if r["verdict"] != "supported":
            print(f"{r['id'][-5:]} {r['verdict']:12} {r['issue'][:100]}")

    summary = summarize(rows, split(questions), set(load_disputes()), load_dev_labels())
    report = {
        "model": s.review_model,
        "version": CHECK_VERSION,
        "checked_on": str(date.today()),
        "summary": summary,
        "verdicts": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
