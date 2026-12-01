"""Model review of the narrative / unanswerable / false-premise candidates (D-024).

    python -m filing_analyst.evals.review_candidates            # calls the review model
    python -m filing_analyst.evals.review_candidates --offline  # cached reviews only

The reviewer (settings.review_model) is neither the generator nor the judge.
It sees the candidate and the filing text, never the drafting rationale, and
answers fixed yes/no questions:
- narrative / false_premise: is every fact in the answer stated in the text,
  does the answer cover what the question asks, is the question unambiguous?
  It gets the evidence pages.
- unanswerable: does the filing really not answer it, and is the question
  unambiguous? It gets the whole filing, since absence can't be judged from a
  few pages.
A candidate passes only if every question for its kind comes back "yes".
Verdicts go to evals/results/edgar/narrative_review.json. Together with the
mechanical checks in datasets/edgar_narrative.py, they decide what enters the
eval.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from typing import Any

from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.datasets import edgar
from filing_analyst.datasets.edgar_narrative import (
    REVIEW,
    Candidate,
    fingerprint,
    load_candidates,
    quotes,
)
from filing_analyst.llm import LLM

REVIEW_VERSION = "review-v1"
SYSTEM = (
    "You review evaluation questions about a company's SEC filing. Judge only from the "
    "filing text you are given, never from outside knowledge. Be strict: if a fact in the "
    "proposed answer is not stated in the text, it is not supported."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean", "description": "every fact in the answer is in the text"},
        "complete": {"type": "boolean", "description": "the answer covers what the question asks"},
        "unambiguous": {"type": "boolean", "description": "one reasonable reading, one answer"},
        "answer_in_text": {"type": "boolean", "description": "the text answers the question"},
        "issues": {"type": "string"},
    },
    "required": ["supported", "complete", "unambiguous", "answer_in_text", "issues"],
}
# Which answers a candidate needs, by kind, to pass.
PASS_RULES: dict[str, dict[str, bool]] = {
    "narrative": {"supported": True, "complete": True, "unambiguous": True, "answer_in_text": True},
    "false_premise": {"supported": True, "unambiguous": True},
    "unanswerable": {"unambiguous": True, "answer_in_text": False},
}


def context(c: Candidate, pages: list[str]) -> str:
    """The evidence pages, or the whole filing for an unanswerable question."""
    indices = range(len(pages)) if c.kind == "unanswerable" else c.evidence_pages
    return "\n\n".join(f"[{c.doc_name}, page {i}]\n{pages[i]}" for i in indices if i < len(pages))


def build_prompt(c: Candidate, text: str) -> str:
    kind_note = {
        "narrative": "The question should be answerable from the text.",
        "unanswerable": "The question is meant to be unanswerable from this filing; check.",
        "false_premise": "The question rests on a premise the filing contradicts; the answer "
        "should correct it from the text.",
    }[c.kind]
    return (
        f"Filing text:\n{text}\n\n---\n{kind_note}\n\nQuestion: {c.question}\n"
        f"Proposed answer: {c.answer}\n\nReturn the JSON verdict."
    )


def decide(kind: str, verdict: dict[str, Any]) -> str:
    rule = PASS_RULES[kind]
    return "pass" if all(verdict.get(k) is v for k, v in rule.items()) else "fail"


def review(c: Candidate, pages: list[str], llm: LLM, model: str) -> dict[str, Any]:
    completion = llm.generate(
        build_prompt(c, context(c, pages)),
        model=model,
        system=SYSTEM,
        temperature=0.0,
        # Thinking tokens count against this: at 1,024 a review came back empty.
        max_output_tokens=8192,
        json_schema=SCHEMA,
    )
    try:
        verdict = json.loads(completion.text)
        if not all(isinstance(verdict.get(k), bool) for k in PASS_RULES["narrative"]):
            raise ValueError("missing fields")
    except (ValueError, TypeError) as exc:
        raise RuntimeError(
            f"review returned unparseable output: {completion.text[:200]!r}"
        ) from exc
    return {
        "id": c.id,
        "kind": c.kind,
        "fingerprint": fingerprint(c),  # the content this verdict is about
        "verdict": decide(c.kind, verdict),
        **{k: verdict[k] for k in SCHEMA["properties"]},
        "quotes": len(quotes(c)),
        "input_tokens": completion.input_tokens,
        "output_tokens": completion.output_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="cached reviews only")
    args = parser.parse_args()
    s = get_settings()
    llm = LLM(
        cache=ResponseCache(s.cache_path),
        namespace=f"review:{REVIEW_VERSION}:{s.review_model}",
        offline=args.offline,
    )
    filings = {f.doc_name: f for f in edgar.filings()}
    rows = []
    for c in load_candidates():
        pages = [p.text for p in edgar.pages(filings[c.doc_name])]
        rows.append(review(c, pages, llm, s.review_model))
        print(f"{c.id} {c.kind:14} {rows[-1]['verdict']}  {rows[-1]['issues'][:80]}")
    report = {
        "model": s.review_model,
        "version": REVIEW_VERSION,
        "reviewed_on": str(date.today()),
        "summary": {"candidates": len(rows), "pass": sum(r["verdict"] == "pass" for r in rows)},
        "candidates": rows,
    }
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    REVIEW.write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
