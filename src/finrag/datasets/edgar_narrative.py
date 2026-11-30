"""Narrative, unanswerable and false-premise questions over the EDGAR corpus.

    python -m finrag.datasets.edgar_narrative        # re-check every candidate

Candidates live in evals/datasets/edgar_narrative_candidates.csv. They are
model-drafted from the filings' text and enter the eval set only after the
author checks each against the filing and fills in `verified` (yes / no /
edited), `verified_by` and `verified_on` (D-006, D-023).

Kinds:
- narrative: answered by passages. `quote` holds one or more quotes, one per
  line, each copied verbatim from an evidence page and together covering every
  fact in the answer; the check fails if any quote isn't on those pages.
- unanswerable: the filing doesn't contain the answer. `absent` is a regex
  that must match nowhere in the filing; the right behaviour is to say so.
- false_premise: the question assumes something the filing contradicts or
  never states; `quote`, when given, shows what the filing says instead.

The check writes evals/results/edgar/narrative_check.json.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from finrag.datasets import edgar
from finrag.datasets.financebench import Evidence, Question

CANDIDATES = Path("evals/datasets/edgar_narrative_candidates.csv")
OUT = Path("evals/results/edgar/narrative_check.json")
KINDS = ("narrative", "unanswerable", "false_premise")
FIELDS = ["id", "doc_name", "kind", "question", "answer", "evidence_pages", "quote", "absent",
          "verified", "verified_by", "verified_on", "note"]  # fmt: skip


@dataclass(frozen=True)
class Candidate:
    id: str
    doc_name: str
    kind: str
    question: str
    answer: str
    evidence_pages: tuple[int, ...]
    quote: str
    absent: str
    verified: str
    verified_by: str
    verified_on: str
    note: str


def load_candidates(path: Path = CANDIDATES) -> list[Candidate]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        fields: dict[str, Any] = dict(r)
        pages = r["evidence_pages"].split(";")
        fields["evidence_pages"] = tuple(int(p) for p in pages if p.strip())
        out.append(Candidate(**fields))
    return out


def quotes(c: Candidate) -> list[str]:
    """A candidate's supporting quotes, one per line; together they cover the answer."""
    return [q.strip() for q in c.quote.splitlines() if q.strip()]


def _flat(text: str) -> str:
    return " ".join(text.split())


def check_candidate(c: Candidate, pages: list[str]) -> list[str]:
    """Problems with one candidate; empty if its quote and absence claims hold."""
    problems = []
    if c.kind not in KINDS:
        problems.append(f"unknown kind {c.kind!r}")
    if c.kind == "narrative" and not (c.quote and c.evidence_pages):
        problems.append("a narrative question needs a quote and its page")
    if c.kind == "unanswerable" and not c.absent:
        problems.append("an unanswerable question needs an `absent` pattern")
    for part in quotes(c):
        text = _flat(part)
        if not any(p < len(pages) and text in _flat(pages[p]) for p in c.evidence_pages):
            problems.append(f"quote not found on pages {list(c.evidence_pages)}: {part[:60]!r}")
    if c.absent:
        pattern = re.compile(c.absent, re.I)
        hits = [i for i, text in enumerate(pages) if pattern.search(_flat(text))]
        if hits:
            problems.append(f"`absent` pattern matches pages {hits}")
    return problems


def check(candidates: list[Candidate]) -> dict[str, Any]:
    filings = {f.doc_name: f for f in edgar.filings()}
    rows = []
    for c in candidates:
        if c.doc_name not in filings:
            rows.append({"id": c.id, "problems": [f"unknown filing {c.doc_name}"]})
            continue
        pages = [p.text for p in edgar.pages(filings[c.doc_name])]
        rows.append({"id": c.id, "kind": c.kind, "problems": check_candidate(c, pages)})
    return {
        "summary": {
            "candidates": len(rows),
            "by_kind": {k: sum(1 for c in candidates if c.kind == k) for k in KINDS},
            "passing_check": sum(not r["problems"] for r in rows),
            # The runner uses both: "edited" means fixed by the author, then verified.
            "verified_by_author": sum(1 for c in candidates if c.verified == "yes"),
            "edited_and_verified_by_author": sum(1 for c in candidates if c.verified == "edited"),
            "in_eval": sum(1 for c in candidates if c.verified in ("yes", "edited")),
        },
        "candidates": rows,
    }


def as_question(c: Candidate) -> Question:
    return Question(
        id=c.id,
        company=c.doc_name.split("_")[0].title(),
        doc_name=c.doc_name,
        question=c.question,
        answer=c.answer,
        question_type=f"edgar-{c.kind}",
        question_reasoning=None,
        evidence=tuple(Evidence(c.doc_name, p, c.quote) for p in c.evidence_pages),
        justification=f"From {c.doc_name}: {c.quote}" if c.quote else "",
    )


def verified_questions(path: Path = CANDIDATES) -> list[Question]:
    """Only candidates the author marked as verified."""
    return [as_question(c) for c in load_candidates(path) if c.verified in ("yes", "edited")]


def main() -> None:
    report = check(load_candidates())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    for r in report["candidates"]:
        if r["problems"]:
            print(r["id"], r["problems"])
    print(report["summary"])


if __name__ == "__main__":
    main()
