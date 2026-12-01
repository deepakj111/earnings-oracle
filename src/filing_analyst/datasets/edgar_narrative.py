"""Narrative, unanswerable and false-premise questions over the EDGAR corpus.

    python -m filing_analyst.datasets.edgar_narrative        # mechanical checks on every candidate

Candidates live in evals/datasets/edgar_narrative_candidates.csv. They are
model-drafted from the filings' parsed text and machine-verified, not
human-verified (D-024). A candidate enters the eval only if it passes:
1. the mechanical checks here, which need no model:
   - every quote is verbatim on one of its evidence pages;
   - every number in the answer appears in its quotes or its question;
   - every capitalized name in the answer (segments, products, places)
     appears in its quotes or its question;
   - for unanswerable questions, the `absent` pattern matches nowhere in the
     filing;
2. a review by a model that is neither the generator nor the judge
   (evals/review_candidates.py), whose verdicts are saved in
   evals/results/edgar/narrative_review.json.

Kinds:
- narrative: answered by passages. `quote` holds one or more quotes, one per
  line, that together cover every fact in the answer.
- unanswerable: the filing doesn't contain the answer, and the right
  behaviour is to say so.
- false_premise: the question assumes something the filing contradicts or
  never states; `quote` shows what the filing says instead.

The mechanical checks write evals/results/edgar/narrative_check.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filing_analyst.datasets import edgar
from filing_analyst.datasets.financebench import Evidence, Question

CANDIDATES = Path("evals/datasets/edgar_narrative_candidates.csv")
OUT = Path("evals/results/edgar/narrative_check.json")
REVIEW = Path("evals/results/edgar/narrative_review.json")
KINDS = ("narrative", "unanswerable", "false_premise")
FIELDS = ["id", "doc_name", "kind", "question", "answer", "evidence_pages", "quote", "absent",
          "note"]  # fmt: skip
_FORM = re.compile(r"\b10-[KQ]s?\b")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_NAME = re.compile(r"[A-Z][\w&'.-]*")
_SENTENCE_START = re.compile(r"(?:^|[.:;!?(]\s*)$")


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


def fingerprint(c: Candidate) -> str:
    """A hash of everything a check or review judges, so a candidate edited after it
    passed is not admitted on its old verdict."""
    content = [c.doc_name, c.kind, c.question, c.answer, list(c.evidence_pages), c.quote, c.absent]
    return hashlib.sha256(json.dumps(content).encode()).hexdigest()[:16]


def _flat(text: str) -> str:
    return " ".join(text.split())


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def _names(text: str) -> set[str]:
    """Capitalized words that don't start a sentence or clause: likely names."""
    return {
        m.group(0).rstrip(".,;:'")
        for m in _NAME.finditer(text)
        if not _SENTENCE_START.search(text[: m.start()])
    }


def unsupported(c: Candidate) -> list[str]:
    """Numbers and names in the answer found in neither its quotes nor its question."""
    answer = _FORM.sub("", c.answer)  # "10-K" is a document type, not a fact
    source = c.quote + "\n" + c.question
    source_words = {w.lower() for w in re.findall(r"[\w&'.-]+", source)}
    source_words |= {w.rstrip(".,;:'") for w in source_words}
    missing = [f"number {n}" for n in sorted(_numbers(answer) - _numbers(source))]
    missing += [f"name {n!r}" for n in sorted(_names(answer)) if n.lower() not in source_words]
    return missing


def check_candidate(c: Candidate, pages: list[str]) -> list[str]:
    """Problems with one candidate; empty if every mechanical check holds."""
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
    problems += [f"answer states a {m} that its quotes don't" for m in unsupported(c)]
    return problems


def check(candidates: list[Candidate]) -> dict[str, Any]:
    filings = {f.doc_name: f for f in edgar.filings()}
    rows = []
    for c in candidates:
        if c.doc_name not in filings:
            rows.append({"id": c.id, "problems": [f"unknown filing {c.doc_name}"]})
            continue
        pages = [p.text for p in edgar.pages(filings[c.doc_name])]
        problems = check_candidate(c, pages)
        rows.append(
            {"id": c.id, "kind": c.kind, "fingerprint": fingerprint(c), "problems": problems}
        )
    return {
        "summary": {
            "candidates": len(rows),
            "by_kind": {k: sum(1 for c in candidates if c.kind == k) for k in KINDS},
            "passing_mechanical_checks": sum(not r["problems"] for r in rows),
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


def passed(
    candidates: list[Candidate], check_path: Path = OUT, review_path: Path = REVIEW
) -> set[str]:
    """Ids whose current content passed both the mechanical checks and the model review.

    A result counts only if its fingerprint matches the candidate as it is now.
    """
    if not (check_path.exists() and review_path.exists()):
        return set()
    current = {c.id: fingerprint(c) for c in candidates}
    checked = json.loads(check_path.read_text())["candidates"]
    reviewed = json.loads(review_path.read_text())["candidates"]
    mechanical = {
        r["id"]
        for r in checked
        if not r["problems"] and r.get("fingerprint") == current.get(r["id"])
    }
    review_ok = {
        r["id"]
        for r in reviewed
        if r["verdict"] == "pass" and r.get("fingerprint") == current.get(r["id"])
    }
    return mechanical & review_ok


def verified_questions(
    path: Path = CANDIDATES, check_path: Path = OUT, review_path: Path = REVIEW
) -> list[Question]:
    """Candidates that pass the mechanical checks and the model review (D-024)."""
    candidates = load_candidates(path)
    keep = passed(candidates, check_path, review_path)
    return [as_question(c) for c in candidates if c.id in keep]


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
