"""Narrative "why" questions for the analyst set, taken from MD&A sentences (D-032).

    python -m filing_analyst.datasets.analyst_narrative            # extract, review, write
    python -m filing_analyst.datasets.analyst_narrative --offline  # cached reviews only

No model writes these questions. MD&A explains each change in a fixed form: "Server
products revenue increased 1% primarily driven by higher purchases of licenses ...".
A candidate is a sentence of that form: a line item, a direction, then "primarily
due to", "driven by" and the like. The question names the line, the direction and the
fiscal year, and the gold is the sentence itself, so the answer is a quote from the
filing by construction.

Mechanical filters, before any model sees a candidate:
- one sentence, no table cells, between 60 and 450 characters, with one direction
  verb, and no year other than the filing's fiscal year and the one before (a 10-K
  also explains last year's change against the year before that);
- the line named in at most eight words, after removing a heading glued onto the
  sentence ("Google Network Google Network revenues" -> "Google Network revenues");
- that line appears in only one such sentence in the filing, in either direction, so
  the question has one answer.
Then the review model (settings.review_model, neither the generator nor the judge)
checks each with the same rules as the EDGAR narrative set (D-024): every fact in the
answer is in the text, the answer covers the question, and the question has one
reading. Only candidates that pass are kept. At most two per company are drawn,
with a fixed seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.datasets.analyst_filings import AnnualReport, companies, in_scope, pages
from filing_analyst.datasets.analyst_questions import AnalystQuestion, Input
from filing_analyst.datasets.edgar_narrative import Candidate
from filing_analyst.evals.review_candidates import REVIEW_VERSION, review
from filing_analyst.llm import LLM

OUT = Path("evals/datasets/analyst_narrative.jsonl")
REVIEW_OUT = Path("evals/results/analyst/narrative_review.json")
PER_COMPANY = 2

LINE = (
    r"(?:revenues?|net sales|sales|gross margin|gross profit|operating income|operating expenses"
    r"|net income|research and development expenses?|selling, general and administrative "
    r"expenses?|cost of (?:sales|revenues?))"
)
DIRECTION = r"(?P<dir>increased|decreased|grew|declined|rose|fell)"
TRIGGER = (
    r"(?:primarily|mainly|largely|principally)\s+(?:due to|driven by|as a result of"
    r"|because of|reflecting|from)"
)
# Between the line and its verb, only amounts and period words ("revenue of $14.6 billion
# in 2025 increased"); anything else means the line's name continues ("Global sales of
# ProQuad, a vaccine, ...") and the subject would be cut short.
GAP = r"(?:[\s,]+(?:in|for|of|during|fiscal|the|year|20\d\d|\$?[\d.,]+|billion|million|percent|%))*"
LEAD = r"(?:(?:In|During) (?:[Ff]iscal )?20\d\d,?\s*)?"  # "During Fiscal 2026, commercial ..."
SENTENCE = re.compile(
    rf"^{LEAD}(?P<subject>[A-Z][^|]{{0,120}}?\b{LINE}){GAP}\s+{DIRECTION}\b"
    rf"(?P<rest>[^|]{{0,160}}?\b{TRIGGER}\b[^|]{{10,300}}\.)$",
    re.IGNORECASE,
)
DIRECTIONS = re.compile(r"\b(?:increased|decreased|grew|declined|rose|fell)\b", re.IGNORECASE)
YEAR = re.compile(r"\b20\d\d\b")
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
UP = {"increased", "grew", "rose"}


def clean_subject(subject: str) -> str:
    """Drop a heading glued onto the start of a sentence."""
    words = subject.split()
    for k in range(len(words) // 2, 0, -1):
        if [w.lower() for w in words[:k]] == [w.lower() for w in words[k : 2 * k]]:
            return " ".join(words[k:])  # "Europe Europe net sales"
        if [w.lower() for w in words[-k:]] == [w.lower() for w in words[-2 * k : -k]]:
            return " ".join(words[-k:])  # "... Expenses Research and development expenses"
    return subject


def driver(sentence: str, fiscal_year: int) -> dict[str, str] | None:
    """The line a driver sentence explains, its direction and the quote, or None if the
    sentence fails a filter."""
    if not 60 <= len(sentence) <= 450:
        return None
    m = SENTENCE.match(sentence)
    if m is None or len(DIRECTIONS.findall(sentence)) != 1:
        return None  # no driver sentence, or one that moves two ways
    if {int(y) for y in YEAR.findall(sentence)} - {fiscal_year, fiscal_year - 1}:
        return None  # about another pair of years than the filing's own
    subject = clean_subject(m["subject"])
    if len(subject.split()) > 8:
        return None
    # A heading glued on isn't part of the sentence: the quote then starts where the cleaned
    # subject does, which is always a suffix of the matched one. Otherwise the whole
    # sentence is the quote, an opening "In 2025," included.
    quote = sentence if subject == m["subject"] else sentence[m.end("subject") - len(subject) :]
    direction = "increased" if m["dir"].lower() in UP else "decreased"
    return {"subject": subject, "direction": direction, "sentence": quote}


def unique_lines(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One answer per question: drop a line explained more than once, in either direction."""
    keys = [str(f["subject"]).lower() for f in found]
    return [f for f, k in zip(found, keys, strict=True) if keys.count(k) == 1]


def extract(report: AnnualReport) -> list[dict[str, Any]]:
    """Driver sentences in a 10-K, each with the line it explains and its direction."""
    found: list[dict[str, Any]] = []
    for page in pages(report):
        for sentence in SPLIT.split(" ".join(page.text.split())):
            if (d := driver(sentence, report.label)) is not None:
                found.append({"doc_name": report.doc_name, "page": page.index, **d})
    return unique_lines(found)


def candidates() -> list[tuple[AnnualReport, dict[str, Any]]]:
    r = random.Random(int(hashlib.sha256(b"narrative").hexdigest()[:8], 16))  # noqa: S311
    chosen = []
    for c in companies():
        pool = [(report, f) for report in in_scope(c)[-2:] for f in extract(report)]
        r.shuffle(pool)
        chosen += pool[: PER_COMPANY + 1]  # one spare per company, for review failures
    return chosen


def question(company_name: str, report: AnnualReport, f: dict[str, Any]) -> str:
    owner = company_name if company_name.endswith("'s") else f"{company_name}'s"
    subject = f["subject"]
    if subject.lower().startswith("our "):
        subject = f"{owner} {subject[4:]}"  # "Our cloud business' revenues"
    elif subject.split()[0].lower() in {"revenue", "revenues", "net", "total", "gross", "operating",
                                      "research", "selling", "cost", "sales", "consolidated",
                                      "product", "products", "licensed", "services"}:  # fmt: skip
        subject = subject[0].lower() + subject[1:]
    return (f"According to {owner} fiscal {report.label} 10-K, what was the main reason "
            f"{subject} {f['direction']} compared with the prior year?")  # fmt: skip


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
    names = {c.ticker: c.name for c in companies()}
    reviewed, kept = [], []
    per_company: dict[str, int] = {}
    for report, f in candidates():
        if per_company.get(report.ticker, 0) >= PER_COMPANY:
            continue
        q = question(names[report.ticker], report, f)
        cand = Candidate(
            id=f"{report.doc_name}:{f['page']}:{f['subject']}", doc_name=report.doc_name,
            kind="narrative", question=q, answer=f["sentence"], evidence_pages=(f["page"],),
            quote=f["sentence"], absent="", note="",
        )  # fmt: skip
        verdict = review(cand, [p.text for p in pages(report)], llm, s.review_model)
        reviewed.append({**verdict, "question": q, "answer": f["sentence"]})
        print(f"{verdict['verdict']:4} {report.doc_name:18} {q[:100]}  | {verdict['issues'][:60]}")
        if verdict["verdict"] != "pass":
            continue
        per_company[report.ticker] = per_company.get(report.ticker, 0) + 1
        evidence = Input(report.ticker, "text", "", report.label, str(report.period_end), 0.0,
                         report.doc_name, report.accession, [f["page"]])  # fmt: skip
        detail = f"MD&A sentence, {report.doc_name} page {f['page']}"
        kept.append(AnalystQuestion(
            "", "narrative", q, f["sentence"], None, "text", {}, [report.ticker], [report.label],
            [evidence], detail,
        ))  # fmt: skip
    for n, item in enumerate(kept, 1):
        item.id = f"analyst_narrative_{n:03d}"
    OUT.write_text("".join(json.dumps(asdict(q)) + "\n" for q in kept))
    REVIEW_OUT.parent.mkdir(parents=True, exist_ok=True)
    REVIEW_OUT.write_text(json.dumps({
        "model": s.review_model, "version": REVIEW_VERSION, "reviewed_on": str(date.today()),
        "summary": {"reviewed": len(reviewed), "kept": len(kept)}, "candidates": reviewed,
    }, indent=2) + "\n")  # fmt: skip
    print(f"{len(kept)} kept of {len(reviewed)} reviewed")


if __name__ == "__main__":
    main()
