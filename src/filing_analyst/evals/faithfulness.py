"""Faithfulness: the share of an answer's figures found in what the answer cites (D-036).

    python -m filing_analyst.evals.faithfulness stress analyst_stress/agent ...

A program decides, with no model. A *figure* is a money amount or large count the
answer states: a number with a "$", a scale word, or thousands separators. Percentages,
years, page numbers and small plain numbers are left out: the ratios these questions ask
for are computed by the agent and appear in no filing. Each distinct figure counts once
per answer.

A figure is *confirmed* when it equals, to the precision it is written with:
- a number printed on a cited page, read as units, thousands, millions or billions
  (a table's unit is rarely next to the number); or
- the value of a cited XBRL fact, looked up in the facts table by the cited filing's
  accession and concept. The value the model writes inside a citation is never used.
  A figure written without a scale word may be the fact in thousands, millions or
  billions, as under an "in millions" heading.

A reply that was cut off carries no citations, so it is left out and counted.

Signs are ignored, since filings print outflows both ways. A difference or sum the agent
computed is not confirmed; that is the same for every setting compared.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filing_analyst.datasets import analyst_corpus
from filing_analyst.tools import facts

RESULTS = Path("evals/results/answers")
OUT_DIR = Path("evals/results/faithfulness")

_FIGURE = re.compile(
    r"(?<![\w.,-])(?P<dollar>\$)?\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?![\d,]*\d)(?P<scale>\s?(?:billion|million|thousand|bn\b|mn\b|[BMK](?![A-Za-z])))?"
    r"(?P<pct>\s?\\?%|\s?percent)?",
    re.I,
)
_LATEX_GROUP = re.compile(r"\\(?:text|mathbf|mathrm|textbf)\{([^{}]*)\}")
_SCALES = {"billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "mn": 1e6, "m": 1e6,
           "thousand": 1e3, "k": 1e3}  # fmt: skip
_PRINTED = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_PAGE_UNITS = (1.0, 1e3, 1e6, 1e9)
_ACCESSION = re.compile(r"\b\d{10}-\d{2}-\d{6}\b")
_CONCEPT = re.compile(r"\b[A-Z][A-Za-z]{5,}\b")


@dataclass(frozen=True)
class Figure:
    value: float  # in units
    half_step: float  # half of the last written digit, in units
    scaled: bool  # written with a scale word
    text: str = field(default="", compare=False)  # as written


def figures(text: str) -> list[Figure]:
    # LaTeX writes "\$", "{,}" and "\text{ million}"; read them as plain text.
    text = text.replace("\\$", "$").replace("{,}", ",")
    text = _LATEX_GROUP.sub(r"\1", text)
    found: dict[Figure, None] = {}
    for m in _FIGURE.finditer(text):
        if m["pct"] or not (m["dollar"] or m["scale"] or "," in m["num"]):
            continue
        word = (m["scale"] or "").strip().lower()
        scale = _SCALES.get(word, 1.0)
        number = m["num"].replace(",", "")
        decimals = len(number.partition(".")[2])
        step = 0.5 * 10**-decimals * scale
        found.setdefault(Figure(float(number) * scale, step, bool(word), m[0].strip()), None)
    return list(found)


def confirmed(figure: Figure, printed: Iterable[float], values: Iterable[float]) -> bool:
    limit = figure.half_step * (1 + 1e-9)
    # Without a scale word, the answer may be in a unit its heading states ("in millions").
    units = (1.0,) if figure.scaled else _PAGE_UNITS
    if any(abs(figure.value - abs(v) / u) <= limit for v in values for u in units):
        return True
    return any(abs(figure.value - p * unit) <= limit for p in printed for unit in _PAGE_UNITS)


def printed_numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in _PRINTED.findall(text)}


def fact_values(filing: str, description: str) -> list[float]:
    """The values of the cited concepts in the cited filing, from the facts table."""
    accessions = _ACCESSION.findall(f"{filing} {description}")
    if not accessions:
        accessions = [d.accession for d in analyst_corpus.documents() if d.doc_name == filing]
    concepts = sorted(set(_CONCEPT.findall(description)))
    if not accessions or not concepts:
        return []
    # Both lists hold only what the patterns above allow: digits and dashes, letters.
    quoted = (", ".join(f"'{x}'" for x in xs) for xs in (accessions, concepts))
    accession_list, concept_list = quoted
    result = facts.sql(
        "SELECT DISTINCT value FROM facts "  # noqa: S608
        f"WHERE accession IN ({accession_list}) AND concept IN ({concept_list})"
    )
    if "error" in result:
        raise RuntimeError(f"fact lookup failed: {result['error']}")
    return [float(row[0]) for row in result["rows"]]


def page_text(doc_name: str, page: int) -> str:
    for doc in analyst_corpus.documents():
        if doc.doc_name == doc_name:
            pages = doc.pages()
            return pages[page].text if 0 <= page < len(pages) else ""
    return ""  # a cited filing that isn't there confirms nothing


def check_row(
    row: dict[str, Any],
    page: Callable[[str, int], str] = page_text,
    lookup: Callable[[str, str], list[float]] = fact_values,
) -> tuple[list[Figure], list[Figure]]:
    """The figures one answer states, and those among them that nothing cited confirms."""
    stated = figures(row.get("answer", ""))
    if not stated:
        return [], []
    printed: set[float] = set()
    for doc_name, number in {(d, p) for d, p in row.get("cited_pages", [])}:
        printed |= printed_numbers(page(doc_name, number))
    values = [v for filing, text in row.get("cited_facts", []) for v in lookup(filing, text)]
    return stated, [f for f in stated if not confirmed(f, printed, values)]


def score_row(
    row: dict[str, Any],
    page: Callable[[str, int], str] = page_text,
    lookup: Callable[[str, str], list[float]] = fact_values,
) -> tuple[int, int]:
    """(figures confirmed, figures stated) for one answer."""
    stated, missing = check_row(row, page, lookup)
    return len(stated) - len(missing), len(stated)


def score_run(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answered = [r for r in rows if r.get("label") != "error"]
    scores = {r["id"]: score_row(r) for r in answered if not r.get("parse_failed")}
    done = sum(c for c, _ in scores.values())
    stated = sum(n for _, n in scores.values())
    return {
        "answers": len(scores),
        "cut_off_left_out": len(answered) - len(scores),
        "answers_with_figures": sum(n > 0 for _, n in scores.values()),
        "figures": stated,
        "confirmed": done,
        "share": round(done / stated, 4) if stated else None,
        "per_question": {i: list(s) for i, s in sorted(scores.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("name", help="name of the report")
    parser.add_argument("runs", nargs="+", help="run directories under evals/results/answers")
    args = parser.parse_args()
    report = {}
    for run in args.runs:
        lines = (RESULTS / run / "answers.jsonl").read_text(encoding="utf-8").splitlines()
        report[run] = score_run([json.loads(x) for x in lines])
        r = report[run]
        print(f"{run}: {r['confirmed']}/{r['figures']} confirmed ({r['share']})")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.name}.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
