"""`read_section`: one item of a 10-K (1, 1A, 7, 7A, 8, ...), with its pages (D-033).

    python -m filing_analyst.tools.sections check   # which items are found, over the analyst set

A 10-K's items start with a heading line such as "Item 7. Management's Discussion
and Analysis". The table of contents lists the same headings first, as table rows
or with page numbers, so a heading counts only on a line of its own, outside a
table. Of several remaining matches for one item, the one followed by the longest
stretch of text before the next item's heading is the section itself.

Some companies incorporate items by reference (Wells Fargo's annual report): the
section then holds the cross-reference, and the tool returns that text as it is.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filing_analyst.ingest.pdf import Page
from filing_analyst.tools import filings

ITEMS = ["1", "1A", "1B", "1C", "2", "3", "4", "5", "6", "7", "7A", "8", "9", "9A", "9B", "9C",
         "10", "11", "12", "13", "14", "15", "16"]  # fmt: skip
HEADING = re.compile(
    # "Item 7. Management's ...", "ITEM 7.MANAGEMENT'S ..." and "Item 1A\u2014Risk Factors"
    r"^\s*item\s*(?P<item>1[abc]|7a|9[abc]|1[0-6]|[1-9])(?![0-9a-z])\s*[.:\-\u2013\u2014]?\s*"
    r"(?P<title>.{0,120})$",
    re.IGNORECASE,
)
# Companies that drop the "Item" label (Intel, McDonald's) head sections with the title
# alone. Item 1's title, "Business", is too common a subheading to use this way.
TITLES = {
    "1A": r"risk factors",
    "7": r"management.s discussion and analysis"
    r"(?: of financial condition and results of operations)?",
    "7A": r"quantitative and qualitative disclosures? about market risks?",
    "8": r"financial statements and supplementary (?:data|details)",
}
TITLE_LINE = {item: re.compile(rf"^\s*{t}\s*\.?\s*$", re.IGNORECASE) for item, t in TITLES.items()}
CHECK_OUT = Path("evals/results/analyst/sections_check.json")
DEFAULT_WORDS = 6000


@dataclass(frozen=True)
class Heading:
    item: str
    page: int
    line: int
    title: str


@dataclass(frozen=True)
class Section:
    item: str
    title: str
    pages: list[int]
    text: str


def heading_of(line: str) -> tuple[str, str] | None:
    """(item, title) if the line is an item heading."""
    cells = [c.strip() for c in line.split("|")]
    if len(cells) > 2:
        return None  # "Item 1A | Risk Factors | 14": a contents row, with its page number
    if len(cells) == 2:  # "ITEM 1A. | RISK FACTORS": a heading laid out as two cells
        m = HEADING.match(cells[0])
        if m is None or (m["title"] or "").strip() or re.search(r"\d\s*$", cells[1]):
            return None
        return m["item"].upper(), cells[1]
    m = HEADING.match(line)
    if m is None:
        return None
    title = (m["title"] or "").strip()
    if re.search(r"\d+\s*$", title) and len(title.split()) <= 12:
        return None  # "Risk Factors 12": a contents line with its page number
    return m["item"].upper(), title


def headings(doc: list[Page]) -> list[Heading]:
    out = []
    titled = []
    for page in doc:
        for i, line in enumerate(page.text.splitlines()):
            if (found := heading_of(line)) is not None:
                out.append(Heading(found[0], page.index, i, found[1]))
            elif "|" not in line:
                for item, pattern in TITLE_LINE.items():
                    if pattern.match(line):
                        titled.append(Heading(item, page.index, i, line.strip()))
    # Title-only headings count for an item only when no "Item" heading names it.
    labelled = {h.item for h in out}
    return out + [h for h in titled if h.item not in labelled]


def _position(doc: list[Page], h: Heading) -> int:
    """Characters before the heading, across the document."""
    before = sum(len(p.text) + 1 for p in doc[: h.page])
    lines = doc[h.page].text.splitlines()
    return before + sum(len(x) + 1 for x in lines[: h.line])


def sections(doc: list[Page]) -> dict[str, Section]:
    """Each item found, cut at the next heading of any item."""
    found = sorted(headings(doc), key=lambda h: (h.page, h.line))
    if not found:
        return {}
    flat = "\n".join(p.text for p in doc)
    starts = [_position(doc, h) for h in found]
    page_starts = [sum(len(p.text) + 1 for p in doc[:i]) for i in range(len(doc))]
    best: dict[str, tuple[int, int, int]] = {}  # item -> (length, start, end)
    for k, h in enumerate(found):
        end = starts[k + 1] if k + 1 < len(found) else len(flat)
        length = end - starts[k]
        if length > best.get(h.item, (-1, 0, 0))[0]:
            best[h.item] = (length, starts[k], end)
    out = {}
    for item, (_, start, end) in best.items():
        first = max(i for i, s in enumerate(page_starts) if s <= start)
        last = max(i for i, s in enumerate(page_starts) if s < end)
        title = next(h.title for h in found if h.item == item and _position(doc, h) == start)
        out[item] = Section(item, title, list(range(first, last + 1)), flat[start:end].strip())
    return out


def read_section(
    ticker: str, fiscal_year: int, item: str, offset: int = 0, max_words: int = DEFAULT_WORDS
) -> dict[str, Any]:
    """One item of a company's 10-K for a fiscal year, `max_words` at a time from `offset`."""
    filing = filings.annual_filing(ticker, fiscal_year)
    found = sections(filings.pages(filing))
    item = item.upper().removeprefix("ITEM").strip().rstrip(".")
    if item not in found:
        return {"filing": filing.doc_name, "item": item, "found": False,
                "items_found": sorted(found, key=ITEMS.index)}  # fmt: skip
    s = found[item]
    words = s.text.split()
    part = words[offset : offset + max_words]
    nxt = offset + max_words
    return {
        "filing": filing.doc_name, "accession": filing.accession, "item": item, "found": True,
        # Pages are cited 1-based, as everywhere else (retrieve/index.py, generate/answer.py).
        "title": s.title, "pages": [p + 1 for p in s.pages], "words": len(words), "offset": offset,
        "text": " ".join(part), "next_offset": nxt if nxt < len(words) else None,
    }  # fmt: skip


def check() -> dict[str, Any]:
    from filing_analyst.datasets.analyst_filings import companies, in_scope

    rows: list[dict[str, Any]] = []
    for c in companies():
        for r in in_scope(c):
            filing = filings.annual_filing(c.ticker, r.label)
            found = sections(filings.pages(filing))
            words = {k: len(found[k].text.split()) for k in sorted(found, key=ITEMS.index)}
            rows.append({"filing": filing.doc_name, "items": words})
    wanted = ["1", "1A", "7", "8"]
    summary: dict[str, Any] = {
        "filings": len(rows),
        "found": {i: sum(i in r["items"] for r in rows) for i in wanted},
        "found_with_200_words_or_more": {
            i: sum(r["items"].get(i, 0) >= 200 for r in rows) for i in wanted
        },
        "missing": {i: [r["filing"] for r in rows if i not in r["items"]] for i in wanted},
    }
    report = {"summary": summary, "filings": rows}
    CHECK_OUT.parent.mkdir(parents=True, exist_ok=True)
    CHECK_OUT.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["check"])
    parser.parse_args()
    print(json.dumps(check()["summary"], indent=2))


if __name__ == "__main__":
    main()
