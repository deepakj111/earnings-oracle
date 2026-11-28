"""Check FinanceBench evidence page numbers against our PDF text extraction.

Page-level retrieval metrics are only meaningful if our page indices line up
with the dataset's `evidence_page_num`. For each evidence item, find the
page whose text best covers the evidence text, then report the offset from
the labelled page. If the labels are 0-based and match our extraction, the
offset should almost always be 0.

    python -m finrag.evals.check_financebench_pages
"""

from __future__ import annotations

import re
from collections import Counter

from finrag.datasets.financebench import default_dir, load_questions, pdf_path
from finrag.ingest.pdf import load_or_parse

_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def coverage(evidence: set[str], page: set[str]) -> float:
    return len(evidence & page) / len(evidence) if evidence else 0.0


def main() -> None:
    root = default_dir()
    cache_dir = root / "parsed"
    offsets: Counter[int | str] = Counter()
    low_coverage = []
    for q in load_questions(root):
        for ev in q.evidence:
            pages = load_or_parse(pdf_path(ev.doc_name, root), cache_dir)
            ev_tokens = tokens(ev.text)
            scores = [coverage(ev_tokens, tokens(p.text)) for p in pages]
            best = max(range(len(scores)), key=scores.__getitem__)
            if scores[ev.page_num] == scores[best]:
                best = ev.page_num  # tie: the same text can appear on several pages
            if scores[best] < 0.8:
                offsets["no page covers >=80% of evidence"] += 1
                low_coverage.append((q.id, ev.doc_name, ev.page_num, best, round(scores[best], 2)))
            else:
                offsets[best - ev.page_num] += 1

    total = sum(offsets.values())
    print(f"{total} evidence items")
    for offset, n in offsets.most_common():
        print(f"  best page - labelled page = {offset}: {n} ({n / total:.0%})")
    for row in low_coverage[:10]:
        print("  low coverage:", row)


if __name__ == "__main__":
    main()
