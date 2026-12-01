"""Check FinanceBench evidence page numbers against our PDF text extraction.

Page-level retrieval metrics are only meaningful if our page indices line up
with the dataset's `evidence_page_num`. For each evidence item, find the
page whose text best covers the evidence text, then report the offset from
the labelled page. If the labels are 0-based and match our extraction, the
offset should almost always be 0.

    python -m filing_analyst.evals.check_financebench_pages

Writes evals/results/financebench/page_check.json (D-007).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from filing_analyst.datasets.financebench import default_dir, load_questions, pdf_path
from filing_analyst.evals.metrics import coverage, tokens
from filing_analyst.ingest.pdf import load_or_parse

OUT = Path("evals/results/financebench/page_check.json")


def main() -> None:
    root = default_dir()
    cache_dir = root / "parsed"
    offsets: Counter[int | str] = Counter()
    low_coverage = []
    best_is_labelled = 0
    for q in load_questions(root):
        for ev in q.evidence:
            pages = load_or_parse(pdf_path(ev.doc_name, root), cache_dir)
            ev_tokens = tokens(ev.text)
            scores = [coverage(ev_tokens, tokens(p.text)) for p in pages]
            best = max(range(len(scores)), key=scores.__getitem__)
            if scores[ev.page_num] == scores[best]:
                best = ev.page_num  # tie: the same text can appear on several pages
            best_is_labelled += best == ev.page_num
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
    report = {
        "evidence_items": total,
        "best_page_is_labelled_page": best_is_labelled,
        "offsets": {str(k): v for k, v in offsets.most_common()},
        "below_80pct_coverage": [
            dict(
                zip(("id", "doc_name", "labelled_page", "best_page", "coverage"), row, strict=True)
            )
            for row in low_coverage
        ],
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
