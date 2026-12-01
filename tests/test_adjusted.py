"""Raw vs adjusted accuracy over disputed gold answers."""

from __future__ import annotations

from typing import Any

import pytest

from filing_analyst.evals.adjusted import adjust_run


def row(i: str, label: str, qtype: str = "metrics-generated") -> dict[str, Any]:
    return {"id": i, "label": label, "question_type": qtype}


def test_only_disputed_judged_answers_are_rejudged() -> None:
    rows = [row("a", "correct"), row("b", "incorrect"), row("c", "incorrect"),
            row("d", "unjudged")]  # fmt: skip
    disputes = {"b": {}, "d": {}}
    asked: list[str] = []

    def rejudge(r: dict[str, Any], d: dict[str, str]) -> str:
        asked.append(r["id"])
        return "correct"

    out = adjust_run(rows, disputes, rejudge)
    assert asked == ["b"]  # "d" has no verdict to adjust
    assert out["rejudged"] == [
        {"id": "b", "raw": "incorrect", "adjusted": "correct", "changed": True}
    ]
    assert (out["raw"]["n"], out["raw"]["mean"]) == (3, round(1 / 3, 4))
    assert out["adjusted"]["mean"] == round(2 / 3, 4)


def test_a_rejudge_can_also_lower_accuracy() -> None:
    out = adjust_run([row("a", "correct")], {"a": {}}, lambda r, d: "incorrect")
    assert (out["raw"]["mean"], out["adjusted"]["mean"]) == (1.0, 0.0)


def test_failed_rows_are_left_out_and_an_empty_run_has_no_mean() -> None:
    out = adjust_run([row("a", "error"), row("b", "correct")], {"a": {}}, lambda r, d: "correct")
    assert out["rejudged"] == [] and out["raw"]["n"] == 1
    empty = adjust_run([row("a", "error")], {}, lambda r, d: "correct")
    assert empty["raw"] == {"n": 0, "mean": None, "ci95": None}


def test_every_dispute_quotes_its_listed_page() -> None:
    """Each filing quote (parts split by ' ... ') is on its 1-based page, when the PDFs are here."""
    from filing_analyst.datasets.financebench import default_dir, pdf_path
    from filing_analyst.evals.adjusted import load_disputes
    from filing_analyst.ingest.pdf import load_or_parse

    root = default_dir()
    disputes = load_disputes()
    if not all(pdf_path(d["doc_name"], root).exists() for d in disputes.values()):
        pytest.skip("needs the FinanceBench PDFs")
    for qid, d in disputes.items():
        page = load_or_parse(pdf_path(d["doc_name"], root), root / "parsed")[int(d["page"]) - 1]
        text = " ".join(page.text.split())
        for part in d["filing_quote"].split(" ... "):
            assert " ".join(part.split()) in text, (qid, part)
