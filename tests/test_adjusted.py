"""Raw vs adjusted accuracy over disputed gold answers."""

from __future__ import annotations

from typing import Any

from finrag.evals.adjusted import adjust_run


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
    assert out["rejudged"] == [{"id": "b", "raw": "incorrect", "adjusted": "correct"}]
    assert (out["raw"]["n"], out["raw"]["mean"]) == (3, round(1 / 3, 4))
    assert out["adjusted"]["mean"] == round(2 / 3, 4)


def test_a_rejudge_can_also_lower_accuracy() -> None:
    out = adjust_run([row("a", "correct")], {"a": {}}, lambda r, d: "incorrect")
    assert (out["raw"]["mean"], out["adjusted"]["mean"]) == (1.0, 0.0)
