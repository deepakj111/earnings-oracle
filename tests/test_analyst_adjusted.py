"""Accuracy with and without the analyst set's known gold errors (D-034)."""

from __future__ import annotations

import json
from pathlib import Path

from filing_analyst.datasets import analyst_set
from filing_analyst.evals.analyst_adjusted import ERRORS, adjust


def test_a_gold_error_is_left_out_of_the_adjusted_count_only() -> None:
    rows = [
        {"id": "a", "label": "correct", "correct": 1.0},
        {"id": "b", "label": "incorrect", "correct": 0.0},
        {"id": "c", "label": "error"},
        {"id": "d", "label": "correct", "correct": 1.0},
    ]
    out = adjust(rows, {"b"})
    assert out["raw"] == {"n": 3, "correct": 2 / 3}
    assert out["without_gold_errors"] == {"n": 2, "correct": 1.0, "excluded": ["b"]}


def test_every_listed_gold_error_is_a_question_in_the_set() -> None:
    errors = json.loads(Path(ERRORS).read_text())["errors"]
    ids = {q["id"] for q in analyst_set.questions()}
    assert set(errors) <= ids and all(errors.values())
