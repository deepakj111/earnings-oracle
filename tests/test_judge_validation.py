"""Judge-validation sampling and scoring (the numbers behind D-019)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from filing_analyst.evals import judge_validation as jv


def test_quotas_are_balanced_when_every_verdict_is_plentiful() -> None:
    assert jv.quotas({"correct": 100, "incorrect": 40, "declined": 30}, 51) == {
        "correct": 17,
        "incorrect": 17,
        "declined": 17,
    }


def test_quota_shortfall_goes_to_correct_and_rounding_remainder_too() -> None:
    q = jv.quotas({"correct": 100, "incorrect": 40, "declined": 5}, 50)
    assert q == {"correct": 29, "incorrect": 16, "declined": 5}
    assert sum(q.values()) == 50


def test_quotas_never_exceed_what_exists() -> None:
    q = jv.quotas({"correct": 3, "incorrect": 2, "declined": 1}, 50)
    assert q == {"correct": 3, "incorrect": 2, "declined": 1}


def test_agreement_is_reweighted_to_the_population() -> None:
    judge = ["correct", "correct", "incorrect", "incorrect", "declined"]
    reference = ["correct", "incorrect", "incorrect", "incorrect", "declined"]
    population = {"correct": 100, "incorrect": 20, "declined": 10}
    out = jv.agreement(reference, judge, population)
    assert out["agreement_in_sample"] == 0.8
    # Weights: correct 100/2 = 50 each, incorrect 20/2 = 10 each, declined 10/1 = 10.
    # Agreeing weight 50 + 10 + 10 + 10 = 80 out of 130.
    assert out["agreement_weighted_to_population"] == round(80 / 130, 4)
    assert out["reference_agrees_when_judge_says"] == {
        "correct": 0.5,
        "incorrect": 1.0,
        "declined": 1.0,
    }


def test_sample_is_stratified_blind_and_skips_unjudged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jv, "SHEET", tmp_path / "labels" / "sheet.csv")
    monkeypatch.setattr(jv, "KEY", tmp_path / "labels" / "key.json")
    labels = ["correct"] * 20 + ["incorrect"] * 6 + ["declined"] * 2 + ["unjudged"] * 3
    for run in ("closed_book", "oracle"):
        (tmp_path / "results" / run).mkdir(parents=True)
        with (tmp_path / "results" / run / "answers.jsonl").open("w") as f:
            for i, label in enumerate(labels):
                record = {"id": f"q{i}", "label": label, "question": "Q?", "gold": "G"}
                f.write(json.dumps({**record, "answer": f"{run} answer"}) + "\n")

    jv.sample(tmp_path / "results", 12)
    key = json.loads(jv.KEY.read_text())
    assert key["population"] == {"correct": 40, "incorrect": 12, "declined": 4}
    verdicts = [item["judge_label"] for item in key["items"].values()]
    assert {v: verdicts.count(v) for v in jv.LABELS} == {
        "correct": 4,
        "incorrect": 4,
        "declined": 4,
    }
    with jv.SHEET.open() as f:
        sheet = list(csv.DictReader(f))
    assert len(sheet) == 12
    # The sheet shows neither the judge's verdict nor which setting produced the answer.
    assert set(sheet[0]) == {
        "item",
        "question",
        "gold_answer",
        "candidate_answer",
        "reference_label",
        "note",
    }
    with pytest.raises(SystemExit):
        jv.sample(tmp_path / "results", 12)  # never overwrites a labelled sheet
