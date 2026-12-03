"""The stress set's rules and its frozen form (D-036). No network."""

from __future__ import annotations

import json
import random
from pathlib import Path

from filing_analyst.datasets import analyst_set, analyst_stress


def test_a_threshold_splits_the_values_with_room_on_both_sides() -> None:
    r = random.Random(0)  # noqa: S311 (a fixed seed, not security)
    values = [5.0, 12.0, 18.0, 31.0, 40.0]
    for _ in range(50):
        level = analyst_stress.threshold_for(values, r)
        assert level is not None
        assert all(abs(v - level) >= 0.5 for v in values)
        assert 2 <= sum(v > level for v in values) <= 3
    assert analyst_stress.threshold_for([10.0, 10.2, 10.4, 10.6], r) is None  # too close


def test_the_committed_set_is_as_frozen_and_covers_every_type() -> None:
    assert analyst_stress.check() == []
    items = analyst_stress.load()
    assert len(items) == 60 and len({q["id"] for q in items}) == 60
    for kind in analyst_stress.MAKERS:
        assert sum(q["type"] == kind for q in items) == 12
    assert all(len(q["tickers"]) >= 5 for q in items)
    assert not any("JNJ" in q["tickers"] and "research and development" in q["question"]
                   for q in items)  # fmt: skip
    # The stress ids never collide with the analyst set's, whose split is separately frozen.
    assert not {q["id"] for q in items} & {q["id"] for q in analyst_set.questions()}


def test_every_gold_follows_from_its_inputs() -> None:
    for q in analyst_stress.load():
        if q["type"] == "stress_combined":
            top = sum(i["value"] for i in q["inputs"][0::2])
            bottom = sum(i["value"] for i in q["inputs"][1::2])
            assert abs(top / bottom * 100 - q["value"]) <= 0.05
            assert analyst_set.numeric_gold(q) is not None
        else:
            assert analyst_set.numeric_gold(q) is None  # judged: a company or a list
        assert analyst_set.as_question(q).evidence


def test_a_changed_question_is_reported(tmp_path: Path) -> None:
    items = analyst_stress.load()
    items[0]["answer"] = "someone else"
    path = tmp_path / "q.jsonl"
    path.write_text("".join(json.dumps(q) + "\n" for q in items[:-1]))
    problems = analyst_stress.check(path)
    assert f"{items[0]['id']}: changed since it was frozen" in problems
    assert f"{items[-1]['id']}: frozen but missing" in problems
