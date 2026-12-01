"""Every committed answer summary follows from its committed per-question rows.

This needs no API, cache or data, so it runs in CI. A change to the scoring code
that would move a published number fails here until the results are rebuilt
(`python -m filing_analyst.evals.answers <config> --offline`) and the change is reviewed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from filing_analyst.evals.answers import RESULTS_DIR, summarize

RUNS = sorted(p.parent for p in RESULTS_DIR.glob("*/*/summary.json"))


def test_there_are_committed_runs_to_check() -> None:
    assert len(RUNS) >= 10


@pytest.mark.parametrize("run", RUNS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_summary_matches_its_rows(run: Path) -> None:
    summary = json.loads((run / "summary.json").read_text())
    lines = (run / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == summary["questions"]
    models = summary["models"]
    assert summarize(rows, models["generator"], models["judge"]) == summary["results"]
