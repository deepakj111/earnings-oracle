"""Accuracy on the analyst set with and without its known gold errors (D-034).

    python -m filing_analyst.evals.analyst_adjusted analyst_dev_baseline

The set is frozen (D-032), so a question found to have wrong gold stays in it and is
listed in evals/datasets/analyst_gold_errors.json. Every run's accuracy is reported
both raw and without those questions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ERRORS = Path("evals/datasets/analyst_gold_errors.json")
ANSWERS = Path("evals/results/answers")
OUT = Path("evals/results/adjusted")


def adjust(rows: list[dict[str, Any]], excluded: set[str]) -> dict[str, Any]:
    judged = [r for r in rows if r["label"] not in ("error", "unjudged")]
    kept = [r for r in judged if r["id"] not in excluded]
    return {
        "raw": {"n": len(judged), "correct": sum(r["correct"] for r in judged) / len(judged)},
        "without_gold_errors": {
            "n": len(kept),
            "correct": round(sum(r["correct"] for r in kept) / len(kept), 4),
            "excluded": sorted(r["id"] for r in judged if r["id"] in excluded),
        },
    }


def main() -> None:
    config = sys.argv[1]
    excluded = set(json.loads(ERRORS.read_text())["errors"])
    report = {}
    for run in sorted((ANSWERS / config).iterdir()):
        rows = [json.loads(x) for x in (run / "answers.jsonl").read_text().splitlines()]
        report[run.name] = adjust(rows, excluded)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{config}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
