"""The analyst set: every question type in one list, and its frozen dev/test split (D-032).

    python -m filing_analyst.datasets.analyst_set freeze   # writes the split, once
    python -m filing_analyst.datasets.analyst_set check    # the split still matches the set

The questions come from three builders (analyst_questions, analyst_releases,
analyst_narrative). The split is stratified by type, about one third dev, and
depends only on a hash of each question's text, so it needs no seed. It is written
once to evals/datasets/analyst_split.json, with a fingerprint of each question, and
committed before any agent code runs on the set. `check` fails if a question has
been added, removed or changed since: a rebuilt set needs a new decision, not a
silent new split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

SOURCES = [
    Path("evals/datasets/analyst_numeric.jsonl"),
    Path("evals/datasets/analyst_releases.jsonl"),
    Path("evals/datasets/analyst_narrative.jsonl"),
]
SPLIT = Path("evals/datasets/analyst_split.json")
DEV_FRACTION = 1 / 3


def questions() -> list[dict[str, Any]]:
    out = []
    for path in SOURCES:
        out += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return out


def fingerprint(q: dict[str, Any]) -> str:
    """Everything a grade depends on: the question, its gold and its tolerance."""
    content = [q["type"], q["question"], q["answer"], q["value"], q["unit"], q["tolerance"]]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]


def assign(items: list[dict[str, Any]], dev_fraction: float = DEV_FRACTION) -> dict[str, str]:
    by_type: dict[str, list[dict[str, Any]]] = {}
    for q in items:
        by_type.setdefault(q["type"], []).append(q)
    out = {}
    for group in by_type.values():
        ranked = sorted(group, key=lambda q: hashlib.sha256(q["question"].encode()).hexdigest())
        n_dev = round(len(ranked) * dev_fraction)
        for pos, q in enumerate(ranked):
            out[q["id"]] = "dev" if pos < n_dev else "test"
    return out


def freeze() -> dict[str, Any]:
    if SPLIT.exists():
        raise SystemExit(f"{SPLIT} exists: the split is frozen (D-032)")
    items = questions()
    ids = [q["id"] for q in items]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate question ids")
    assignment = assign(items)
    record = {
        "questions": len(items),
        "by_type_and_split": {
            t: dict(Counter(assignment[q["id"]] for q in items if q["type"] == t))
            for t in sorted({q["type"] for q in items})
        },
        "split": {
            q["id"]: {"split": assignment[q["id"]], "fingerprint": fingerprint(q)} for q in items
        },
    }
    SPLIT.write_text(json.dumps(record, indent=2) + "\n")
    return record


def check() -> list[str]:
    frozen = json.loads(SPLIT.read_text())["split"]
    items = {q["id"]: q for q in questions()}
    problems = [f"{i}: not in the frozen split" for i in sorted(set(items) - set(frozen))]
    problems += [f"{i}: in the split but not in the set" for i in sorted(set(frozen) - set(items))]
    problems += [
        f"{i}: changed since the split was frozen"
        for i in sorted(set(items) & set(frozen))
        if fingerprint(items[i]) != frozen[i]["fingerprint"]
    ]
    return problems


def split_of(question_id: str) -> str:
    split: str = json.loads(SPLIT.read_text())["split"][question_id]["split"]
    return split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["freeze", "check"])
    args = parser.parse_args()
    if args.command == "freeze":
        record = freeze()
        print(json.dumps({k: v for k, v in record.items() if k != "split"}, indent=2))
    else:
        problems = check()
        print("\n".join(problems) or "the set matches its frozen split")
        if problems:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
