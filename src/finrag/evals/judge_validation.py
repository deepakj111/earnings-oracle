"""Check the LLM judge against human labels.

    python -m finrag.evals.judge_validation sample evals/results/answers/<config> -n 50
    python -m finrag.evals.judge_validation score

`sample` writes evals/labels/judge_validation.csv: a blind sheet with the
question, gold answer and candidate answer, in shuffled order, with no judge
verdict and no hint of which setting produced the answer. A person fills in
`human_label` (correct / incorrect / declined) using the same rubric as the
judge. `score` compares the two and writes agreement, Cohen's kappa and the
confusion matrix to evals/results/judge_validation/summary.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

LABELS = ("correct", "incorrect", "declined")
SHEET = Path("evals/labels/judge_validation.csv")
KEY = Path("evals/labels/judge_validation_key.json")  # item -> run, question, judge label
OUT = Path("evals/results/judge_validation/summary.json")
SEED = 20261129


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement between two raters, corrected for the agreement expected by chance."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def sample(results_dir: Path, n: int) -> None:
    if SHEET.exists():
        raise SystemExit(f"{SHEET} exists; refusing to overwrite labels")
    rng = random.Random(SEED)  # noqa: S311 (reproducible sampling, not security)
    runs = sorted(p for p in results_dir.iterdir() if (p / "answers.jsonl").exists())
    per_run = max(1, n // len(runs))
    items = []
    for run_dir in runs:
        rows = [json.loads(line) for line in (run_dir / "answers.jsonl").open(encoding="utf-8")]
        rows = [r for r in rows if r["label"] != "unjudged"]  # nothing to compare against
        for row in rng.sample(rows, min(per_run, len(rows))):
            item_id = hashlib.sha256(f"{run_dir.name}:{row['id']}".encode()).hexdigest()[:10]
            items.append((item_id, run_dir.name, row))
    rng.shuffle(items)

    SHEET.parent.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item", "question", "gold_answer", "candidate_answer", "human_label", "note"])
        for item_id, _, row in items:
            w.writerow([item_id, row["question"], row["gold"], row["answer"], "", ""])
    key = {
        item_id: {"run": run, "question_id": row["id"], "judge_label": row["label"]}
        for item_id, run, row in items
    }
    KEY.write_text(json.dumps({"source": str(results_dir), "items": key}, indent=2) + "\n")
    print(f"wrote {len(items)} items to {SHEET} (fill in human_label: {', '.join(LABELS)})")


def score() -> None:
    key = json.loads(KEY.read_text())["items"]
    with SHEET.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    labelled = [r for r in rows if r["human_label"].strip()]
    bad = [r["item"] for r in labelled if r["human_label"].strip().lower() not in LABELS]
    if bad:
        raise SystemExit(f"unknown labels on items {bad}; use {LABELS}")
    human = [r["human_label"].strip().lower() for r in labelled]
    judge = [key[r["item"]]["judge_label"] for r in labelled]

    confusion = {h: {j: 0 for j in LABELS} for h in LABELS}
    for h, j in zip(human, judge, strict=True):
        confusion[h][j] += 1
    as_binary = [
        ["correct" if x == "correct" else "not_correct" for x in v] for v in (human, judge)
    ]
    disagreements = [
        {
            "item": r["item"],
            "run": key[r["item"]]["run"],
            "human": h,
            "judge": j,
            "note": r["note"],
        }
        for r, h, j in zip(labelled, human, judge, strict=True)
        if h != j
    ]
    summary = {
        "labelled": len(labelled),
        "unlabelled": len(rows) - len(labelled),
        "agreement": round(sum(h == j for h, j in zip(human, judge, strict=True)) / len(human), 4),
        "cohen_kappa": round(cohen_kappa(human, judge), 4),
        "cohen_kappa_correct_vs_not": round(cohen_kappa(*as_binary), 4),
        "confusion_human_rows_judge_columns": confusion,
        "human_label_counts": dict(Counter(human)),
        "judge_label_counts": dict(Counter(judge)),
        "disagreements": disagreements,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in list(summary)[:6]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("results_dir", type=Path)
    s.add_argument("-n", type=int, default=50)
    sub.add_parser("score")
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.results_dir, args.n)
    else:
        score()


if __name__ == "__main__":
    main()
