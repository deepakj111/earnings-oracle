"""Check the LLM judge against reference labels from an independent labeller.

    python -m filing_analyst.evals.judge_validation sample evals/results/answers/<config> -n 50
    python -m filing_analyst.evals.judge_validation score --labeler "<who labelled>"

`sample` writes evals/labels/judge_validation.csv: a blind sheet with the
question, gold answer and candidate answer, in shuffled order, with no judge
verdict and no hint of which setting produced the answer. The labeller (a
person, or a different model, recorded with --labeler) fills in
`reference_label` (correct / incorrect / declined) using the same rubric as the
judge. Round 1 used a different model, so it measures cross-model agreement
(D-019, D-024). `score` compares the two and writes agreement, Cohen's kappa and the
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
from typing import Any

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


def quotas(population: dict[str, int], n: int) -> dict[str, int]:
    """Items to sample per judge verdict: an equal share each, capped by what exists.

    Any shortfall goes to "correct", the most common verdict, and is again capped,
    so the sheet can be smaller than n only if there are fewer than n answers.
    """
    quota = {label: min(n // len(LABELS), population.get(label, 0)) for label in LABELS}
    quota["correct"] = min(quota["correct"] + n - sum(quota.values()), population.get("correct", 0))
    return quota


def agreement(reference: list[str], judge: list[str], population: dict[str, int]) -> dict[str, Any]:
    """Human-judge agreement on a sample stratified by judge verdict.

    Each item is weighted by how common its judge verdict is in the full set of
    answers (population count / sampled count), so the weighted figure estimates
    agreement over the real verdict mix rather than the stratified sample.
    """
    sampled = Counter(judge)
    weights = [population[j] / sampled[j] for j in judge]
    pairs = list(zip(reference, judge, strict=True))
    weighted = sum(w for w, (h, j) in zip(weights, pairs, strict=True) if h == j) / sum(weights)
    return {
        "agreement_in_sample": round(sum(h == j for h, j in pairs) / len(pairs), 4),
        "agreement_weighted_to_population": round(weighted, 4),
        "reference_agrees_when_judge_says": {
            v: round(sum(1 for h, j in pairs if j == v and h == v) / sampled[v], 4) for v in sampled
        },
    }


def sample(results_dir: Path, n: int) -> None:
    """Stratified by judge verdict, so incorrect and declined answers (where judges
    tend to err) are well represented; `score` reweights back to the real mix."""
    if SHEET.exists():
        raise SystemExit(f"{SHEET} exists; refusing to overwrite labels")
    rng = random.Random(SEED)  # noqa: S311 (reproducible sampling, not security)
    pool: dict[str, list[tuple[str, dict]]] = {label: [] for label in LABELS}
    for run_dir in sorted(p for p in results_dir.iterdir() if (p / "answers.jsonl").exists()):
        for line in (run_dir / "answers.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            if row["label"] in pool:  # skip unjudged rows: nothing to compare against
                pool[row["label"]].append((run_dir.name, row))
    population = {label: len(rows) for label, rows in pool.items()}

    quota = quotas(population, n)
    items = []
    for label in LABELS:
        for run, row in rng.sample(pool[label], quota[label]):
            item_id = hashlib.sha256(f"{run}:{row['id']}".encode()).hexdigest()[:10]
            items.append((item_id, run, row))
    rng.shuffle(items)

    SHEET.parent.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["item", "question", "gold_answer", "candidate_answer", "reference_label", "note"]
        )
        for item_id, _, row in items:
            w.writerow([item_id, row["question"], row["gold"], row["answer"], "", ""])
    key = {
        item_id: {"run": run, "question_id": row["id"], "judge_label": row["label"]}
        for item_id, run, row in items
    }
    KEY.write_text(
        json.dumps({"source": str(results_dir), "population": population, "items": key}, indent=2)
        + "\n"
    )
    print(f"wrote {len(items)} items to {SHEET} (fill in reference_label: {', '.join(LABELS)})")


def score(labeler: str) -> None:
    key_data = json.loads(KEY.read_text())
    key, population = key_data["items"], key_data["population"]
    with SHEET.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    labelled = [r for r in rows if r["reference_label"].strip()]
    bad = [r["item"] for r in labelled if r["reference_label"].strip().lower() not in LABELS]
    if bad:
        raise SystemExit(f"unknown labels on items {bad}; use {LABELS}")
    reference = [r["reference_label"].strip().lower() for r in labelled]
    judge = [key[r["item"]]["judge_label"] for r in labelled]

    confusion = {h: {j: 0 for j in LABELS} for h in LABELS}
    for h, j in zip(reference, judge, strict=True):
        confusion[h][j] += 1
    as_binary = [
        ["correct" if x == "correct" else "not_correct" for x in v] for v in (reference, judge)
    ]
    disagreements = [
        {
            "item": r["item"],
            "run": key[r["item"]]["run"],
            "reference": h,
            "judge": j,
            "note": r["note"],
        }
        for r, h, j in zip(labelled, reference, judge, strict=True)
        if h != j
    ]
    summary = {
        # Who produced reference_label. Independent human labels are the stronger
        # evidence; labels from another model measure cross-model agreement.
        "labeler": labeler,
        "labelled": len(labelled),
        "unlabelled": len(rows) - len(labelled),
        **agreement(reference, judge, population),
        "population_judge_labels": population,
        "cohen_kappa": round(cohen_kappa(reference, judge), 4),
        "cohen_kappa_correct_vs_not": round(cohen_kappa(*as_binary), 4),
        "confusion_reference_rows_judge_columns": confusion,
        "reference_label_counts": dict(Counter(reference)),
        "judge_label_counts": dict(Counter(judge)),
        "disagreements": disagreements,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in list(summary)[:9]}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("results_dir", type=Path)
    s.add_argument("-n", type=int, default=50)
    sc = sub.add_parser("score")
    sc.add_argument(
        "--labeler",
        required=True,
        help='who produced the labels, e.g. "author, by hand" or "model X, reviewed by author"',
    )
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.results_dir, args.n)
    else:
        score(args.labeler)


if __name__ == "__main__":
    main()
