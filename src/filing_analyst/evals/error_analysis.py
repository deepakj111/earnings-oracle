"""Error analysis of an answer run: what went wrong, and where.

    python -m filing_analyst.evals.error_analysis fb_dev_answers

Reads evals/results/answers/<config>/<run>/answers.jsonl for every run in the
config and the hand-assigned causes in evals/analysis/<config>_causes.csv. It
writes evals/results/error_analysis/<config>.json:
- outcome patterns per question across runs (e.g. "iccc": wrong closed-book,
  right with any context);
- per run: how often an answer is wrong when the model does answer (rather
  than decline), correct answers given without the gold evidence in context,
  and how often correct answers cite an evidence page;
- every non-correct answer in a context run (not closed-book), with its
  automatic tag (retrieval miss, declined with evidence, wrong with evidence,
  unjudged) and its cause from the CSV; and cause counts per run.
It fails if any such answer has no cause, so the analysis can't silently skip
a miss.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

RESULTS = Path("evals/results/answers")
CAUSES_DIR = Path("evals/analysis")
OUT_DIR = Path("evals/results/error_analysis")
CLOSED_BOOK = "closed_book"


def load_runs(config: str, results: Path = RESULTS) -> dict[str, dict[str, dict[str, Any]]]:
    runs = {}
    for run_dir in sorted(
        p for p in (results / config).iterdir() if (p / "answers.jsonl").exists()
    ):
        lines = (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
        runs[run_dir.name] = {r["id"]: r for r in map(json.loads, lines)}
    return runs


def auto_tag(row: dict[str, Any]) -> str:
    if row["label"] == "unjudged":
        return "unjudged"
    if not row["evidence_in_context"]:
        return "retrieval_miss"
    return "declined_with_evidence" if row["label"] == "declined" else "wrong_with_evidence"


def run_stats(rows: dict[str, dict[str, Any]], closed_book: bool) -> dict[str, Any]:
    judged = [r for r in rows.values() if r["label"] != "unjudged"]
    answered = [r for r in judged if r["label"] != "declined"]
    correct = [r for r in judged if r["label"] == "correct"]
    stats: dict[str, Any] = {
        "judged": len(judged),
        "answered": len(answered),
        "wrong_when_answered": round(
            sum(r["label"] == "incorrect" for r in answered) / max(len(answered), 1), 4
        ),
    }
    if not closed_book:
        stats["correct_without_gold_evidence"] = sorted(
            r["id"] for r in correct if not r["evidence_in_context"]
        )
        stats["correct_citing_evidence"] = f"{sum(int(r['cites_evidence']) for r in correct)}/"
        stats["correct_citing_evidence"] += str(len(correct))
    return stats


def analyse(runs: dict[str, dict[str, dict[str, Any]]], causes: list[dict[str, str]]) -> dict:
    by_key = {(c["id"], c["run"]): c for c in causes}
    order = sorted(runs, key=lambda r: (r != CLOSED_BOOK, r))
    ids = sorted(next(iter(runs.values())))
    patterns = Counter("".join(runs[r][i]["label"][0] for r in order) for i in ids)

    misses, untagged = [], []
    for run in order:
        if run == CLOSED_BOOK:
            continue
        for i in ids:
            row = runs[run][i]
            if row["label"] == "correct":
                continue
            cause = by_key.get((i, run))
            if cause is None:
                untagged.append(f"{i}:{run}")
                continue
            misses.append({
                "id": i, "run": run, "label": row["label"], "question_type": row["question_type"],
                "auto_tag": auto_tag(row), "cause": cause["cause"],
                "explanation": cause["explanation"],
            })  # fmt: skip
    if untagged:
        raise SystemExit(f"misses without a cause in the causes CSV: {untagged}")
    stale = sorted(f"{i}:{r}" for i, r in by_key if r in runs and runs[r][i]["label"] == "correct")
    if stale:
        raise SystemExit(f"causes given for answers that are correct: {stale}")

    return {
        "runs": order,
        "pattern_key": "one letter per run, in `runs` order: c correct, i incorrect, "
        "d declined, u unjudged",
        "patterns": dict(patterns.most_common()),
        "per_run": {r: run_stats(runs[r], r == CLOSED_BOOK) for r in order},
        "causes_per_run": {
            r: dict(Counter(m["cause"] for m in misses if m["run"] == r).most_common())
            for r in order
            if r != CLOSED_BOOK
        },
        "misses": misses,
    }


def read_causes(f: Iterable[str]) -> list[dict[str, str]]:
    """Rows of a causes CSV. An unquoted comma in an explanation splits it into an extra
    field, which csv.DictReader keeps under the key None and the analysis would drop."""
    rows = list(csv.DictReader(f))
    for row in rows:
        if None in row:
            raise SystemExit(f"{row['id']} / {row['run']}: extra fields; quote the explanation")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="results directory under evals/results/answers")
    args = parser.parse_args()
    with (CAUSES_DIR / f"{args.config}_causes.csv").open(newline="", encoding="utf-8") as f:
        causes = read_causes(f)
    report = analyse(load_runs(args.config), causes)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{args.config}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("patterns", "per_run", "causes_per_run")}, indent=2))


if __name__ == "__main__":
    main()
