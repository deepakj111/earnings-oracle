"""Raw and adjusted accuracy: re-judge answers to disputed gold with the corrected gold.

    python -m filing_analyst.evals.adjusted fb_dev_answers

FinanceBench's gold is never edited. Disputed answers are listed, with the
reasoning and a filing quote, in evals/gold_disputes.csv (D-019). For every
run in the config, each answer to a disputed question is judged again by the
same judge, against `corrected_answer` with the dispute's reasoning as the
justification. The report gives both accuracies side by side, and every
re-judged answer with its raw and adjusted label (`changed` marks a flip).

Writes evals/results/adjusted/<config>.json. Re-judging needs the API the
first time; after that it comes from the cache.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.evals.answers import counts_as_correct
from filing_analyst.evals.judge import JUDGE_VERSION, judge
from filing_analyst.evals.stats import bootstrap_ci
from filing_analyst.llm import LLM

RESULTS = Path("evals/results/answers")
DISPUTES = Path("evals/gold_disputes.csv")
OUT_DIR = Path("evals/results/adjusted")


def load_disputes(path: Path = DISPUTES) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


def accuracy(rows: list[dict[str, Any]], labels: dict[str, str]) -> dict[str, Any]:
    """Mean correctness over judged rows, with each row's label taken from `labels`."""
    judged = [r for r in rows if labels[r["id"]] not in ("unjudged", "error")]
    values = [float(counts_as_correct(r["question_type"], labels[r["id"]])) for r in judged]
    if not values:
        return {"n": 0, "mean": None, "ci95": None}
    lo, hi = bootstrap_ci(values)
    return {"n": len(values), "mean": round(float(np.mean(values)), 4),
            "ci95": [round(lo, 4), round(hi, 4)]}  # fmt: skip


def adjust_run(
    rows: list[dict[str, Any]], disputes: dict[str, dict[str, str]], rejudge: Any
) -> dict[str, Any]:
    """`rejudge(row, dispute)` returns the label against the corrected gold."""
    raw = {r["id"]: r["label"] for r in rows}
    adjusted = dict(raw)
    changes = []
    for r in rows:
        if r["id"] in disputes and r["label"] not in ("unjudged", "error"):
            adjusted[r["id"]] = rejudge(r, disputes[r["id"]])
            changes.append({"id": r["id"], "raw": raw[r["id"]], "adjusted": adjusted[r["id"]],
                            "changed": raw[r["id"]] != adjusted[r["id"]]})  # fmt: skip
    return {
        "raw": accuracy(rows, raw),
        "adjusted": accuracy(rows, adjusted),
        "rejudged": changes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--offline", action="store_true", help="cached verdicts only")
    args = parser.parse_args()
    s = get_settings()
    llm = LLM(
        cache=ResponseCache(s.cache_path),
        namespace=f"judge:{JUDGE_VERSION}:{s.judge_model}",
        offline=args.offline,
    )
    disputes = load_disputes()

    def rejudge(row: dict[str, Any], dispute: dict[str, str]) -> str:
        justification = f"{dispute['reasoning']} Filing: {dispute['filing_quote']}"
        verdict = judge(llm, row["question"], dispute["corrected_answer"], justification,
                        row["answer"], model=s.judge_model)  # fmt: skip
        return verdict.label

    report: dict[str, Any] = {
        "judge": {"model": s.judge_model, "version": JUDGE_VERSION},
        "disputes": sorted(disputes),
        "runs": {},
    }
    for run_dir in sorted(p for p in (RESULTS / args.config).iterdir() if p.is_dir()):
        lines = (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        report["runs"][run_dir.name] = adjust_run(rows, disputes, rejudge)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{args.config}.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, r in report["runs"].items():
        flips = [(c["id"][-5:], c["raw"], c["adjusted"]) for c in r["rejudged"] if c["changed"]]
        print(f"{name:20} raw {r['raw']['mean']}  adjusted {r['adjusted']['mean']}  "
              f"re-judged {len(r['rejudged'])}, changed {flips}")  # fmt: skip


if __name__ == "__main__":
    main()
