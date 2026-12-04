"""Grade saved answers again with another judge model, and report how far the two agree.

    python -m filing_analyst.evals.rejudge gemini-3.1-pro-preview analyst_stress/agent_verify ...

Only the judge is called. The runs' own files are left as they are; the new verdicts and
the agreement go to evals/results/rejudge/<model>.json.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.datasets import analyst_set, analyst_stress
from filing_analyst.datasets.financebench import load_questions
from filing_analyst.evals.faithfulness import RESULTS
from filing_analyst.evals.judge import JUDGE_VERSION, judge
from filing_analyst.llm import LLM

OUT_DIR = RESULTS.parent / "rejudge"


def gold() -> dict[str, tuple[str, str, str]]:
    """Question, gold answer and justification by id, for the sets the agent runs use."""
    items = analyst_set.for_split("dev") + analyst_stress.load()
    questions = [analyst_set.as_question(q) for q in items] + list(load_questions())
    return {q.id: (q.question, q.answer, q.justification) for q in questions}


def agreement(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """`pairs` are (old label, new label). Only correct against not correct counts, as
    that is what accuracy uses."""
    same = sum((a == "correct") == (b == "correct") for a, b in pairs)
    wrong = [b for a, b in pairs if a != "correct"]
    return {
        "n": len(pairs),
        "agree": same,
        "share": round(same / len(pairs), 4) if pairs else None,
        "old_not_correct": len(wrong),
        "of_them_new_not_correct": sum(b != "correct" for b in wrong),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("model")
    parser.add_argument("runs", nargs="+", help="run directories under evals/results/answers")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    llm = LLM(
        cache=ResponseCache(get_settings().cache_path),
        namespace=f"judge:{JUDGE_VERSION}:{args.model}",
    )
    known = gold()

    def grade(row: dict[str, Any]) -> tuple[str, str]:
        question, answer, why = known[row["id"]]
        verdict = judge(llm, question, answer, why, row["answer"], model=args.model)
        return row["id"], verdict.label

    report: dict[str, Any] = {"model": args.model, "runs": {}}
    pairs: list[tuple[str, str]] = []
    for run in args.runs:
        lines = (RESULTS / run / "answers.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [r for r in map(json.loads, lines) if r["label"] not in ("error", "unjudged")]
        with ThreadPoolExecutor(args.workers) as pool:
            new = dict(pool.map(grade, rows))
        mine = [(r["label"], new[r["id"]]) for r in rows]
        pairs += mine
        changed = {r["id"]: [r["label"], new[r["id"]]] for r in rows if r["label"] != new[r["id"]]}
        report["runs"][run] = {**agreement(mine), "changed": changed, "labels": new}
        print(f"{run}: {report['runs'][run]['agree']}/{len(rows)} agree, {len(changed)} changed")
    report["all"] = agreement(pairs)
    print(report["all"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.model}.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
