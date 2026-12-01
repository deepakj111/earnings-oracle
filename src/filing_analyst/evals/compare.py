"""Paired comparison of a candidate arm against its baseline run, and the keep rule.

    python -m filing_analyst.evals.compare abbrev \\
        fb_dev_answers/rag_w4000:fb_dev_arms/rag_w4000_abbrev \\
        edgar_numeric_answers/rag_w4000:edgar_numeric_arms/rag_w4000_abbrev

Each pair is <baseline run>:<arm run>, as directories under
evals/results/answers. Questions are paired by id; a question unjudged in
either run is left out and counted. Per pair, the report gives:
- accuracy of both runs, the paired difference with a bootstrap interval,
  and an exact McNemar p-value;
- wins (right only with the arm) and losses (right only without it), split by
  whether the arm changed that question's input (`arm_applied`). Flips on
  questions the arm didn't touch are run-to-run noise, and show its size;
- on EDGAR numeric runs, the same counts from the exact numeric scorer, which
  needs no judge.

The keep rule (D-026) was fixed before any arm ran: pooled over every pair,
the arm must win more touched questions than it loses, and it must lose no
question under the exact numeric scorer. A comparison with a failed question
in either run gives no decision (`incomplete`) until that question is re-run.
With so few touched questions, the p-values are reported but are not the rule.
The report goes to evals/results/compare/<arm>.json.

With --describe, the two runs are any two settings on the same questions (for
example retrieval against long context): the same paired statistics, with no
arm split and no keep decision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from filing_analyst.evals.stats import mcnemar_exact, paired_bootstrap_diff

RESULTS = Path("evals/results/answers")
OUT_DIR = Path("evals/results/compare")


def load(run: str, results: Path = RESULTS) -> dict[str, dict[str, Any]]:
    lines = (results / run / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["id"]: r for r in map(json.loads, lines)}


def flips(
    base: dict[str, dict[str, Any]], arm: dict[str, dict[str, Any]], ids: list[str], metric: str
) -> dict[str, Any]:
    wins = sorted(i for i in ids if arm[i][metric] > base[i][metric])
    losses = sorted(i for i in ids if arm[i][metric] < base[i][metric])
    return {"wins": len(wins), "losses": len(losses), "win_ids": wins, "loss_ids": losses}


def compare_metric(
    base: dict[str, dict[str, Any]], arm: dict[str, dict[str, Any]], ids: list[str], metric: str
) -> dict[str, Any]:
    if not ids:
        return {"n": 0, "wins": 0, "losses": 0, "touched": {"n": 0, "wins": 0, "losses": 0}}
    a = [base[i][metric] for i in ids]
    b = [arm[i][metric] for i in ids]
    diff, lo, hi = paired_bootstrap_diff(a, b)
    out: dict[str, Any] = {
        "baseline": round(sum(a) / len(a), 4),
        "arm": round(sum(b) / len(b), 4),
        "diff": round(diff, 4),
        "diff_ci95": [round(lo, 4), round(hi, 4)],
    }
    overall = flips(base, arm, ids, metric)
    out["wins"], out["losses"] = overall["wins"], overall["losses"]
    out["mcnemar_p"] = round(mcnemar_exact(overall["wins"], overall["losses"]), 4)
    touched = [i for i in ids if arm[i].get("arm_applied")]
    untouched = [i for i in ids if not arm[i].get("arm_applied")]
    out["touched"] = {"n": len(touched), **flips(base, arm, touched, metric)}
    out["untouched"] = {"n": len(untouched), **flips(base, arm, untouched, metric)}
    return out


def compare_pair(
    base: dict[str, dict[str, Any]], arm: dict[str, dict[str, Any]], describe: bool = False
) -> dict:
    if set(base) != set(arm):
        raise SystemExit("the two runs answer different questions; not a paired comparison")
    if not describe and not any("arm_applied" in r for r in arm.values()):
        raise SystemExit("the second run has no `arm_applied` field; is it an arm run?")
    unscored = ("unjudged", "error")
    ids = sorted(i for i in base if base[i]["label"] not in unscored
                 and arm[i]["label"] not in unscored)  # fmt: skip
    out: dict[str, Any] = {"paired": len(ids), "unjudged_or_failed": len(base) - len(ids)}
    # Questions that raised in either run: their outcome is unknown, so a decision
    # made without them could pass an arm on the very question it broke.
    out["failed"] = sum(1 for i in base if "error" in (base[i]["label"], arm[i]["label"]))
    out["correct"] = compare_metric(base, arm, ids, "correct")
    if describe:  # not an arm: no touched/untouched split, but name the flipped questions
        out["correct"].pop("touched", None)
        out["correct"].pop("untouched", None)
        both = flips(base, arm, ids, "correct")
        out["correct"]["win_ids"], out["correct"]["loss_ids"] = both["win_ids"], both["loss_ids"]
    if any("numeric_correct" in r for r in (*base.values(), *arm.values())):
        # The numeric scorer needs no judge, so only a failed question is left out. A
        # failure must not silently drop this check, which is the keep rule's veto.
        every = sorted(i for i in base if "numeric_correct" in base[i]
                       and "numeric_correct" in arm[i])  # fmt: skip
        out["numeric_correct"] = compare_metric(base, arm, every, "numeric_correct")
        out["numeric_correct"]["missing"] = len(base) - len(every)
    return out


def keep(pairs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The pre-registered rule (D-026), applied to all pairs pooled."""
    wins = sum(p["correct"]["touched"]["wins"] for p in pairs.values())
    losses = sum(p["correct"]["touched"]["losses"] for p in pairs.values())
    numeric_losses = sum(
        p["numeric_correct"]["losses"] for p in pairs.values() if "numeric_correct" in p
    )
    failed = sum(p.get("failed", 0) for p in pairs.values())
    numeric_missing = sum(
        p["numeric_correct"].get("missing", 0) for p in pairs.values() if "numeric_correct" in p
    )
    out = {
        "touched_wins": wins,
        "touched_losses": losses,
        "numeric_losses": numeric_losses,
        "keep": wins > losses and numeric_losses == 0,
        "rule": "touched wins > touched losses, pooled; no loss under the exact numeric scorer",
    }
    if failed or numeric_missing:
        # No decision on partial evidence: re-run the failed questions (cached replies
        # are reused) and compare again.
        out["keep"] = False
        out["incomplete"] = f"{failed} failed questions, {numeric_missing} numeric scores missing"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("arm", help="name for the report, e.g. abbrev or fy_note")
    parser.add_argument("pairs", nargs="+", help="<baseline run>:<arm run>")
    parser.add_argument(
        "--describe", action="store_true", help="compare two settings, not an arm: no keep rule"
    )
    args = parser.parse_args()
    pairs = {}
    for pair in args.pairs:
        base_run, arm_run = pair.split(":")
        pairs[pair] = compare_pair(load(base_run), load(arm_run), describe=args.describe)
    report: dict[str, Any] = {"arm": args.arm, "pairs": pairs}
    if args.describe:
        report["decision"] = None
        printed: Any = {k: v["correct"] for k, v in pairs.items()}
    else:
        report["decision"] = keep(pairs)
        printed = report["decision"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{args.arm}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(printed, indent=2))


if __name__ == "__main__":
    main()
