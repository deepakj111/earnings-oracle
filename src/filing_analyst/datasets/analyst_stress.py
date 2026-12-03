"""The stress set: harder dev-side questions over many companies (D-036).

    python -m filing_analyst.datasets.analyst_stress build    # writes the questions
    python -m filing_analyst.datasets.analyst_stress freeze   # fingerprints them, once
    python -m filing_analyst.datasets.analyst_stress check    # the set is as frozen

Analyst dev is nearly saturated (D-035), so step 5's techniques are judged here. Every
question needs figures for 5 to 8 companies:
- stress_peer: which company had the highest or lowest value of a ratio;
- stress_screen: which companies had a ratio fall from one year to the next;
- stress_growth: which company's figure grew the most between two years;
- stress_threshold: which companies had a ratio above a stated level;
- stress_combined: one ratio for the group together, adding figures before dividing.

Gold comes from the same code and checks as the analyst set (D-032): each value as that
fiscal year's own 10-K reported it, kept only if printed in the filing, and no model
writes or answers anything. Comparisons too close to call are left out. Johnson &
Johnson is never asked about research and development: its filings tag the total under
another concept (D-034). The whole set is dev-side; the analyst test split is untouched.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from filing_analyst.datasets.analyst_filings import companies, report_for
from filing_analyst.datasets.analyst_questions import (
    METRICS,
    RATIOS,
    AnalystQuestion,
    Build,
    Input,
    name,
    pct_change,
    ratio_inputs,
    ratio_value,
    rng,
    screen,
)
from filing_analyst.datasets.analyst_set import fingerprint

OUT = Path("evals/datasets/analyst_stress.jsonl")
FROZEN = Path("evals/datasets/analyst_stress_frozen.json")
PER_TYPE = 12
SIZES = (5, 6, 7, 8)
YEARS = (2024, 2025)
PERCENT_RATIOS = ["gross_margin", "operating_margin", "net_margin", "capex_intensity",
                  "capex_to_ocf", "rnd_intensity"]  # fmt: skip
GROWTH_METRICS = ["revenue", "operating_income", "net_income", "operating_cash_flow", "capex"]
MAX_ATTEMPTS = 4000


def listed(b: Build, tickers: list[str]) -> str:
    names = [name(b, t) for t in tickers]
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def values_for(
    b: Build, tickers: list[str], ratio: str, year: int
) -> tuple[dict[str, float], list[Input]] | None:
    """Every company's value of a ratio for its fiscal year, or None if one lacks it."""
    values: dict[str, float] = {}
    inputs: list[Input] = []
    for t in tickers:
        source = report_for(b.by_ticker[t], year)
        found = ratio_inputs(b, t, ratio, year, source) if source else None
        if found is None or (v := ratio_value(ratio, found)) is None:
            return None
        values[t] = v
        inputs += found
    return values, inputs


def peer(b: Build, tickers: list[str], r: random.Random) -> AnalystQuestion | None:
    ratio, year, highest = r.choice(PERCENT_RATIOS), r.choice(YEARS), r.random() < 0.5
    found = values_for(b, tickers, ratio, year)
    if found is None:
        return None
    values, inputs = found
    order = sorted(values, key=lambda t: values[t], reverse=highest)
    if abs(values[order[0]] - values[order[1]]) < 0.5:
        return None
    word = "highest" if highest else "lowest"
    q = (f"Comparing each company's fiscal {year}, which of {listed(b, tickers)} had the "
         f"{word} {RATIOS[ratio].label}?")  # fmt: skip
    winner = name(b, order[0])
    detail = "; ".join(f"{name(b, t)} {values[t]:.1f}%" for t in order)
    return AnalystQuestion("", "stress_peer", q, winner, winner, "company", {}, list(tickers),
                           [year], inputs, detail)  # fmt: skip


def screened(b: Build, tickers: list[str], r: random.Random) -> AnalystQuestion | None:
    ratio, year = r.choice(PERCENT_RATIOS), r.choice(YEARS)
    # `screen` drops companies whose change is too close to call and needs eight left.
    pool = tickers + r.sample([t for t in non_banks() if t not in tickers], 12 - len(tickers))
    if ratio == "rnd_intensity" and "JNJ" in pool:
        return None
    q = screen(b, pool, ratio, year, year + 1)
    if q is None:
        return None
    q.type = "stress_screen"
    return q


def growth(b: Build, tickers: list[str], r: random.Random) -> AnalystQuestion | None:
    metric, year = r.choice(GROWTH_METRICS), r.choice(YEARS)
    changes: dict[str, float] = {}
    inputs: list[Input] = []
    for t in tickers:
        source = report_for(b.by_ticker[t], year + 1)
        if source is None:
            return None
        before = b.value(t, metric, year, source)
        after = b.value(t, metric, year + 1, source)
        if before is None or after is None:
            return None
        change = pct_change(before.value, after.value)
        if change is None:
            return None
        changes[t] = change
        inputs += [before, after]
    order = sorted(changes, key=lambda t: changes[t], reverse=True)
    if changes[order[0]] - changes[order[1]] < 1.0 or changes[order[0]] <= 0:
        return None
    q = (f"Which of {listed(b, tickers)} had the largest percentage increase in "
         f"{METRICS[metric].label} from its fiscal {year} to its fiscal {year + 1}?")  # fmt: skip
    winner = name(b, order[0])
    detail = "; ".join(f"{name(b, t)} {changes[t]:+.1f}%" for t in order)
    return AnalystQuestion("", "stress_growth", q, winner, winner, "company", {}, list(tickers),
                           [year, year + 1], inputs, detail)  # fmt: skip


def threshold_for(values: list[float], r: random.Random) -> int | None:
    """A whole-number level that splits the values, at least 0.5 points from each."""
    levels = [
        x for x in range(int(min(values)) + 1, int(max(values)) + 1)
        if all(abs(v - x) >= 0.5 for v in values)
        and 2 <= sum(v > x for v in values) <= len(values) - 2
    ]  # fmt: skip
    return r.choice(levels) if levels else None


def threshold(b: Build, tickers: list[str], r: random.Random) -> AnalystQuestion | None:
    ratio, year = r.choice(PERCENT_RATIOS), r.choice(YEARS)
    found = values_for(b, tickers, ratio, year)
    if found is None:
        return None
    values, inputs = found
    level = threshold_for(list(values.values()), r)
    if level is None:
        return None
    above = sorted(name(b, t) for t in tickers if values[t] > level)
    q = (f"Of the following companies, which had a {RATIOS[ratio].label} above {level}% in "
         f"their fiscal {year}: {listed(b, tickers)}? List every one that did.")  # fmt: skip
    detail = "; ".join(f"{name(b, t)} {values[t]:.1f}%" for t in tickers)
    return AnalystQuestion("", "stress_threshold", q, ", ".join(above), above, "companies", {},
                           list(tickers), [year], inputs, detail)  # fmt: skip


def combined(b: Build, tickers: list[str], r: random.Random) -> AnalystQuestion | None:
    ratio, year = r.choice(PERCENT_RATIOS), r.choice(YEARS)
    found = values_for(b, tickers, ratio, year)
    if found is None:
        return None
    _, inputs = found
    numerator = sum(i.value for i in inputs[0::2])
    denominator = sum(i.value for i in inputs[1::2])
    if denominator <= 0:
        return None
    value = numerator / denominator * 100
    q = (f"Taken together, what was the {RATIOS[ratio].label} of {listed(b, tickers)} in their "
         f"fiscal {year}? Add the companies' figures before dividing, and round to one "
         "decimal place.")  # fmt: skip
    detail = f"{numerator:,.0f} / {denominator:,.0f}, summed over {len(tickers)} companies"
    return AnalystQuestion("", "stress_combined", q, f"{value:.1f}%", round(value, 1), "percent",
                           {"absolute": 0.1}, list(tickers), [year], inputs, detail)  # fmt: skip


MAKERS: dict[str, Callable[[Build, list[str], random.Random], AnalystQuestion | None]] = {
    "stress_peer": peer,
    "stress_screen": screened,
    "stress_growth": growth,
    "stress_threshold": threshold,
    "stress_combined": combined,
}


def non_banks() -> list[str]:
    return [c.ticker for c in companies() if c.peer_group != "banks"]


def generate(b: Build, per_type: int = PER_TYPE) -> list[AnalystQuestion]:
    pool = non_banks()
    out: list[AnalystQuestion] = []
    for kind, make in MAKERS.items():
        r = rng(kind)
        found: list[AnalystQuestion] = []
        seen: set[str] = set()
        for _ in range(MAX_ATTEMPTS):
            if len(found) == per_type:
                break
            tickers = r.sample(pool, r.choice(SIZES))
            q = make(b, tickers, r)
            if q is None or q.question in seen:
                continue
            if "research and development" in q.question and "JNJ" in q.tickers:
                continue
            seen.add(q.question)
            q.id = f"analyst_{kind}_{len(found) + 1:03d}"
            found.append(q)
        out += found
    return out


def load(path: Path = OUT) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check(questions: Path = OUT, frozen: Path = FROZEN) -> list[str]:
    record = json.loads(frozen.read_text())["fingerprints"]
    items = {q["id"]: q for q in load(questions)}
    problems = [f"{i}: not frozen" for i in sorted(set(items) - set(record))]
    problems += [f"{i}: frozen but missing" for i in sorted(set(record) - set(items))]
    problems += [
        f"{i}: changed since it was frozen"
        for i in sorted(set(items) & set(record))
        if fingerprint(items[i]) != record[i]
    ]
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["build", "freeze", "check"])
    args = parser.parse_args()
    if args.command == "build":
        if FROZEN.exists():
            raise SystemExit(f"{FROZEN} exists: the set is frozen (D-036)")
        found = generate(Build())
        OUT.write_text("".join(json.dumps(asdict(q)) + "\n" for q in found))
        counts = {k: sum(q.type == k for q in found) for k in MAKERS}
        print(json.dumps({"questions": len(found), "by_type": counts}, indent=2))
    elif args.command == "freeze":
        if FROZEN.exists():
            raise SystemExit(f"{FROZEN} exists: the set is frozen (D-036)")
        record = {q["id"]: fingerprint(q) for q in load()}
        FROZEN.write_text(json.dumps({"fingerprints": record}, indent=2) + "\n")
        print(f"froze {len(record)} questions")
    else:
        problems = check()
        print("\n".join(problems) or "the stress set matches its frozen fingerprints")
        if problems:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
