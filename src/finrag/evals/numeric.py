"""Score a free-text answer against an exact numeric gold value (the EDGAR set).

This runs next to the LLM judge, not instead of it. Where both score an
answer, their agreement is a direct check on the judge.

Rules, matching the judge rubric (judge-v2):
- Only numbers that carry the question's unit count, so years and page
  numbers in the answer are ignored:
  - "USD millions": a "$" or a scale word ("million", "billion", "bn", "M"...).
    "$215.9 billion" counts as 215,900 million.
  - "percent": a "%" sign or the word "percent".
  - "USD/shares": a "$" or a two-decimal number.
- The first such number is the answer. Answers that state the figure and then
  compare it with other years usually lead with it, and taking any match
  would reward an answer that lists both the right and the wrong year.
- Tolerance comes from the question: relative for money (1%), absolute for
  percentages and per-share amounts (one unit of the stated decimal).
- Negative numbers: accounting parentheses closed right after the number
  ("(1,234)", "$(1,234)", "(11.8)%"), or a minus sign touching the digits.
  A prose aside like "(11.8%)" and a spaced dash ("margin - 4.2%") stay positive.
"""

from __future__ import annotations

import re

_NUMBER = re.compile(
    r"(?P<dollar1>\$)?\s*(?P<open>\()?(?P<minus>[-\N{MINUS SIGN}])?(?P<dollar2>\$)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?P<close>\))?"
    r"\s*(?P<scale>billion|million|thousand|bn|mn|[BMK](?![a-z]))?"
    r"\s*(?P<pct>%|percent\b)?",
    re.I,
)
_SCALE_TO_MILLIONS = {"billion": 1e3, "bn": 1e3, "b": 1e3, "million": 1.0, "mn": 1.0, "m": 1.0,
                      "thousand": 1e-3, "k": 1e-3}  # fmt: skip


def candidates(text: str, unit: str) -> list[float]:
    """Numbers in `text` that carry `unit`, converted to it, in order of appearance."""
    out = []
    for m in _NUMBER.finditer(text):
        value = float(m["num"].replace(",", ""))
        scale = (m["scale"] or "").lower()
        dollar = m["dollar1"] or m["dollar2"]
        if unit == "USD millions":
            if not (dollar or scale) or m["pct"]:
                continue
            value *= _SCALE_TO_MILLIONS.get(scale, 1.0)
        elif unit == "percent":
            if not m["pct"]:
                continue
        elif unit == "USD/shares":
            two_decimals = re.fullmatch(r"\d+\.\d{2}", m["num"]) is not None
            if not (dollar or two_decimals) or m["pct"] or scale:
                continue
        else:
            raise ValueError(f"unknown unit {unit!r}")
        # Accounting negatives close the parenthesis right after the number: (1,234),
        # $(1,234), (11.8)%. A prose aside such as "(11.8%)" stays positive, and a
        # minus counts only when it touches the number ("-3.2%", not "margin - 4.2%").
        if (m["open"] and m["close"]) or m["minus"]:
            value = -value
        out.append(value)
    return out


def within(value: float, gold: float, tolerance: dict[str, float]) -> bool:
    if "relative" in tolerance:
        return abs(value - gold) <= tolerance["relative"] * abs(gold)
    return abs(value - gold) <= tolerance["absolute"] + 1e-9


def score(answer: str, declined: bool, gold: float, unit: str, tolerance: dict[str, float]) -> str:
    """correct / incorrect / declined / unparsed (no number with the right unit)."""
    if declined:
        return "declined"
    found = candidates(answer, unit)
    if not found:
        return "unparsed"
    return "correct" if within(found[0], gold, tolerance) else "incorrect"
